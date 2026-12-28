"""Robust single-process/DDP training for the BRICS ablation models."""

import copy
import json
import os
import os.path as osp
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler

from .logging_ import get_root_logger
from .confusion_margin import ConfusionMargin
from .train import (
    EvidenceDiagnosticsAccumulator,
    compact_diagnostic_summary,
    evaluate,
    is_better_checkpoint,
    save_validation_best,
)


def distributed_active():
    return dist.is_available() and dist.is_initialized()


def rank_and_world_size():
    if distributed_active():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def cpu_state_dict(model):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in unwrap_model(model).state_dict().items()
    }


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def gather_rng_states(local_state, rank, world_size):
    if world_size == 1:
        return [local_state]
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_state)
    return gathered if rank == 0 else None


def atomic_torch_save(value, filename):
    temporary = filename + ".tmp"
    torch.save(value, temporary)
    os.replace(temporary, filename)


def load_resume_checkpoint(filename, model, device, rank, world_size, logger):
    if not filename:
        return None
    checkpoint = torch.load(filename, map_location=device)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(
            "BRICS resume requires a full checkpoint containing model and "
            "optimizer state; a model-only .pkl cannot resume exactly"
        )
    checkpoint_world_size = int(checkpoint.get("world_size", 1))
    if checkpoint_world_size != world_size:
        raise ValueError(
            "checkpoint world_size={} but current world_size={}; resume with "
            "the same number of processes for reproducible continuation"
            .format(checkpoint_world_size, world_size)
        )
    model.load_state_dict(checkpoint["model"])
    if rank == 0:
        logger.info(
            "Loaded full checkpoint %s after completed epoch %d",
            filename,
            int(checkpoint["epoch"]),
        )
    return checkpoint


def save_full_checkpoint(
    filename,
    model,
    optimizer,
    completed_epoch,
    cfg,
    rank,
    world_size,
    best_seen_metrics,
    best_seen_epoch,
    best_seen_model,
    confusion_margin=None,
):
    rng_states = gather_rng_states(capture_rng_state(), rank, world_size)
    if rank != 0:
        return
    checkpoint = {
        "format_version": 1,
        "model": cpu_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "epoch": int(completed_epoch),
        "seed": int(cfg.seednumber),
        "world_size": int(world_size),
        "global_batch_size": int(cfg.train_batch_size),
        "rng_states": rng_states,
        "best_seen_metrics": best_seen_metrics,
        "best_seen_epoch": int(best_seen_epoch),
        "best_seen_model": best_seen_model,
    }
    if confusion_margin is not None:
        checkpoint["confusion_margin"] = confusion_margin.state_dict()
    atomic_torch_save(checkpoint, filename)


def train_brics_model(model, datasets, cfg):
    """Train BRICS models with identical global-batch semantics on 1+ GPUs."""
    logger = get_root_logger(log_level=cfg.log_level)
    rank, world_size = rank_and_world_size()
    is_main = rank == 0
    global_batch_size = int(cfg.train_batch_size)
    if global_batch_size % world_size:
        raise ValueError(
            "global train_batch_size={} must be divisible by world_size={}"
            .format(global_batch_size, world_size)
        )
    local_batch_size = global_batch_size // world_size

    if world_size > 1:
        train_sampler = DistributedSampler(
            datasets[0],
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(cfg.seednumber),
            drop_last=True,
        )
    else:
        train_sampler = RandomSampler(datasets[0])
    train_dataloader = DataLoader(
        datasets[0], sampler=train_sampler, batch_size=local_batch_size
    )

    resume_checkpoint = load_resume_checkpoint(
        cfg.get("resume_from", None),
        model,
        cfg.device,
        rank,
        world_size,
        logger,
    )
    if world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[int(cfg.local_rank)],
            output_device=int(cfg.local_rank),
            find_unused_parameters=True,
        )
    raw_model = unwrap_model(model)
    margin_cfg = cfg.get("confusion_margin", None)
    confusion_margin = None
    if margin_cfg is not None:
        confusion_margin = ConfusionMargin(
            len(datasets[0].current_dataset_eventid_uni), cfg.device, **margin_cfg
        )
        if resume_checkpoint is not None:
            confusion_margin.load_state_dict(resume_checkpoint["confusion_margin"])
        logger.info("Confusion margin settings: %s", confusion_margin.settings)
    elif resume_checkpoint is not None and "confusion_margin" in resume_checkpoint:
        raise ValueError("cannot resume margin experiment without margin configuration")

    optimizer = Adam(
        [{"params": list(model.parameters()), "weight_decay": cfg.weight_decay}],
        lr=cfg.learning_rate,
    )
    start_epoch = 0
    best_seen_metrics = None
    best_seen_epoch = -1
    best_seen_model = None
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch = int(resume_checkpoint["epoch"])
        best_seen_metrics = resume_checkpoint.get("best_seen_metrics")
        best_seen_epoch = int(resume_checkpoint.get("best_seen_epoch", -1))
        best_seen_model = resume_checkpoint.get("best_seen_model")
        rng_states = resume_checkpoint.get("rng_states")
        if not rng_states or len(rng_states) != world_size:
            raise ValueError("checkpoint does not contain RNG state for every rank")
        restore_rng_state(rng_states[rank])
    if start_epoch >= int(cfg.num_epochs):
        raise ValueError(
            "checkpoint already completed {} epochs, target num_epochs is {}"
            .format(start_epoch, cfg.num_epochs)
        )

    checkpoint_dir = osp.join(cfg.work_dir, "checkpoints")
    if is_main:
        os.makedirs(checkpoint_dir, exist_ok=True)
    if distributed_active():
        dist.barrier()
    last_checkpoint = osp.join(
        checkpoint_dir, "last_seed{}.pth".format(cfg.seednumber)
    )

    logger.info(
        "BRICS training: world_size=%d global_batch=%d local_batch=%d "
        "start_epoch=%d target_epochs=%d",
        world_size,
        global_batch_size,
        local_batch_size,
        start_epoch,
        cfg.num_epochs,
    )
    torch.autograd.set_detect_anomaly(cfg.get("detect_anomaly", False))
    eval_interval = int(cfg.get("eval_interval", 1))
    max_steps = cfg.get("max_train_steps_per_epoch", None)

    for epoch in range(start_epoch, int(cfg.num_epochs)):
        if isinstance(train_sampler, DistributedSampler):
            train_sampler.set_epoch(epoch)
        epoch_diagnostics = EvidenceDiagnosticsAccumulator() if is_main else None
        local_loss_sum = 0.0
        local_step_count = 0
        epoch_started = time.time()
        model.train()
        if confusion_margin is not None:
            confusion_margin.gate_counts.zero_()
        if confusion_margin is not None and is_main:
            logger.info("confusion_margin epoch=%d collecting=%s enabled=%s updates=%d",
                        epoch + 1,
                        epoch >= confusion_margin.settings["collect_after_epochs"],
                        epoch >= confusion_margin.settings["enable_after_epochs"],
                        confusion_margin.updates)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(cfg.device)

        for step, batch in enumerate(train_dataloader):
            if max_steps is not None and step >= max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            loss = outputs[0]
            if confusion_margin is not None:
                loss = loss + confusion_margin.correction(outputs[1], outputs[2], epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "non-finite loss at epoch {}, step {} on rank {}: {}"
                    .format(epoch + 1, step + 1, rank, loss.item())
                )
            if epoch_diagnostics is not None and len(outputs) > 8:
                epoch_diagnostics.update(outputs[8])
            loss.backward()
            optimizer.step()
            if confusion_margin is not None:
                confusion_margin.update(outputs[1], outputs[2], epoch)
            local_loss_sum += float(loss.detach())
            local_step_count += 1

            interval = int(cfg.get("train_progress_interval", 0))
            if is_main and interval and (step + 1) % interval == 0:
                logger.info(
                    "epoch:%d step:%d/%d rank0_running_train_loss:%f",
                    epoch + 1,
                    step + 1,
                    len(train_dataloader),
                    local_loss_sum / local_step_count,
                )

        totals = torch.tensor(
            [local_loss_sum, float(local_step_count)], device=cfg.device
        )
        if distributed_active():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        train_loss = float(totals[0] / totals[1].clamp_min(1))
        if confusion_margin is not None and confusion_margin.gate != "none":
            counts = confusion_margin.gate_counts.clone()
            if distributed_active():
                dist.all_reduce(counts)
            if is_main:
                logger.info("instance_gate epoch=%d mode=%s active=%d candidates=%d rate=%.6f",
                            epoch + 1, confusion_margin.gate, int(counts[0]), int(counts[1]),
                            float(counts[0].float() / counts[1].clamp_min(1)))

        if is_main and (epoch + 1) % eval_interval == 0:
            peak_allocated = 0.0
            peak_reserved = 0.0
            if torch.cuda.is_available():
                peak_allocated = torch.cuda.max_memory_allocated(cfg.device) / (1024 ** 2)
                peak_reserved = torch.cuda.max_memory_reserved(cfg.device) / (1024 ** 2)
            logger.info(
                "epoch:%d train_loss:%f train_seconds:%.1f "
                "peak_allocated_mib:%.1f peak_reserved_mib:%.1f",
                epoch + 1,
                train_loss,
                time.time() - epoch_started,
                peak_allocated,
                peak_reserved,
            )
            seen_metrics = evaluate(
                raw_model,
                datasets[1],
                logger,
                cfg,
                "seen",
                "test",
                return_metrics=True,
                compute_pr_auc=False,
            )
            if is_better_checkpoint(seen_metrics, best_seen_metrics):
                best_seen_metrics = seen_metrics
                best_seen_epoch = epoch
                best_seen_model = cpu_state_dict(raw_model)
                save_validation_best(
                    best_seen_model, best_seen_metrics, epoch + 1, cfg
                )
                logger.info(
                    "Saved improved validation checkpoint at epoch %d to %s",
                    epoch + 1,
                    cfg.model_parameter_best,
                )

            residual_gamma = getattr(raw_model, "fragment_residual_gamma", None)
            if callable(residual_gamma):
                residual_gamma = residual_gamma()
            if residual_gamma is not None:
                logger.info(
                    "fragment_residual_gamma:%f",
                    float(residual_gamma.detach().cpu()),
                )

            diagnostic_summary = epoch_diagnostics.summarize()
            if diagnostic_summary:
                diagnostic_summary["epoch"] = epoch + 1
                diagnostic_path = osp.join(
                    cfg.work_dir,
                    "diagnostics_seed{}.jsonl".format(cfg.seednumber),
                )
                with open(diagnostic_path, "a", encoding="utf-8") as output_file:
                    output_file.write(json.dumps(diagnostic_summary) + "\n")
                logger.info(
                    "evidence_diagnostics_summary:%s",
                    compact_diagnostic_summary(diagnostic_summary),
                )

        # Rank 0 validates while other ranks wait. All ranks must arrive here
        # before RNG collection and the next DDP training epoch.
        if distributed_active():
            dist.barrier()
        save_full_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            epoch + 1,
            cfg,
            rank,
            world_size,
            best_seen_metrics,
            best_seen_epoch,
            best_seen_model,
            confusion_margin,
        )
        if is_main:
            logger.info("Saved resumable checkpoint to %s", last_checkpoint)
        if distributed_active():
            dist.barrier()

    if is_main:
        logger.info("The seen best epoch is %d", best_seen_epoch + 1)
        if best_seen_model is not None:
            # This also writes the best state under the target epoch-count name
            # after a 50 -> 100 epoch resume, even if the best remained <= 50.
            save_validation_best(
                best_seen_model,
                best_seen_metrics,
                best_seen_epoch + 1,
                cfg,
            )
            logger.info(
                "Saved validation-selected checkpoint to %s with metrics %s",
                cfg.model_parameter_best,
                best_seen_metrics,
            )
    if distributed_active():
        dist.barrier()

