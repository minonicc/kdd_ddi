"""Detached, training-only class-conditional probability EMA."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


class ConfusionMargin:
    def __init__(self, num_classes, device, beta=0.9, strength=1.0,
                 collect_after_epochs=5, enable_after_epochs=10, gate="none"):
        if not 0 <= beta < 1 or strength < 0:
            raise ValueError("invalid EMA beta or margin strength")
        if not 0 <= collect_after_epochs <= enable_after_epochs:
            raise ValueError("invalid warm-up schedule")
        if gate not in {"none", "zero", "historical_margin"}:
            raise ValueError("invalid instance gate")
        self.gate = gate
        self.settings = dict(beta=beta, strength=strength,
                             collect_after_epochs=collect_after_epochs,
                             enable_after_epochs=enable_after_epochs)
        if gate != "none":
            self.settings["gate"] = gate
        self.gate_counts = torch.zeros(2, device=device, dtype=torch.long)
        self.matrix = torch.zeros(num_classes, num_classes, device=device)
        self.initialized = torch.zeros(num_classes, dtype=torch.bool, device=device)
        self.updates = 0

    def correction(self, logits, labels, epoch):
        """Replace main CE while retaining any other model loss terms."""
        if epoch < self.settings["enable_after_epochs"]:
            return logits.new_zeros(())
        margin = self.matrix[labels] * self.settings["strength"]
        if self.gate != "none":
            with torch.no_grad():
                raw = logits.detach()
                gap = raw.gather(1, labels[:, None]) - raw
                threshold = 0.0 if self.gate == "zero" else margin
                active = gap < threshold
                active.scatter_(1, labels[:, None], False)
                self.gate_counts[0] += (active & (margin > 0)).sum()
                self.gate_counts[1] += logits.size(0) * (logits.size(1) - 1)
            margin = margin * active
        return F.cross_entropy(logits + margin, labels) - F.cross_entropy(logits, labels)

    @torch.no_grad()
    def update(self, logits, labels, epoch):
        if epoch < self.settings["collect_after_epochs"]:
            return
        probabilities = logits.detach().float().softmax(dim=1)
        sums = torch.zeros_like(self.matrix)
        sums.index_add_(0, labels, probabilities)
        counts = torch.bincount(labels, minlength=self.matrix.size(0)).to(sums.dtype)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
            dist.all_reduce(counts)
        present = counts > 0
        means = sums / counts.clamp_min(1).unsqueeze(1)
        beta = self.settings["beta"]
        updated = beta * self.matrix + (1 - beta) * means
        updated = torch.where(self.initialized[:, None], updated, means)
        self.matrix.copy_(torch.where(present[:, None], updated, self.matrix))
        self.matrix.fill_diagonal_(0)
        self.initialized |= present
        self.updates += 1

    def state_dict(self):
        return dict(settings=self.settings, matrix=self.matrix.cpu(),
                    initialized=self.initialized.cpu(), updates=self.updates)

    def load_state_dict(self, state):
        if state["settings"] != self.settings:
            raise ValueError("confusion margin settings changed across resume")
        self.matrix.copy_(state["matrix"])
        self.initialized.copy_(state["initialized"])
        self.updates = state["updates"]
