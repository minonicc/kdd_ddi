"""Candidate-event-conditioned BRICS fragment graph classifier."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import softmax as graph_softmax
from torch_scatter import scatter_max

from ..builder import CLASSIFIERS, build_left, build_right


class FragmentRelationEmbedding(nn.Module):
    """INTRA/CROSS + cut-bond type + directed BRICS endpoint labels."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.relation = nn.Embedding(2, hidden_dim)
        # Bond id 5 and endpoint id 0 are N/A for CROSS edges.
        self.bond = nn.Embedding(6, hidden_dim)
        self.source_label = nn.Embedding(18, hidden_dim)
        self.target_label = nn.Embedding(18, hidden_dim)
        for embedding in [self.relation, self.bond, self.source_label, self.target_label]:
            nn.init.xavier_uniform_(embedding.weight)

    def intra(self, features: torch.Tensor) -> torch.Tensor:
        relation_id = torch.zeros(features.size(0), dtype=torch.long, device=features.device)
        return (
            self.relation(relation_id)
            + self.bond(features[:, 0])
            + self.source_label(features[:, 1])
            + self.target_label(features[:, 2])
        )

    def cross(self, device: torch.device) -> torch.Tensor:
        return (
            self.relation(torch.tensor(1, device=device))
            + self.bond(torch.tensor(5, device=device))
            + self.source_label(torch.tensor(0, device=device))
            + self.target_label(torch.tensor(0, device=device))
        )


class FragmentMessageLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.node_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.relation_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def finish(self, h: torch.Tensor, aggregate: torch.Tensor) -> torch.Tensor:
        return self.norm(h + self.dropout(self.update(aggregate)))


class DDIEFragmentReasoner(nn.Module):
    """Two-layer graph attention with routing weights fixed within a forward."""

    def __init__(
        self,
        hidden_dim: int,
        event_dim: int,
        num_layers: int = 2,
        topk_per_drug: int = 12,
        relevance_dim: int = 32,
        attention_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.hidden_dim = hidden_dim
        self.topk_per_drug = topk_per_drug
        # Evaluation-only hard pruning for diagnosing redundant CROSS edges.
        # None preserves the trained graph exactly.
        self.cross_eval_topk = None
        self.cross_eval_disable_null = False
        self._cross_eval_stats = None
        self.relation_embedding = FragmentRelationEmbedding(hidden_dim)

        self.relevance_node = nn.Linear(hidden_dim, hidden_dim)
        self.relevance_event = nn.Linear(event_dim, hidden_dim)
        self.relevance_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.relevance_embedding = nn.Sequential(
            nn.Linear(1, relevance_dim),
            nn.GELU(),
        )

        # Static routing is used by G and by INTRA edges in the default QG.
        self.static_target = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.static_source = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.static_relation = nn.Linear(hidden_dim, attention_dim, bias=False)

        # Candidate-guided routing consumes p(rho), not the event vector again.
        self.guided_target = nn.Linear(hidden_dim + relevance_dim, attention_dim, bias=False)
        self.guided_source = nn.Linear(hidden_dim + relevance_dim, attention_dim, bias=False)
        self.guided_relation = nn.Linear(hidden_dim, attention_dim, bias=False)

        # One learned no-message key for each independently-normalized edge group.
        self.null_key = nn.Parameter(torch.empty(2, attention_dim))
        self.null_bias = nn.Parameter(torch.zeros(2))
        nn.init.xavier_uniform_(self.null_key)
        self.layers = nn.ModuleList(
            [FragmentMessageLayer(hidden_dim, dropout) for _ in range(num_layers)]
        )

    def relevance(self, h0: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
        """rho[c, i] from [u_i, v_c, u_i*v_c, |u_i-v_c|]."""
        node = self.relevance_node(h0)
        query = self.relevance_event(event)
        node_expand = node.unsqueeze(0).expand(event.size(0), -1, -1)
        query_expand = query.unsqueeze(1).expand(-1, h0.size(0), -1)
        interaction = torch.cat(
            [
                node_expand,
                query_expand,
                node_expand * query_expand,
                torch.abs(node_expand - query_expand),
            ],
            dim=-1,
        )
        return torch.sigmoid(self.relevance_mlp(interaction).squeeze(-1))

    def _static_alpha(
        self,
        h0: torch.Tensor,
        edge_index: torch.Tensor,
        relation: torch.Tensor,
        group: int,
    ) -> torch.Tensor:
        if edge_index.size(1) == 0:
            return h0.new_empty((0,))
        source, target = edge_index
        target_query = self.static_target(h0)
        edge_key = self.static_source(h0[source]) + self.static_relation(relation)
        real_logit = (target_query[target] * edge_key).sum(-1) / math.sqrt(edge_key.size(-1))
        null_logit = (
            (target_query * self.null_key[group]).sum(-1) / math.sqrt(edge_key.size(-1))
            + self.null_bias[group]
        )
        if group == 1 and self.cross_eval_disable_null:
            if self.training:
                raise RuntimeError(
                    "cross_eval_disable_null is an evaluation-only diagnostic"
                )
            null_logit = torch.full_like(null_logit, -torch.inf)
        if group == 1 and self.cross_eval_topk is not None:
            if self.training:
                raise RuntimeError("cross_eval_topk is an evaluation-only diagnostic")
            topk = int(self.cross_eval_topk)
            if topk < 0:
                raise ValueError("cross_eval_topk must be non-negative")
            keep = torch.zeros_like(real_logit, dtype=torch.bool)
            working = real_logit.clone()
            for _ in range(topk):
                maximum, argmax = scatter_max(
                    working,
                    target,
                    dim=0,
                    dim_size=h0.size(0),
                )
                valid = torch.isfinite(maximum) & (argmax < real_logit.numel())
                if not bool(valid.any()):
                    break
                selected = argmax[valid]
                keep[selected] = True
                working[selected] = -torch.inf

            full_logits = torch.cat([real_logit, null_logit], dim=0)
            all_targets = torch.cat(
                [target, torch.arange(h0.size(0), device=h0.device)], dim=0
            )
            full_alpha = graph_softmax(
                full_logits, all_targets, num_nodes=h0.size(0)
            )
            real_logit = real_logit.masked_fill(~keep, -torch.inf)
        else:
            keep = None
            full_alpha = None
        all_logits = torch.cat([real_logit, null_logit], dim=0)
        all_targets = torch.cat(
            [target, torch.arange(h0.size(0), device=h0.device)], dim=0
        )
        normalized = graph_softmax(
            all_logits, all_targets, num_nodes=h0.size(0)
        )
        if keep is not None:
            if self._cross_eval_stats is None:
                self.reset_cross_eval_stats(h0.device)
            stats = self._cross_eval_stats
            edge_count = source.size(0)
            stats["edge_total"] += edge_count
            stats["edge_kept"] += keep.sum()
            stats["full_real_mass"] += full_alpha[:edge_count].sum()
            stats["kept_full_real_mass"] += full_alpha[:edge_count][keep].sum()
            stats["full_null_mass"] += full_alpha[edge_count:].sum()
            stats["pruned_null_mass"] += normalized[edge_count:].sum()
            stats["target_count"] += h0.size(0)
        return normalized[: source.size(0)]

    def reset_cross_eval_stats(self, device=None):
        if device is None:
            device = self.null_key.device
        self._cross_eval_stats = {
            name: torch.zeros((), dtype=torch.float64, device=device)
            for name in (
                "edge_total",
                "edge_kept",
                "full_real_mass",
                "kept_full_real_mass",
                "full_null_mass",
                "pruned_null_mass",
                "target_count",
            )
        }

    def cross_eval_stats(self):
        if self._cross_eval_stats is None:
            return {}
        values = {
            name: float(value.detach().cpu())
            for name, value in self._cross_eval_stats.items()
        }
        values["edge_fraction"] = values["edge_kept"] / max(
            values["edge_total"], 1.0
        )
        values["full_attention_mass_coverage"] = values[
            "kept_full_real_mass"
        ] / max(values["full_real_mass"], 1e-12)
        values["full_mean_null_weight"] = values["full_null_mass"] / max(
            values["target_count"], 1.0
        )
        values["pruned_mean_null_weight"] = values[
            "pruned_null_mass"
        ] / max(values["target_count"], 1.0)
        return values

    def _guided_edge_alpha(
        self,
        h0: torch.Tensor,
        p: torch.Tensor,
        edge_index: torch.Tensor,
        relation: torch.Tensor,
        group: int,
    ) -> torch.Tensor:
        """Candidate-conditioned alpha[c,e] for a fixed edge list."""
        candidate_count, node_count = p.shape[:2]
        if edge_index.size(1) == 0:
            return h0.new_empty((candidate_count, 0))
        source, target = edge_index
        h_expand = h0.unsqueeze(0).expand(candidate_count, -1, -1)
        target_query = self.guided_target(torch.cat([h_expand, p], dim=-1))
        source_key = self.guided_source(torch.cat([h_expand, p], dim=-1))
        edge_key = source_key[:, source] + self.guided_relation(relation).unsqueeze(0)
        real_logit = (
            target_query[:, target] * edge_key
        ).sum(-1) / math.sqrt(edge_key.size(-1))
        null_logit = (
            (target_query * self.null_key[group]).sum(-1) / math.sqrt(edge_key.size(-1))
            + self.null_bias[group]
        )
        # torch_geometric normalizes dimension 0, so edges precede candidates.
        all_logits = torch.cat([real_logit.transpose(0, 1), null_logit.transpose(0, 1)], dim=0)
        all_targets = torch.cat(
            [target, torch.arange(node_count, device=h0.device)], dim=0
        )
        normalized = graph_softmax(all_logits, all_targets, num_nodes=node_count)
        return normalized[: source.size(0)].transpose(0, 1)

    def _guided_cross_route(
        self,
        h0: torch.Tensor,
        p: torch.Tensor,
        relevance: torch.Tensor,
        num_a: int,
        num_b: int,
    ):
        candidate_count = relevance.size(0)
        k_a = min(self.topk_per_drug, num_a)
        k_b = min(self.topk_per_drug, num_b)
        selected_a = relevance[:, :num_a].topk(k_a, dim=1).indices
        selected_b = relevance[:, num_a:].topk(k_b, dim=1).indices + num_a
        h_expand = h0.unsqueeze(0).expand(candidate_count, -1, -1)
        hp = torch.cat([h_expand, p], dim=-1)
        query = self.guided_target(hp)
        key = self.guided_source(hp)
        cross_relation = self.guided_relation(self.relation_embedding.cross(h0.device))

        def direction(source_index: torch.Tensor, target_index: torch.Tensor):
            batch = torch.arange(candidate_count, device=h0.device).unsqueeze(1)
            source_key = key[batch, source_index] + cross_relation
            target_query = query[batch, target_index]
            logits = torch.einsum("ctd,csd->cts", target_query, source_key)
            logits = logits / math.sqrt(source_key.size(-1))
            null_logits = (
                torch.einsum("ctd,d->ct", target_query, self.null_key[1])
                / math.sqrt(source_key.size(-1))
                + self.null_bias[1]
            )
            alpha = F.softmax(torch.cat([logits, null_logits.unsqueeze(-1)], dim=-1), dim=-1)
            return source_index, target_index, alpha[..., :-1]

        return [direction(selected_a, selected_b), direction(selected_b, selected_a)]

    @staticmethod
    def _full_cross_edges(num_a: int, num_b: int, device: torch.device) -> torch.Tensor:
        a = torch.arange(num_a, device=device)
        b = torch.arange(num_b, device=device) + num_a
        a_to_b_source = a.repeat_interleave(num_b)
        a_to_b_target = b.repeat(num_a)
        return torch.stack(
            [
                torch.cat([a_to_b_source, a_to_b_target]),
                torch.cat([a_to_b_target, a_to_b_source]),
            ],
            dim=0,
        )

    def _static_aggregate(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        relation: torch.Tensor,
        alpha: torch.Tensor,
        layer: FragmentMessageLayer,
    ) -> torch.Tensor:
        aggregate = h.new_zeros(h.shape)
        if edge_index.size(1):
            source, target = edge_index
            message = layer.node_value(h[source]) + layer.relation_value(relation)
            aggregate.index_add_(0, target, alpha.unsqueeze(-1) * message)
        return aggregate

    def _candidate_edge_aggregate(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        relation: torch.Tensor,
        alpha: torch.Tensor,
        layer: FragmentMessageLayer,
    ) -> torch.Tensor:
        aggregate = h.new_zeros(h.shape)
        if edge_index.size(1):
            source, target = edge_index
            message = layer.node_value(h[:, source]) + layer.relation_value(relation).unsqueeze(0)
            aggregate.index_add_(1, target, alpha.unsqueeze(-1) * message)
        return aggregate

    def _candidate_cross_aggregate(
        self,
        h: torch.Tensor,
        routes,
        cross_relation: torch.Tensor,
        layer: FragmentMessageLayer,
    ) -> torch.Tensor:
        aggregate = h.new_zeros(h.shape)
        candidate_count, node_count = h.shape[:2]
        batch = torch.arange(candidate_count, device=h.device).unsqueeze(1)
        for source_index, target_index, alpha in routes:
            values = layer.node_value(h[batch, source_index])
            values = values + layer.relation_value(cross_relation)
            target_values = torch.einsum("cts,csd->ctd", alpha, values)
            flat_index = (
                torch.arange(candidate_count, device=h.device).unsqueeze(1) * node_count
                + target_index
            ).reshape(-1)
            flat_aggregate = aggregate.reshape(candidate_count * node_count, -1)
            flat_aggregate.index_add_(0, flat_index, target_values.reshape(-1, self.hidden_dim))
        return aggregate

    def forward(
        self,
        pair,
        event: torch.Tensor,
        query_guided: bool,
        guide_intra: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h0 = pair.h0
        intra_relation = self.relation_embedding.intra(pair.intra_edge_features)
        cross_relation = self.relation_embedding.cross(h0.device)

        if not query_guided:
            cross_edges = self._full_cross_edges(pair.num_a, pair.num_b, h0.device)
            cross_relations = cross_relation.unsqueeze(0).expand(cross_edges.size(1), -1)
            intra_alpha = self._static_alpha(
                h0, pair.intra_edge_index, intra_relation, group=0
            )
            cross_alpha = self._static_alpha(h0, cross_edges, cross_relations, group=1)
            h = h0
            for layer in self.layers:
                aggregate = self._static_aggregate(
                    h, pair.intra_edge_index, intra_relation, intra_alpha, layer
                )
                aggregate = aggregate + self._static_aggregate(
                    h, cross_edges, cross_relations, cross_alpha, layer
                )
                h = layer.finish(h, aggregate)
            return h0 + h, None

        relevance = self.relevance(h0, event)
        p = self.relevance_embedding(relevance.unsqueeze(-1))
        routes = self._guided_cross_route(
            h0, p, relevance, pair.num_a, pair.num_b
        )
        if guide_intra:
            intra_alpha = self._guided_edge_alpha(
                h0, p, pair.intra_edge_index, intra_relation, group=0
            )
        else:
            intra_alpha = self._static_alpha(
                h0, pair.intra_edge_index, intra_relation, group=0
            )

        h = h0.unsqueeze(0).expand(event.size(0), -1, -1)
        for layer in self.layers:
            if guide_intra:
                aggregate = self._candidate_edge_aggregate(
                    h, pair.intra_edge_index, intra_relation, intra_alpha, layer
                )
            else:
                static_message = layer.node_value(h[:, pair.intra_edge_index[0]])
                static_message = static_message + layer.relation_value(intra_relation).unsqueeze(0)
                aggregate = h.new_zeros(h.shape)
                if pair.intra_edge_index.size(1):
                    aggregate.index_add_(
                        1,
                        pair.intra_edge_index[1],
                        intra_alpha.view(1, -1, 1) * static_message,
                    )
            aggregate = aggregate + self._candidate_cross_aggregate(
                h, routes, cross_relation, layer
            )
            h = layer.finish(h, aggregate)
        return h0.unsqueeze(0) + h, relevance


class DDIEReadout(nn.Module):
    def __init__(self, hidden_dim: int, event_dim: int):
        super().__init__()
        self.query = nn.Linear(event_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.null_key = nn.Parameter(torch.empty(hidden_dim))
        nn.init.normal_(self.null_key, std=hidden_dim ** -0.5)

    def forward(self, nodes: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
        candidate_count = event.size(0)
        if nodes.dim() == 2:
            nodes = nodes.unsqueeze(0).expand(candidate_count, -1, -1)
        query = self.query(event)
        keys = self.key(nodes)
        logits = torch.einsum("cd,cnd->cn", query, keys) / math.sqrt(keys.size(-1))
        null_logit = torch.einsum("cd,d->c", query, self.null_key).unsqueeze(-1)
        attention = F.softmax(torch.cat([logits, null_logit], dim=-1), dim=-1)[:, :-1]
        return torch.einsum("cn,cnd->cd", attention, self.value(nodes))


class LearnedAtomSubstructure(nn.Module):
    """The old learned-query non-BRICS substructure extractor."""

    def __init__(self, hidden_dim: int, num_queries: int = 30):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(num_queries, hidden_dim))
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        nn.init.xavier_uniform_(self.queries)

    def forward(self, atoms: torch.Tensor) -> torch.Tensor:
        query = self.query(self.queries)
        key = self.key(atoms)
        value = self.value(atoms)
        attention = F.softmax(query @ key.transpose(0, 1) / math.sqrt(key.size(-1)), dim=-1)
        return F.relu(self.output(query + attention @ value))


class StructureToEventSemantic(nn.Module):
    """Adaptation of the original Local attention over event-description tokens."""

    def __init__(self, structure_dim: int, event_dim: int):
        super().__init__()
        self.structure_query = nn.Linear(structure_dim, event_dim, bias=False)
        self.event_key = nn.Linear(event_dim, event_dim, bias=False)
        self.event_value = nn.Linear(event_dim, event_dim, bias=False)

    def forward(self, structures: List[torch.Tensor], event_tokens: torch.Tensor) -> torch.Tensor:
        keys = self.event_key(event_tokens)
        values = self.event_value(event_tokens)
        conditioned = []
        for structure in structures:
            query = self.structure_query(structure)
            attention = F.softmax(
                torch.einsum("sd,ctd->cst", query, keys) / math.sqrt(keys.size(-1)),
                dim=-1,
            )
            attended = torch.einsum("cst,ctd->csd", attention, values)
            conditioned.append(attended.mean(dim=1))
        return torch.stack(conditioned, dim=0)


@CLASSIFIERS.register_module()
class BricsDDIEClassifier(nn.Module):
    """Classifier supporting the four graph/readout and three semantic ablations."""

    VALID_SEMANTIC_MODES = {"none", "non_split", "brics"}

    def __init__(
        self,
        leftmodel,
        rightmodel,
        query_guided_graph: bool = True,
        ddie_attention: bool = True,
        guide_intra: bool = False,
        semantic_aux_mode: str = "none",
        semantic_lambda: float = 0.3,
        hidden_dim: int = 128,
        event_dim: int = 256,
        graph_layers: int = 2,
        cross_topk: int = 12,
        dropout: float = 0.1,
        train_rightinput=None,
        val_zsl_rightinput=None,
        val_gzsl_rightinput=None,
        device=None,
        **kwargs,
    ):
        super().__init__()
        if semantic_aux_mode not in self.VALID_SEMANTIC_MODES:
            raise ValueError(
                "semantic_aux_mode must be one of {}".format(sorted(self.VALID_SEMANTIC_MODES))
            )
        self.Leftmodel = build_left(leftmodel)
        self.Rightmodel = build_right(rightmodel)
        self.query_guided_graph = query_guided_graph
        self.ddie_attention = ddie_attention
        self.guide_intra = guide_intra
        self.semantic_aux_mode = semantic_aux_mode
        self.semantic_lambda = semantic_lambda
        self.device_name = device
        self.train_rightinput = train_rightinput
        self.val_zsl_rightinput = val_zsl_rightinput
        self.val_gzsl_rightinput = val_gzsl_rightinput

        self.reasoner = DDIEFragmentReasoner(
            hidden_dim=hidden_dim,
            event_dim=event_dim,
            num_layers=graph_layers,
            topk_per_drug=cross_topk,
            dropout=dropout,
        )
        self.readout = DDIEReadout(hidden_dim, event_dim)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim + event_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )
        self.loss = nn.CrossEntropyLoss()

        if semantic_aux_mode != "none":
            self.semantic_attention = StructureToEventSemantic(hidden_dim, event_dim)
        if semantic_aux_mode == "non_split":
            self.non_split_extractor = LearnedAtomSubstructure(hidden_dim, num_queries=30)

    def _right_input(self, mode: str):
        if mode == "train":
            return self.train_rightinput
        if mode == "zsl":
            return self.val_zsl_rightinput
        if mode == "gzsl":
            return self.val_gzsl_rightinput
        raise ValueError("Unknown dataset mode: {!r}".format(mode))

    def _semantic_structures(self, pairs) -> List[torch.Tensor]:
        if self.semantic_aux_mode == "brics":
            return [pair.h0 for pair in pairs]
        if self.semantic_aux_mode == "non_split":
            return [
                torch.cat(
                    [
                        self.non_split_extractor(pair.atom_a),
                        self.non_split_extractor(pair.atom_b),
                    ],
                    dim=0,
                )
                for pair in pairs
            ]
        return []

    def forward(self, inputs):
        mode = str(inputs[2][0])
        event_tokens, labels, _ = self.Rightmodel(inputs[0], self._right_input(mode))
        event = event_tokens.mean(dim=1)
        pairs = self.Leftmodel(inputs[0])

        logits_per_pair = []
        representations = []
        relevance_values = []
        for pair in pairs:
            nodes, relevance = self.reasoner(
                pair,
                event,
                query_guided=self.query_guided_graph,
                guide_intra=self.guide_intra,
            )
            if self.ddie_attention:
                graph_representation = self.readout(nodes, event)
            elif nodes.dim() == 3:
                graph_representation = nodes.mean(dim=1)
            else:
                graph_representation = nodes.mean(dim=0, keepdim=True).expand(event.size(0), -1)
            logits_per_pair.append(
                self.scorer(torch.cat([event, graph_representation], dim=-1)).squeeze(-1)
            )
            representations.append(graph_representation)
            if relevance is not None:
                relevance_values.append(relevance)

        logits = torch.stack(logits_per_pair, dim=0)
        labels = torch.as_tensor(labels, dtype=torch.long, device=logits.device)
        main_loss = self.loss(logits, labels)
        semantic_loss = logits.new_zeros(())
        semantic_logits = None
        if self.semantic_aux_mode != "none":
            structures = self._semantic_structures(pairs)
            conditioned_event = self.semantic_attention(structures, event_tokens)
            global_pair = torch.stack([pair.global_pair for pair in pairs], dim=0)
            semantic_logits = torch.einsum("bd,bcd->bc", global_pair, conditioned_event)
            semantic_loss = self.loss(semantic_logits, labels)
        total_loss = main_loss + self.semantic_lambda * semantic_loss

        batch = torch.arange(labels.size(0), device=labels.device)
        true_representation = torch.stack(
            [representations[index][labels[index]] for index in range(labels.size(0))], dim=0
        )
        prototype = event[labels]
        diagnostics = {
            "main_loss": main_loss.detach(),
            "semantic_loss": semantic_loss.detach(),
            "semantic_logits": semantic_logits,
            "relevance": relevance_values,
        }
        return (
            total_loss,
            logits,
            labels,
            true_representation,
            prototype,
            diagnostics,
            None,
            None,
        )
