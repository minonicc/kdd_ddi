"""Faster exact kernels for the packed candidate-conditioned reasoner."""

import torch

from ..builder import CLASSIFIERS
from .packed_brics_ddie_classifier import (
    PackedBricsDDIEClassifier,
    PackedDDIEFragmentReasoner,
)


class OptimizedPackedDDIEFragmentReasoner(PackedDDIEFragmentReasoner):
    def _static_candidate_aggregate(
        self, h, edge_index, relation, alpha, layer
    ):
        """Apply candidate-independent INTRA routing as one sparse matmul."""
        candidate_count, node_count, hidden_dim = h.shape
        if edge_index.size(1) == 0:
            return h.new_zeros(h.shape)
        source, target = edge_index
        adjacency = torch.sparse_coo_tensor(
            torch.stack([target, source]),
            alpha,
            (node_count, node_count),
            device=h.device,
        ).coalesce()
        node_value = layer.node_value(h).permute(1, 0, 2).reshape(
            node_count, candidate_count * hidden_dim
        )
        node_aggregate = torch.sparse.mm(adjacency, node_value)
        node_aggregate = node_aggregate.reshape(
            node_count, candidate_count, hidden_dim
        ).permute(1, 0, 2)

        relation_aggregate = h.new_zeros((node_count, hidden_dim))
        relation_aggregate.index_add_(
            0,
            target,
            alpha.unsqueeze(-1) * layer.relation_value(relation),
        )
        return node_aggregate + relation_aggregate.unsqueeze(0)

    def _packed_cross_aggregate(self, h, routes, cross_relation, layer):
        """Selected CROSS targets are unique, so scatter atomics are unnecessary."""
        candidate_count = h.size(0)
        candidate_index = torch.arange(candidate_count, device=h.device).view(1, -1, 1)
        aggregate = h.new_zeros(h.shape)
        for source_index, target_index, target_valid, alpha in routes:
            source_value = layer.node_value(h[candidate_index, source_index])
            source_value = source_value + layer.relation_value(cross_relation)
            target_value = torch.einsum("bcts,bcsd->bctd", alpha, source_value)
            candidate_grid = candidate_index.expand_as(target_index)
            aggregate[candidate_grid[target_valid], target_index[target_valid]] = target_value[
                target_valid
            ]
        return aggregate

    def forward_guided(self, packed, event):
        h0 = packed.h0
        relevance = self.relevance(h0, event)
        p = self.relevance_embedding(relevance.unsqueeze(-1))
        intra_relation = self.relation_embedding.intra(packed.intra_edge_features)
        use_cross_edges = getattr(self, "use_cross_edges", True)
        if use_cross_edges:
            cross_relation = self.relation_embedding.cross(h0.device)
            routes = self._guided_cross_routes(packed, p, relevance)
        if self.guide_intra_active:
            intra_alpha = self._guided_edge_alpha(
                h0, p, packed.intra_edge_index, intra_relation, group=0
            )
        else:
            intra_alpha = self._static_alpha(
                h0, packed.intra_edge_index, intra_relation, group=0
            )

        h = h0.unsqueeze(0).expand(event.size(0), -1, -1)
        for layer in self.layers:
            if self.guide_intra_active:
                aggregate = self._candidate_edge_aggregate(
                    h, packed.intra_edge_index, intra_relation, intra_alpha, layer
                )
            else:
                aggregate = self._static_candidate_aggregate(
                    h, packed.intra_edge_index, intra_relation, intra_alpha, layer
                )
            if use_cross_edges:
                aggregate = aggregate + self._packed_cross_aggregate(
                    h, routes, cross_relation, layer
                )
            h = layer.finish(h, aggregate)
        return h0.unsqueeze(0) + h, relevance


@CLASSIFIERS.register_module()
class OptimizedPackedBricsDDIEClassifier(PackedBricsDDIEClassifier):
    def __init__(
        self,
        *args,
        hidden_dim=128,
        event_dim=256,
        graph_layers=2,
        cross_topk=12,
        use_cross_edges=True,
        dropout=0.1,
        **kwargs,
    ):
        super().__init__(
            *args,
            hidden_dim=hidden_dim,
            event_dim=event_dim,
            graph_layers=graph_layers,
            cross_topk=cross_topk,
            use_cross_edges=use_cross_edges,
            dropout=dropout,
            **kwargs,
        )
        self.reasoner = OptimizedPackedDDIEFragmentReasoner(
            hidden_dim=hidden_dim,
            event_dim=event_dim,
            num_layers=graph_layers,
            topk_per_drug=cross_topk,
            dropout=dropout,
        )
        self.reasoner.use_cross_edges = bool(use_cross_edges)
