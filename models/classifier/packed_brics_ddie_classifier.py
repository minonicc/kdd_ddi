"""Packed implementation of the BRICS-DDIE graph classifier.

It preserves the equations in ``brics_ddie_classifier.py`` while removing the
per-pair Python execution loop from graph propagation and readout.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import softmax as graph_softmax
from torch_scatter import scatter_add

from ..builder import CLASSIFIERS, build_left, build_right
from .brics_ddie_classifier import (
    DDIEFragmentReasoner,
    LearnedAtomSubstructure,
    StructureToEventSemantic,
)


class PackedDDIEFragmentReasoner(DDIEFragmentReasoner):
    def _full_cross_edges(self, packed):
        edges = []
        for pair_index in range(packed.batch_size):
            start = int(packed.pair_ptr[pair_index])
            num_a = int(packed.num_a[pair_index])
            num_b = int(packed.num_b[pair_index])
            a = torch.arange(start, start + num_a, device=packed.h0.device)
            b = torch.arange(
                start + num_a, start + num_a + num_b, device=packed.h0.device
            )
            source = a.repeat_interleave(num_b)
            target = b.repeat(num_a)
            edges.append(
                torch.stack(
                    [
                        torch.cat([source, target]),
                        torch.cat([target, source]),
                    ]
                )
            )
        return torch.cat(edges, dim=1)

    def _selected_nodes(self, relevance, indices, mask):
        # relevance: [candidate, packed_node]
        values = relevance[:, indices].permute(1, 0, 2)  # [batch,candidate,node]
        valid = mask.unsqueeze(1).expand(-1, relevance.size(0), -1)
        values = values.masked_fill(~valid, -1e9)
        k = min(self.topk_per_drug, indices.size(1))
        positions = values.topk(k, dim=-1).indices
        expanded_indices = indices.unsqueeze(1).expand(-1, relevance.size(0), -1)
        selected = torch.gather(expanded_indices, 2, positions)
        selected_valid = torch.gather(valid, 2, positions)
        return selected, selected_valid

    def _guided_cross_routes(self, packed, p, relevance):
        selected_a, valid_a = self._selected_nodes(
            relevance, packed.side_a_index, packed.side_a_mask
        )
        selected_b, valid_b = self._selected_nodes(
            relevance, packed.side_b_index, packed.side_b_mask
        )
        h0 = packed.h0
        candidate_count = relevance.size(0)
        candidate_index = torch.arange(candidate_count, device=h0.device).view(1, -1, 1)
        cross_relation = self.guided_relation(self.relation_embedding.cross(h0.device))

        def direction(source_index, source_valid, target_index, target_valid):
            source_hp = torch.cat(
                [h0[source_index], p[candidate_index, source_index]], dim=-1
            )
            target_hp = torch.cat(
                [h0[target_index], p[candidate_index, target_index]], dim=-1
            )
            source_key = self.guided_source(source_hp) + cross_relation
            target_query = self.guided_target(target_hp)
            logits = torch.einsum("bctd,bcsd->bcts", target_query, source_key)
            logits = logits / math.sqrt(source_key.size(-1))
            logits = logits.masked_fill(~source_valid.unsqueeze(-2), -1e9)
            null_logits = (
                torch.einsum("bctd,d->bct", target_query, self.null_key[1])
                / math.sqrt(source_key.size(-1))
                + self.null_bias[1]
            )
            alpha = F.softmax(
                torch.cat([logits, null_logits.unsqueeze(-1)], dim=-1), dim=-1
            )[..., :-1]
            alpha = alpha * source_valid.unsqueeze(-2).to(alpha.dtype)
            alpha = alpha * target_valid.unsqueeze(-1).to(alpha.dtype)
            return source_index, target_index, target_valid, alpha

        return [
            direction(selected_a, valid_a, selected_b, valid_b),
            direction(selected_b, valid_b, selected_a, valid_a),
        ]

    def _packed_cross_aggregate(self, h, routes, cross_relation, layer):
        candidate_count, node_count = h.shape[:2]
        candidate_index = torch.arange(candidate_count, device=h.device).view(1, -1, 1)
        aggregate = h.new_zeros(h.shape)
        flat_aggregate = aggregate.view(candidate_count * node_count, -1)
        for source_index, target_index, target_valid, alpha in routes:
            source_value = layer.node_value(h[candidate_index, source_index])
            source_value = source_value + layer.relation_value(cross_relation)
            target_value = torch.einsum("bcts,bcsd->bctd", alpha, source_value)
            target_value = target_value * target_valid.unsqueeze(-1).to(target_value.dtype)
            flat_index = (
                torch.arange(candidate_count, device=h.device).view(1, -1, 1)
                * node_count
                + target_index
            ).reshape(-1)
            flat_aggregate.index_add_(0, flat_index, target_value.reshape(-1, self.hidden_dim))
        return aggregate

    def forward_unguided(self, packed):
        h0 = packed.h0
        intra_relation = self.relation_embedding.intra(packed.intra_edge_features)
        intra_alpha = self._static_alpha(
            h0, packed.intra_edge_index, intra_relation, group=0
        )
        use_cross_edges = getattr(self, "use_cross_edges", True)
        if use_cross_edges:
            cross_relation = self.relation_embedding.cross(h0.device)
            cross_edges = self._full_cross_edges(packed)
            cross_relations = cross_relation.unsqueeze(0).expand(
                cross_edges.size(1), -1
            )
            cross_alpha = self._static_alpha(
                h0, cross_edges, cross_relations, group=1
            )
        h = h0
        for layer_index, layer in enumerate(self.layers):
            if layer_index > 0 and getattr(self, "layerwise_routers", None) is not None:
                router = self.layerwise_routers[layer_index - 1]
                intra_alpha = router(h, packed.intra_edge_index, intra_relation, group=0)
                if use_cross_edges:
                    cross_alpha = router(h, cross_edges, cross_relations, group=1)
            aggregate = self._static_aggregate(
                h, packed.intra_edge_index, intra_relation, intra_alpha, layer
            )
            if use_cross_edges:
                aggregate = aggregate + self._static_aggregate(
                    h, cross_edges, cross_relations, cross_alpha, layer
                )
            h = layer.finish(h, aggregate)
        return h0 + h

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
                aggregate = h.new_zeros(h.shape)
                if packed.intra_edge_index.size(1):
                    source, target = packed.intra_edge_index
                    message = layer.node_value(h[:, source])
                    message = message + layer.relation_value(intra_relation).unsqueeze(0)
                    aggregate.index_add_(
                        1, target, intra_alpha.view(1, -1, 1) * message
                    )
            if use_cross_edges:
                aggregate = aggregate + self._packed_cross_aggregate(
                    h, routes, cross_relation, layer
                )
            h = layer.finish(h, aggregate)
        return h0.unsqueeze(0) + h, relevance

    def forward(self, packed, event, query_guided, guide_intra=False):
        self.guide_intra_active = guide_intra
        if query_guided:
            return self.forward_guided(packed, event)
        return self.forward_unguided(packed), None


class PackedDDIEReadout(nn.Module):
    def __init__(self, hidden_dim, event_dim):
        super().__init__()
        self.query = nn.Linear(event_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.null_key = nn.Parameter(torch.empty(hidden_dim))
        nn.init.normal_(self.null_key, std=hidden_dim ** -0.5)

    def attentive(self, nodes, event, node_pair, batch_size):
        candidate_count = event.size(0)
        query = self.query(event)
        if nodes.dim() == 2:
            keys = self.key(nodes)
            real_logits = torch.einsum("nd,cd->nc", keys, query)
            values = self.value(nodes).unsqueeze(1).expand(-1, candidate_count, -1)
        else:
            keys = self.key(nodes).transpose(0, 1)
            real_logits = torch.einsum("ncd,cd->nc", keys, query)
            values = self.value(nodes).transpose(0, 1)
        real_logits = real_logits / math.sqrt(query.size(-1))
        null_logits = torch.einsum("cd,d->c", query, self.null_key)
        null_logits = null_logits.unsqueeze(0).expand(batch_size, -1)
        all_logits = torch.cat([real_logits, null_logits], dim=0)
        all_groups = torch.cat(
            [node_pair, torch.arange(batch_size, device=node_pair.device)], dim=0
        )
        attention = graph_softmax(all_logits, all_groups, num_nodes=batch_size)
        real_attention = attention[: node_pair.numel()]
        return scatter_add(
            real_attention.unsqueeze(-1) * values,
            node_pair,
            dim=0,
            dim_size=batch_size,
        )

    @staticmethod
    def mean(nodes, node_pair, batch_size):
        counts = torch.bincount(node_pair, minlength=batch_size).to(nodes.dtype)
        if nodes.dim() == 2:
            pooled = scatter_add(nodes, node_pair, dim=0, dim_size=batch_size)
            return pooled / counts.unsqueeze(-1)
        values = nodes.transpose(0, 1)
        pooled = scatter_add(values, node_pair, dim=0, dim_size=batch_size)
        return pooled / counts.view(-1, 1, 1)


@CLASSIFIERS.register_module()
class PackedBricsDDIEClassifier(nn.Module):
    VALID_SEMANTIC_MODES = {"none", "non_split", "brics"}
    VALID_READOUT_RESIDUAL_MODES = {"none", "plain", "weighted", "ln"}

    def __init__(
        self,
        leftmodel,
        rightmodel,
        query_guided_graph=True,
        ddie_attention=True,
        guide_intra=False,
        semantic_aux_mode="none",
        semantic_lambda=0.3,
        hidden_dim=128,
        event_dim=256,
        graph_layers=2,
        cross_topk=12,
        use_cross_edges=True,
        candidate_chunk_size=64,
        dropout=0.1,
        fragment_readout_residual="none",
        fragment_residual_gamma_init=0.1,
        train_rightinput=None,
        val_zsl_rightinput=None,
        val_gzsl_rightinput=None,
        device=None,
        **kwargs,
    ):
        super().__init__()
        if semantic_aux_mode not in self.VALID_SEMANTIC_MODES:
            raise ValueError("invalid semantic_aux_mode: {}".format(semantic_aux_mode))
        if fragment_readout_residual not in self.VALID_READOUT_RESIDUAL_MODES:
            raise ValueError(
                "invalid fragment_readout_residual: {}".format(
                    fragment_readout_residual
                )
            )
        self.Leftmodel = build_left(leftmodel)
        self.Rightmodel = build_right(rightmodel)
        self.query_guided_graph = query_guided_graph
        self.ddie_attention = ddie_attention
        self.guide_intra = guide_intra
        self.semantic_aux_mode = semantic_aux_mode
        self.semantic_lambda = semantic_lambda
        self.fragment_readout_residual = fragment_readout_residual
        self.candidate_chunk_size = candidate_chunk_size
        self.train_rightinput = train_rightinput
        self.val_zsl_rightinput = val_zsl_rightinput
        self.val_gzsl_rightinput = val_gzsl_rightinput

        self.reasoner = PackedDDIEFragmentReasoner(
            hidden_dim=hidden_dim,
            event_dim=event_dim,
            num_layers=graph_layers,
            topk_per_drug=cross_topk,
            dropout=dropout,
        )
        self.reasoner.use_cross_edges = bool(use_cross_edges)
        self.readout = PackedDDIEReadout(hidden_dim, event_dim)
        if fragment_readout_residual != "none":
            self.fragment_residual_output = nn.Linear(
                hidden_dim, hidden_dim, bias=False
            )
            nn.init.eye_(self.fragment_residual_output.weight)
        if fragment_readout_residual == "weighted":
            gamma_init = float(fragment_residual_gamma_init)
            if not 0.0 < gamma_init < 1.0:
                raise ValueError(
                    "fragment_residual_gamma_init must be between 0 and 1"
                )
            gamma_logit = math.log(gamma_init / (1.0 - gamma_init))
            self.fragment_residual_gamma_logit = nn.Parameter(
                torch.tensor(gamma_logit, dtype=torch.float32)
            )
        if fragment_readout_residual == "ln":
            self.fragment_residual_norm = nn.LayerNorm(hidden_dim)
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
            self.non_split_extractor = LearnedAtomSubstructure(hidden_dim, 30)

    def _right_input(self, mode):
        if mode == "train":
            return self.train_rightinput
        if mode == "zsl":
            return self.val_zsl_rightinput
        if mode == "gzsl":
            return self.val_gzsl_rightinput
        raise ValueError("unknown mode: {}".format(mode))

    def _readout(self, nodes, event, packed):
        if self.ddie_attention:
            attentive = self.readout.attentive(
                nodes, event, packed.node_pair, packed.batch_size
            )
            if self.fragment_readout_residual == "none":
                return attentive
            global_representation = self.readout.mean(
                nodes, packed.node_pair, packed.batch_size
            )
            if global_representation.dim() == 2:
                global_representation = global_representation.unsqueeze(1).expand(
                    -1, event.size(0), -1
                )
            attentive = self.fragment_residual_output(attentive)
            if self.fragment_readout_residual == "plain":
                return global_representation + attentive
            if self.fragment_readout_residual == "weighted":
                gamma = torch.sigmoid(self.fragment_residual_gamma_logit)
                return global_representation + gamma * attentive
            return self.fragment_residual_norm(global_representation + attentive)
        representation = self.readout.mean(nodes, packed.node_pair, packed.batch_size)
        if representation.dim() == 2:
            representation = representation.unsqueeze(1).expand(-1, event.size(0), -1)
        return representation

    def fragment_residual_gamma(self):
        if self.fragment_readout_residual != "weighted":
            return None
        return torch.sigmoid(self.fragment_residual_gamma_logit)

    def _semantic_structures(self, packed):
        if self.semantic_aux_mode == "brics":
            return [
                packed.h0[packed.pair_ptr[index] : packed.pair_ptr[index + 1]]
                for index in range(packed.batch_size)
            ]
        return [
            torch.cat(
                [
                    self.non_split_extractor(packed.atom_a[index]),
                    self.non_split_extractor(packed.atom_b[index]),
                ]
            )
            for index in range(packed.batch_size)
        ]

    def forward(self, inputs):
        mode = str(inputs[2][0])
        event_tokens, labels, _ = self.Rightmodel(inputs[0], self._right_input(mode))
        event = event_tokens.mean(dim=1)
        packed = self.Leftmodel(inputs[0])

        static_nodes = None
        if not self.query_guided_graph:
            static_nodes, _ = self.reasoner(
                packed, event[:1], query_guided=False, guide_intra=False
            )

        logits_chunks, representation_chunks = [], []
        for start in range(0, event.size(0), self.candidate_chunk_size):
            end = min(start + self.candidate_chunk_size, event.size(0))
            event_chunk = event[start:end]
            if self.query_guided_graph:
                nodes, _ = self.reasoner(
                    packed,
                    event_chunk,
                    query_guided=True,
                    guide_intra=self.guide_intra,
                )
            else:
                nodes = static_nodes
            representation = self._readout(nodes, event_chunk, packed)
            logits_chunks.append(
                self.scorer(
                    torch.cat(
                        [
                            event_chunk.unsqueeze(0).expand(packed.batch_size, -1, -1),
                            representation,
                        ],
                        dim=-1,
                    )
                ).squeeze(-1)
            )
            representation_chunks.append(representation)

        logits = torch.cat(logits_chunks, dim=1)
        representations = torch.cat(representation_chunks, dim=1)
        labels = torch.as_tensor(labels, dtype=torch.long, device=logits.device)
        main_loss = self.loss(logits, labels)
        semantic_loss = logits.new_zeros(())
        if self.semantic_aux_mode != "none":
            conditioned = self.semantic_attention(
                self._semantic_structures(packed), event_tokens
            )
            semantic_logits = torch.einsum(
                "bd,bcd->bc", packed.global_pair, conditioned
            )
            semantic_loss = self.loss(semantic_logits, labels)
        total_loss = main_loss + self.semantic_lambda * semantic_loss
        batch_index = torch.arange(packed.batch_size, device=labels.device)
        true_representation = representations[batch_index, labels]
        return total_loss, logits, labels, true_representation, event[labels]
