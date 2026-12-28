"""BRICS fragment graphs combined with explicit MolecBioNet pair subgraphs.

The KG branch deliberately mirrors the candidate-independent routing used by
the BRICS G/G+R ablations: one set of routing weights is computed from the
initial node and relation representations and reused by two message layers.
Candidate DDIE text is used only by the optional readout, never by KG message
passing in these first two experiments.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch_geometric.utils import softmax as graph_softmax

from ..builder import CLASSIFIERS
from .brics_ddie_classifier import FragmentMessageLayer
from .optimized_packed_brics_classifier import OptimizedPackedBricsDDIEClassifier
from .packed_brics_ddie_classifier import PackedDDIEReadout
from .sk_evidence import SKEvidenceInteraction
from .layerwise_edge_routing import LayerwiseEdgeRouter


class EventResidualFusion(nn.Module):
    """Add a zero-initialized, task-specific residual to DDIE text vectors.

    Learned rows are indexed by the dataset's true event IDs, not by each
    split's local candidate positions.  This is required because train, val,
    and test contain the same events in different orders.
    """

    def __init__(
        self,
        num_events: int,
        event_dim: int,
        use_for_fragment_attention: bool,
        use_for_scorer: bool,
        learned_only: bool = False,
        use_for_kg_attention: bool = False,
        attention_learned_only: bool = False,
    ):
        super().__init__()
        self.num_events = int(num_events)
        self.use_for_fragment_attention = bool(use_for_fragment_attention)
        self.use_for_kg_attention = bool(use_for_kg_attention)
        self.use_for_scorer = bool(use_for_scorer)
        self.learned_only = bool(learned_only)
        self.attention_learned_only = bool(attention_learned_only)
        self.residual = nn.Embedding(self.num_events, event_dim)
        if self.learned_only:
            nn.init.xavier_uniform_(self.residual.weight)
        else:
            nn.init.zeros_(self.residual.weight)

    def forward(
        self, text_event: torch.Tensor, event_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0 < text_event.size(0) <= self.num_events:
            raise ValueError(
                "Learned event residual expects 1..{} candidates, got {}"
                .format(self.num_events, text_event.size(0))
            )
        event_ids = torch.as_tensor(
            event_ids, dtype=torch.long, device=text_event.device
        ).reshape(-1)
        if event_ids.numel() != text_event.size(0):
            raise ValueError(
                "Expected one true event ID per candidate, got {} IDs for {} candidates"
                .format(event_ids.numel(), text_event.size(0))
            )
        if event_ids.unique().numel() != event_ids.numel():
            raise ValueError("Candidate event IDs must be unique")
        if int(event_ids.min()) < 0 or int(event_ids.max()) >= self.num_events:
            raise ValueError(
                "Candidate event IDs must be in [0, {}]"
                .format(self.num_events - 1)
            )
        learned_event = self.residual(event_ids)
        hybrid_event = (
            learned_event
            if self.learned_only
            else text_event + learned_event
        )
        attention_event = learned_event if self.attention_learned_only else hybrid_event
        fragment_event = (
            attention_event if self.use_for_fragment_attention else text_event
        )
        kg_event = attention_event if self.use_for_kg_attention else text_event
        scorer_event = hybrid_event if self.use_for_scorer else text_event
        return fragment_event, kg_event, scorer_event


def build_kg_candidate_scorer(input_dim, hidden_dims, dropout):
    """Candidate MLP; GELU/dropout after each hidden layer, no output LN."""
    hidden_dims = tuple(hidden_dims)
    if not hidden_dims or any(not isinstance(d, int) or d <= 0 for d in hidden_dims):
        raise ValueError("scorer_hidden_dims must contain positive integers")
    layers = []
    width = input_dim
    for next_width in hidden_dims:
        layers.extend([nn.Linear(width, next_width), nn.GELU(), nn.Dropout(dropout)])
        width = next_width
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class ModalityEvidenceExpert(nn.Module):
    """Interpret one selected evidence stream in the text-event context."""

    def __init__(
        self,
        evidence_dim: int,
        event_dim: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.event_dim = int(event_dim)
        self.network = nn.Sequential(
            nn.Linear(evidence_dim + event_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, evidence_dim),
            nn.LayerNorm(evidence_dim),
        )

    def forward(
        self, text_event: Optional[torch.Tensor], evidence: torch.Tensor
    ) -> torch.Tensor:
        if evidence.ndim != 3:
            raise ValueError(
                "Expected evidence [B,C,D], got {}".format(tuple(evidence.shape))
            )
        if text_event is None:
            # Parameter-matched evidence-only ablation: keep the original
            # event-plus-evidence input width but remove all event information.
            # The event columns of the first linear layer receive zeros.
            text_event = evidence.new_zeros((evidence.size(1), self.event_dim))
        if text_event.ndim != 2:
            raise ValueError(
                "Expected evidence [B,C,D] and text event [C,Q], got {} and {}"
                .format(tuple(evidence.shape), tuple(text_event.shape))
            )
        if evidence.size(1) != text_event.size(0):
            raise ValueError(
                "Evidence has {} candidates but text event has {}"
                .format(evidence.size(1), text_event.size(0))
            )
        event = text_event.unsqueeze(0).expand(evidence.size(0), -1, -1)
        return self.network(torch.cat([event, evidence], dim=-1))


class KGToStructureFiLM(nn.Module):
    """Event-conditioned KG modulation of the existing structure expert."""
    def __init__(self, evidence_dim, event_dim, hidden_dim=128):
        super().__init__()
        self.conditioner = nn.Sequential(
            nn.Linear(event_dim + evidence_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 2 * evidence_dim),
        )
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, structure_expert, raw_kg, event):
        context = event.unsqueeze(0).expand(raw_kg.size(0), -1, -1)
        gamma, beta = self.conditioner(torch.cat([context, raw_kg], -1)).chunk(2, -1)
        return structure_expert + gamma * structure_expert + beta


class DirectSKEvidenceExpert(nn.Module):
    """One MLP on the event and the two untransformed pooled readouts."""
    def __init__(self, evidence_dim, event_dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(event_dim + 2 * evidence_dim, hidden_dim),
            nn.LeakyReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, evidence_dim), nn.LayerNorm(evidence_dim),
        )

    def forward(self, evidence_s, evidence_k, event):
        context = event.unsqueeze(0).expand(evidence_s.size(0), -1, -1)
        return self.network(torch.cat([context, evidence_s, evidence_k], -1))


class AggregatedSKEvidenceExpert(nn.Module):
    """Compose two evidence vectors, then apply an event-conditioned expert."""
    def __init__(self, evidence_dim, event_dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(4 * evidence_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, evidence_dim),
        )
        self.event_expert = ModalityEvidenceExpert(evidence_dim, event_dim, hidden_dim, dropout)

    def forward(self, evidence_s, evidence_k, event):
        if evidence_s.shape != evidence_k.shape or evidence_s.ndim != 3:
            raise ValueError("Expected matching [B,C,D] S/K readout evidence")
        features = torch.cat([evidence_s, evidence_k, evidence_s*evidence_k,
                              (evidence_s-evidence_k).abs()],dim=-1)
        joint = self.fusion(features)
        return self.event_expert(event,joint)


@dataclass
class PackedKGGraph:
    node_ids: torch.Tensor
    node_types: torch.Tensor
    distance_to_a: torch.Tensor
    distance_to_b: torch.Tensor
    node_pair: torch.Tensor
    edge_index: torch.Tensor
    edge_relations: torch.Tensor
    root_a_index: torch.Tensor
    root_b_index: torch.Tensor
    graph_present: torch.Tensor
    batch_size: int


class KGPairGraphStore:
    """Read compressed pair graphs from SQLite and pack a complete batch."""

    def __init__(self, filename: str):
        self.filename = os.path.abspath(filename)
        if not os.path.exists(self.filename):
            raise FileNotFoundError("KG pair graph file not found: {}".format(filename))
        connection = sqlite3.connect(self.filename)
        metadata_rows = connection.execute("SELECT key, value FROM metadata").fetchall()
        connection.close()
        metadata = {key: json.loads(value) for key, value in metadata_rows}
        if metadata.get("format") != "molecbionet_pair_graph_v2":
            raise ValueError(
                "Expected molecbionet_pair_graph_v2, got {!r}".format(
                    metadata.get("format")
                )
            )
        self.feature_vocab_sizes = dict(metadata["feature_vocab_sizes"])
        self.feature_vocab_sizes["distance"] = int(metadata["distance_vocab_size"])
        self.feature_vocabs = metadata["feature_vocabs"]
        self.drug_type_id = int(self.feature_vocabs["type"]["Drug"])
        self._connection: Optional[sqlite3.Connection] = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connection"] = None
        return state

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            uri = "file:{}?mode=ro".format(self.filename)
            self._connection = sqlite3.connect(uri, uri=True)
            self._connection.execute("PRAGMA query_only=ON")
        return self._connection

    @staticmethod
    def _pair_key(drug_a: str, drug_b: str) -> str:
        return "{}||{}".format(drug_a, drug_b)

    @staticmethod
    def _decode(payload: bytes) -> Dict[str, List[int]]:
        return json.loads(zlib.decompress(payload).decode("utf-8"))

    @staticmethod
    def _reverse_orientation(graph: Dict[str, List[int]]) -> Dict[str, List[int]]:
        """Orient a stored B||A graph as requested A||B."""
        node_count = len(graph["node_ids"])
        if node_count < 2:
            raise ValueError("A KG pair graph must contain its two drug roots")
        order = [1, 0] + list(range(2, node_count))
        old_to_new = list(range(node_count))
        old_to_new[0], old_to_new[1] = 1, 0

        def reordered(name: str) -> List[int]:
            values = graph[name]
            return [values[index] for index in order]

        return {
            "node_ids": reordered("node_ids"),
            "node_types": reordered("node_types"),
            "distance_to_a": [graph["distance_to_b"][index] for index in order],
            "distance_to_b": [graph["distance_to_a"][index] for index in order],
            "edge_index": [
                [old_to_new[index] for index in graph["edge_index"][0]],
                [old_to_new[index] for index in graph["edge_index"][1]],
            ],
            "edge_relations": list(graph["edge_relations"]),
        }

    def _lookup_batch(
        self, drug_a_names: Sequence[str], drug_b_names: Sequence[str]
    ) -> List[Tuple[Optional[Dict[str, List[int]]], bool]]:
        direct_keys = [
            self._pair_key(str(a), str(b)) for a, b in zip(drug_a_names, drug_b_names)
        ]
        reverse_keys = [
            self._pair_key(str(b), str(a)) for a, b in zip(drug_a_names, drug_b_names)
        ]
        requested = list(dict.fromkeys(direct_keys + reverse_keys))
        placeholders = ",".join("?" for _ in requested)
        rows = self._connect().execute(
            "SELECT pair_key, graph FROM pairs WHERE pair_key IN ({})".format(placeholders),
            requested,
        ).fetchall()
        payloads = dict(rows)

        result = []
        for direct, reverse in zip(direct_keys, reverse_keys):
            if direct in payloads:
                result.append((self._decode(payloads[direct]), True))
            elif reverse in payloads:
                result.append(
                    (self._reverse_orientation(self._decode(payloads[reverse])), True)
                )
            else:
                result.append((None, False))
        return result

    def pack(self, pair_inputs, device: torch.device) -> PackedKGGraph:
        drug_a_names = [str(value) for value in pair_inputs[0]]
        drug_b_names = [str(value) for value in pair_inputs[1]]
        graphs = self._lookup_batch(drug_a_names, drug_b_names)

        node_ids: List[int] = []
        node_types: List[int] = []
        distance_a: List[int] = []
        distance_b: List[int] = []
        node_pair: List[int] = []
        edge_sources: List[int] = []
        edge_targets: List[int] = []
        edge_relations: List[int] = []
        root_a: List[int] = []
        root_b: List[int] = []
        present: List[bool] = []
        offset = 0

        for pair_index, (graph, is_present) in enumerate(graphs):
            if graph is None:
                graph = {
                    "node_ids": [0, 0],
                    "node_types": [self.drug_type_id, self.drug_type_id],
                    # IDs follow the cached vocabulary: 0->1, unreachable->5.
                    "distance_to_a": [1, 5],
                    "distance_to_b": [5, 1],
                    "edge_index": [[], []],
                    "edge_relations": [],
                }
            count = len(graph["node_ids"])
            if count < 2:
                raise ValueError("KG graph for pair {} has fewer than two roots".format(pair_index))
            if not (
                len(graph["node_types"])
                == len(graph["distance_to_a"])
                == len(graph["distance_to_b"])
                == count
            ):
                raise ValueError("Inconsistent KG node feature lengths")
            if not (
                len(graph["edge_index"][0])
                == len(graph["edge_index"][1])
                == len(graph["edge_relations"])
            ):
                raise ValueError("Inconsistent KG edge feature lengths")

            root_a.append(offset)
            root_b.append(offset + 1)
            node_ids.extend(graph["node_ids"])
            node_types.extend(graph["node_types"])
            distance_a.extend(graph["distance_to_a"])
            distance_b.extend(graph["distance_to_b"])
            node_pair.extend([pair_index] * count)
            edge_sources.extend([index + offset for index in graph["edge_index"][0]])
            edge_targets.extend([index + offset for index in graph["edge_index"][1]])
            edge_relations.extend(graph["edge_relations"])
            present.append(is_present)
            offset += count

        edge_index = torch.tensor(
            [edge_sources, edge_targets], dtype=torch.long, device=device
        )
        if not edge_sources:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        return PackedKGGraph(
            node_ids=torch.tensor(node_ids, dtype=torch.long, device=device),
            node_types=torch.tensor(node_types, dtype=torch.long, device=device),
            distance_to_a=torch.tensor(distance_a, dtype=torch.long, device=device),
            distance_to_b=torch.tensor(distance_b, dtype=torch.long, device=device),
            node_pair=torch.tensor(node_pair, dtype=torch.long, device=device),
            edge_index=edge_index,
            edge_relations=torch.tensor(edge_relations, dtype=torch.long, device=device),
            root_a_index=torch.tensor(root_a, dtype=torch.long, device=device),
            root_b_index=torch.tensor(root_b, dtype=torch.long, device=device),
            graph_present=torch.tensor(present, dtype=torch.bool, device=device),
            batch_size=len(graphs),
        )


class KGNodeEncoder(nn.Module):
    """Initialize KG nodes with configurable drug-root representations."""

    VALID_ROOT_MODES = {"molecule", "entity", "entity_molecule"}

    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        hidden_dim: int,
        dropout: float,
        root_mode: str = "molecule",
    ):
        super().__init__()
        if root_mode not in self.VALID_ROOT_MODES:
            raise ValueError(
                "root_mode must be one of {}, got {!r}".format(
                    sorted(self.VALID_ROOT_MODES), root_mode
                )
            )
        self.root_mode = root_mode
        self.entity = nn.Embedding(vocab_sizes["entity"], hidden_dim, padding_idx=0)
        self.node_type = nn.Embedding(vocab_sizes["type"], hidden_dim, padding_idx=0)
        self.distance_a = nn.Embedding(vocab_sizes["distance"], hidden_dim, padding_idx=0)
        self.distance_b = nn.Embedding(vocab_sizes["distance"], hidden_dim, padding_idx=0)
        self.root_molecule = None
        if root_mode in {"molecule", "entity_molecule"}:
            if root_mode == "entity_molecule":
                # The extra fusion projection must not shift the initialization
                # of the downstream KG reasoner relative to the entity-only
                # control under the same seed.
                cpu_rng_state = torch.get_rng_state()
                self.root_molecule = nn.Linear(
                    hidden_dim, hidden_dim, bias=False
                )
                torch.set_rng_state(cpu_rng_state)
            else:
                self.root_molecule = nn.Linear(
                    hidden_dim, hidden_dim, bias=False
                )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: PackedKGGraph, fragment_batch) -> torch.Tensor:
        type_value = self.node_type(graph.node_types)
        distance_value = self.distance_a(graph.distance_to_a)
        distance_value = distance_value + self.distance_b(graph.distance_to_b)
        nodes = self.entity(graph.node_ids) + type_value + distance_value

        if self.root_mode in {"molecule", "entity_molecule"}:
            molecule_a = torch.stack(
                [atoms.mean(dim=0) for atoms in fragment_batch.atom_a]
            )
            molecule_b = torch.stack(
                [atoms.mean(dim=0) for atoms in fragment_batch.atom_b]
            )
            nodes = nodes.clone()
            root_a = self.root_molecule(molecule_a)
            root_b = self.root_molecule(molecule_b)
            if self.root_mode == "entity_molecule":
                root_a = root_a + self.entity(graph.node_ids[graph.root_a_index])
                root_b = root_b + self.entity(graph.node_ids[graph.root_b_index])
            nodes[graph.root_a_index] = (
                root_a
                + type_value[graph.root_a_index]
                + distance_value[graph.root_a_index]
            )
            nodes[graph.root_b_index] = (
                root_b
                + type_value[graph.root_b_index]
                + distance_value[graph.root_b_index]
            )
        return self.dropout(self.norm(nodes))


class PackedStaticKGReasoner(nn.Module):
    """Exact static-routing analogue of the fragment G reasoner."""

    def __init__(
        self,
        hidden_dim: int,
        relation_vocab_size: int,
        num_layers: int = 2,
        attention_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.relation_embedding = nn.Embedding(
            relation_vocab_size, hidden_dim, padding_idx=0
        )
        self.static_target = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.static_source = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.static_relation = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.null_key = nn.Parameter(torch.empty(attention_dim))
        self.null_bias = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.null_key.unsqueeze(0))
        self.layers = nn.ModuleList(
            [FragmentMessageLayer(hidden_dim, dropout) for _ in range(num_layers)]
        )

    def _static_alpha(
        self, h0: torch.Tensor, edge_index: torch.Tensor, relation: torch.Tensor
    ) -> torch.Tensor:
        if edge_index.size(1) == 0:
            return h0.new_empty((0,))
        source, target = edge_index
        target_query = self.static_target(h0)
        edge_key = self.static_source(h0[source]) + self.static_relation(relation)
        scale = math.sqrt(edge_key.size(-1))
        real_logit = (target_query[target] * edge_key).sum(-1) / scale
        null_logit = (target_query * self.null_key).sum(-1) / scale + self.null_bias
        all_logits = torch.cat([real_logit, null_logit], dim=0)
        all_targets = torch.cat(
            [target, torch.arange(h0.size(0), device=h0.device)], dim=0
        )
        return graph_softmax(all_logits, all_targets, num_nodes=h0.size(0))[
            : source.size(0)
        ]

    @staticmethod
    def _aggregate(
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

    def forward(self, h0: torch.Tensor, graph: PackedKGGraph) -> torch.Tensor:
        relation = self.relation_embedding(graph.edge_relations)
        alpha = self._static_alpha(h0, graph.edge_index, relation)
        h = h0
        for layer_index, layer in enumerate(self.layers):
            if layer_index > 0 and getattr(self, "layerwise_routers", None) is not None:
                alpha = self.layerwise_routers[layer_index - 1](h, graph.edge_index, relation)
            aggregate = self._aggregate(h, graph.edge_index, relation, alpha, layer)
            h = layer.finish(h, aggregate)
        return h0 + h


@CLASSIFIERS.register_module()
class PackedBricsKGClassifier(OptimizedPackedBricsDDIEClassifier):
    """Two experiments: G+KG mean readout and G+KG+R attentive readout."""

    def __init__(
        self,
        *args,
        kg_pair_file: str,
        hidden_dim: int = 128,
        event_dim: int = 256,
        graph_layers: int = 2,
        graph_layerwise_routing: bool = False,
        attention_dim: int = 64,
        dropout: float = 0.1,
        kg_root_mode: str = "molecule",
        include_fragment_evidence: bool = True,
        include_global_pair: bool = False,
        fragment_ddie_attention=None,
        kg_ddie_attention=None,
        learned_event_for_fragment_attention: bool = False,
        learned_event_for_kg_attention: bool = False,
        learned_event_for_scorer: bool = False,
        include_event_in_scorer: bool = True,
        scorer_hidden_dims=None,
        use_modality_evidence_experts: bool = False,
        modality_evidence_expert_use_event: bool = True,
        modality_evidence_expert_use_scorer_event: bool = False,
        learned_event_only: bool = False,
        learned_event_attention_only: bool = False,
        use_aggregated_sk_expert: bool = False,
        aggregated_sk_hidden_dim: int = 128,
        aggregated_sk_input_position: str = "pre_expert",
        aggregated_sk_mode: str = "compose",
        aggregated_sk_keep_single_sources: bool = True,
        use_kg_to_structure_film: bool = False,
        kg_to_structure_film_hidden_dim: int = 128,
        kg_to_structure_film_position: str = "post_expert",
        film_bidirectional: bool = False,
        sk_interaction: str = "none",
        sk_dim: int = 64,
        sk_recompute: bool = True,
        sk_kg_topk: int = 0,
        sk_shared_features: bool = False,
        sk_candidate_chunk_size=None,
        num_events: int = 197,
        seen_labels=None,
        zsl_labels=None,
        gzsl_labels=None,
        **kwargs,
    ):
        kwargs["query_guided_graph"] = False
        super().__init__(
            *args,
            hidden_dim=hidden_dim,
            event_dim=event_dim,
            graph_layers=graph_layers,
            dropout=dropout,
            **kwargs,
        )
        base_attention = bool(self.ddie_attention)
        self.fragment_ddie_attention = (
            base_attention
            if fragment_ddie_attention is None else bool(fragment_ddie_attention)
        )
        self.kg_ddie_attention = (
            base_attention if kg_ddie_attention is None else bool(kg_ddie_attention)
        )
        self.kg_store = KGPairGraphStore(kg_pair_file)
        vocab_sizes = self.kg_store.feature_vocab_sizes
        self.kg_node_encoder = KGNodeEncoder(
            vocab_sizes, hidden_dim, dropout, root_mode=kg_root_mode
        )
        self.kg_reasoner = PackedStaticKGReasoner(
            hidden_dim=hidden_dim,
            relation_vocab_size=vocab_sizes["relation"],
            num_layers=graph_layers,
            attention_dim=attention_dim,
            dropout=dropout,
        )
        self.kg_readout = PackedDDIEReadout(hidden_dim, event_dim)
        self.include_fragment_evidence = bool(include_fragment_evidence)
        self.include_global_pair = include_global_pair
        self.include_event_in_scorer = bool(include_event_in_scorer)
        self.event_ids_by_mode = {
            "train": None if seen_labels is None else tuple(map(int, seen_labels)),
            "zsl": None if zsl_labels is None else tuple(map(int, zsl_labels)),
            "gzsl": None if gzsl_labels is None else tuple(map(int, gzsl_labels)),
        }
        # KG evidence is always present in this classifier.  The fragment
        # stream can be omitted for a true KG-only ablation; atom-GIN outputs
        # may still initialize the two drug roots but no fragment readout is
        # exposed to the candidate scorer.
        scorer_input_dim = hidden_dim
        if self.include_fragment_evidence:
            scorer_input_dim += hidden_dim
        if self.include_event_in_scorer:
            scorer_input_dim += event_dim
        if include_global_pair:
            scorer_input_dim += event_dim
        self.scorer = build_kg_candidate_scorer(
            scorer_input_dim,
            (hidden_dim * 2,) if scorer_hidden_dims is None else scorer_hidden_dims,
            dropout,
        )
        self.event_residual_fusion = None
        if learned_event_only and not (
            learned_event_for_fragment_attention
            or learned_event_for_kg_attention
            or learned_event_for_scorer
        ):
            raise ValueError(
                "learned_event_only requires at least one learned-event route"
            )
        if learned_event_attention_only and (
            learned_event_only or not (
                learned_event_for_fragment_attention or learned_event_for_kg_attention
            )
        ):
            raise ValueError(
                "learned_event_attention_only requires an enabled attention route "
                "and learned_event_only=False to preserve the hybrid scorer"
            )
        if (
            learned_event_for_fragment_attention
            or learned_event_for_kg_attention
            or learned_event_for_scorer
        ):
            # Register this after the existing model has been initialized so
            # adding the ablation does not shift any baseline initialization.
            self.event_residual_fusion = EventResidualFusion(
                num_events=num_events,
                event_dim=event_dim,
                use_for_fragment_attention=learned_event_for_fragment_attention,
                use_for_scorer=learned_event_for_scorer,
                learned_only=learned_event_only,
                use_for_kg_attention=learned_event_for_kg_attention,
                attention_learned_only=learned_event_attention_only,
            )
        self.modality_evidence_experts = None
        self.modality_evidence_expert_use_event = bool(
            modality_evidence_expert_use_event
        )
        self.modality_evidence_expert_use_scorer_event = bool(
            modality_evidence_expert_use_scorer_event
        )
        if (
            self.modality_evidence_expert_use_scorer_event
            and not self.modality_evidence_expert_use_event
        ):
            raise ValueError(
                "Evidence-only modality experts cannot also use scorer events"
            )
        if self.modality_evidence_expert_use_scorer_event and not (
            use_modality_evidence_experts and learned_event_for_scorer
        ):
            raise ValueError(
                "Hybrid evidence-expert context requires enabled modality experts "
                "and learned_event_for_scorer=True"
            )
        if use_modality_evidence_experts:
            # Keep the final scorer width unchanged: each expert replaces its
            # raw 128-D selected evidence with a text-conditioned 128-D view.
            # Register experts last so disabled baselines retain their exact
            # parameter initialization and state-dict structure.
            self.modality_evidence_experts = nn.ModuleDict(
                {
                    "fragment": ModalityEvidenceExpert(
                        hidden_dim, event_dim, hidden_dim * 2, dropout
                    ),
                    "kg": ModalityEvidenceExpert(
                        hidden_dim, event_dim, hidden_dim * 2, dropout
                    ),
                }
            )

        self.sk_shared_features = bool(sk_shared_features)
        self.sk_candidate_chunk_size = sk_candidate_chunk_size
        if sk_candidate_chunk_size is not None and int(sk_candidate_chunk_size) <= 0:
            raise ValueError("sk_candidate_chunk_size must be positive")
        self.sk_interaction = None
        if sk_interaction != "none":
            if not (self.include_fragment_evidence and self.fragment_ddie_attention and self.kg_ddie_attention):
                raise ValueError("S/K interactions require both attentive evidence streams")
            self.sk_interaction = SKEvidenceInteraction(hidden_dim, event_dim, sk_interaction, sk_dim, sk_recompute, sk_kg_topk)
            if sk_interaction != "bidirectional":
                self.scorer = build_kg_candidate_scorer(
                    scorer_input_dim + hidden_dim,
                    (hidden_dim * 2,) if scorer_hidden_dims is None else scorer_hidden_dims,
                    dropout,
                )

        self.aggregated_sk_expert = None
        if aggregated_sk_input_position not in ("pre_expert", "post_expert"):
            raise ValueError("Unknown aggregated S/K input position")
        self.aggregated_sk_input_position = aggregated_sk_input_position
        if aggregated_sk_mode not in ("compose", "direct"):
            raise ValueError("Unknown aggregated S/K mode")
        self.aggregated_sk_mode = aggregated_sk_mode
        self.aggregated_sk_keep_single_sources = bool(aggregated_sk_keep_single_sources)
        if not use_aggregated_sk_expert and not self.aggregated_sk_keep_single_sources:
            raise ValueError("Removing single-source scorer inputs requires a joint branch")
        if use_aggregated_sk_expert:
            if aggregated_sk_input_position == "post_expert" and not use_modality_evidence_experts:
                raise ValueError("Post-expert Compose requires modality experts")
            if not self.include_fragment_evidence or sk_interaction != "none":
                raise ValueError("Aggregated S/K expert requires both streams and no fine-grained S/K interaction")
            joint_type = AggregatedSKEvidenceExpert if aggregated_sk_mode == "compose" else DirectSKEvidenceExpert
            self.aggregated_sk_expert = joint_type(
                hidden_dim,event_dim,aggregated_sk_hidden_dim,dropout)
            self.scorer = build_kg_candidate_scorer(
                scorer_input_dim+hidden_dim-(0 if self.aggregated_sk_keep_single_sources else 2*hidden_dim),
                (hidden_dim*2,) if scorer_hidden_dims is None else scorer_hidden_dims,
                dropout,
            )

        self.kg_to_structure_film = None
        if kg_to_structure_film_position not in ("pre_expert", "post_expert"):
            raise ValueError("Unknown KG-to-S FiLM position")
        self.kg_to_structure_film_position = kg_to_structure_film_position
        if use_kg_to_structure_film:
            if not (use_modality_evidence_experts and self.include_fragment_evidence
                    and self.kg_ddie_attention and self.fragment_ddie_attention
                    and self.modality_evidence_expert_use_scorer_event):
                raise ValueError("KG-to-S FiLM requires both attentive streams and hybrid-event modality experts")
            if use_aggregated_sk_expert or sk_interaction != "none":
                raise ValueError("Run KG-to-S FiLM independently of other S/K interaction modules")
            self.kg_to_structure_film = KGToStructureFiLM(
                hidden_dim, event_dim, kg_to_structure_film_hidden_dim)
        self.structure_to_kg_film = None
        if film_bidirectional:
            if not use_kg_to_structure_film or kg_to_structure_film_position != "post_expert":
                raise ValueError("Bidirectional FiLM requires enabled post-expert FiLM")
            self.structure_to_kg_film = KGToStructureFiLM(
                hidden_dim, event_dim, kg_to_structure_film_hidden_dim)

        self.graph_layerwise_routing = bool(graph_layerwise_routing)
        if self.graph_layerwise_routing:
            for reasoner in (self.reasoner, self.kg_reasoner):
                reasoner.layerwise_routers = nn.ModuleList(
                    [LayerwiseEdgeRouter(reasoner) for _ in range(graph_layers - 1)])

    def _event_ids(self, mode: str, candidate_count: int, device) -> torch.Tensor:
        event_ids = self.event_ids_by_mode.get(mode)
        if event_ids is None:
            raise ValueError(
                "No true event-ID order was configured for mode {!r}".format(mode)
            )
        if len(event_ids) != candidate_count:
            raise ValueError(
                "Mode {!r} has {} configured event IDs but {} candidates"
                .format(mode, len(event_ids), candidate_count)
            )
        return torch.as_tensor(event_ids, dtype=torch.long, device=device)

    def _fragment_representation(self, nodes, event, graph):
        if self.fragment_ddie_attention:
            return self.readout.attentive(
                nodes, event, graph.node_pair, graph.batch_size
            )
        representation = self.readout.mean(
            nodes, graph.node_pair, graph.batch_size
        )
        return representation.unsqueeze(1).expand(-1, event.size(0), -1)

    def _kg_representation(self, nodes, event, graph):
        if self.kg_ddie_attention:
            return self.kg_readout.attentive(
                nodes, event, graph.node_pair, graph.batch_size
            )
        representation = self.kg_readout.mean(
            nodes, graph.node_pair, graph.batch_size
        )
        return representation.unsqueeze(1).expand(-1, event.size(0), -1)

    def forward(self, inputs):
        mode = str(inputs[2][0])
        event_tokens, labels, _ = self.Rightmodel(inputs[0], self._right_input(mode))
        event = event_tokens.mean(dim=1)
        fragment_event = event
        kg_event = event
        scorer_event = event
        if self.event_residual_fusion is not None:
            event_ids = self._event_ids(mode, event.size(0), event.device)
            fragment_event, kg_event, scorer_event = self.event_residual_fusion(
                event, event_ids
            )
        fragment_batch = self.Leftmodel(inputs[0])
        fragment_nodes = None
        if self.include_fragment_evidence:
            fragment_nodes, _ = self.reasoner(
                fragment_batch, event[:1], query_guided=False, guide_intra=False
            )

        # ``fragment_nodes`` is intentionally absent in the KG-only ablation;
        # the packed fragment batch still provides the device and the atom-GIN
        # drug-root representations required by the KG encoder.
        kg_graph = self.kg_store.pack(inputs[0], fragment_batch.h0.device)
        kg_h0 = self.kg_node_encoder(kg_graph, fragment_batch)
        kg_nodes = self.kg_reasoner(kg_h0, kg_graph)

        sk_indices = None
        if self.sk_interaction is not None:
            sk_indices = self.sk_interaction.pair_indices(
                fragment_batch.node_pair, kg_graph.node_pair, fragment_batch.batch_size
            )
        prepared_interaction = None
        if self.sk_interaction is not None and self.sk_shared_features:
            cache = self.sk_interaction.prepare(
                fragment_nodes, kg_nodes, fragment_event, kg_event, scorer_event,
                fragment_batch.node_pair, kg_graph.node_pair, fragment_batch.batch_size,
                self.readout, self.kg_readout, sk_indices,
            )
            interaction_chunk = self.sk_candidate_chunk_size or self.candidate_chunk_size
            pieces = [self.sk_interaction.forward_prepared(cache, begin, min(begin+interaction_chunk,event.size(0)))
                      for begin in range(0,event.size(0),interaction_chunk)]
            if self.sk_interaction.mode == "bidirectional":
                prepared_interaction = tuple(torch.cat([piece[i] for piece in pieces],dim=1) for i in range(2))
            else:
                prepared_interaction = torch.cat(pieces,dim=1)
        logits_chunks = []
        representation_chunks = []
        for start in range(0, event.size(0), self.candidate_chunk_size):
            end = min(start + self.candidate_chunk_size, event.size(0))
            event_chunk = event[start:end]
            fragment_event_chunk = fragment_event[start:end]
            kg_event_chunk = kg_event[start:end]
            scorer_event_chunk = scorer_event[start:end]
            kg_representation = self._kg_representation(
                kg_nodes, kg_event_chunk, kg_graph
            )
            fragment_representation = None
            if self.include_fragment_evidence:
                fragment_representation = self._fragment_representation(
                    fragment_nodes, fragment_event_chunk, fragment_batch
                )
            sk_representation = None
            if prepared_interaction is not None:
                if self.sk_interaction.mode == "bidirectional":
                    fragment_representation = prepared_interaction[0][:,start:end]
                    kg_representation = prepared_interaction[1][:,start:end]
                else:
                    sk_representation = prepared_interaction[:,start:end]
            elif self.sk_interaction is not None:
                interaction = self.sk_interaction(
                    fragment_nodes, kg_nodes, fragment_event_chunk, kg_event_chunk,
                    scorer_event_chunk, fragment_batch.node_pair, kg_graph.node_pair,
                    fragment_batch.batch_size, self.readout, self.kg_readout, sk_indices,
                )
                if self.sk_interaction.mode == "bidirectional":
                    fragment_representation, kg_representation = interaction
                else:
                    sk_representation = interaction
            # Capture the pooled readouts before either existing expert changes them.
            if (self.aggregated_sk_expert is not None
                    and self.aggregated_sk_input_position == "pre_expert"):
                sk_representation = self.aggregated_sk_expert(
                    fragment_representation, kg_representation, scorer_event_chunk)
            film_raw_kg = kg_representation
            film_raw_structure = fragment_representation
            if (self.kg_to_structure_film is not None
                    and self.kg_to_structure_film_position == "pre_expert"):
                fragment_representation = self.kg_to_structure_film(
                    fragment_representation, film_raw_kg, scorer_event_chunk)
            if self.modality_evidence_experts is not None:
                if not self.modality_evidence_expert_use_event:
                    expert_event_chunk = None
                else:
                    expert_event_chunk = (
                        scorer_event_chunk
                        if self.modality_evidence_expert_use_scorer_event
                        else event_chunk
                    )
                if self.include_fragment_evidence:
                    fragment_representation = self.modality_evidence_experts[
                        "fragment"
                    ](expert_event_chunk, fragment_representation)
                kg_representation = self.modality_evidence_experts["kg"](
                    expert_event_chunk, kg_representation
                )
            if (self.kg_to_structure_film is not None
                    and self.kg_to_structure_film_position == "post_expert"):
                fragment_representation = self.kg_to_structure_film(
                    fragment_representation, film_raw_kg, scorer_event_chunk)
                if self.structure_to_kg_film is not None:
                    kg_representation = self.structure_to_kg_film(
                        kg_representation, film_raw_structure, scorer_event_chunk)
            if (self.aggregated_sk_expert is not None
                    and self.aggregated_sk_input_position == "post_expert"):
                sk_representation = self.aggregated_sk_expert(
                    fragment_representation, kg_representation, scorer_event_chunk)
            evidence_streams = [kg_representation]
            if self.include_fragment_evidence:
                evidence_streams.insert(0, fragment_representation)
            if not self.aggregated_sk_keep_single_sources:
                evidence_streams = []
            if sk_representation is not None:
                evidence_streams.append(sk_representation)
            combined = torch.cat(evidence_streams, dim=-1)
            score_features = [combined]
            if self.include_event_in_scorer:
                score_features.insert(
                    0,
                    scorer_event_chunk.unsqueeze(0).expand(
                        fragment_batch.batch_size, -1, -1
                    ),
                )
            if self.include_global_pair:
                score_features.append(
                    fragment_batch.global_pair.unsqueeze(1).expand(
                        -1, event_chunk.size(0), -1
                    )
                )
            score_input = torch.cat(score_features, dim=-1)
            logits_chunks.append(self.scorer(score_input).squeeze(-1))
            representation_chunks.append(combined)

        logits = torch.cat(logits_chunks, dim=1)
        representations = torch.cat(representation_chunks, dim=1)
        labels = torch.as_tensor(labels, dtype=torch.long, device=logits.device)
        main_loss = self.loss(logits, labels)
        semantic_loss = logits.new_zeros(())
        if self.semantic_aux_mode != "none":
            conditioned_event = self.semantic_attention(
                self._semantic_structures(fragment_batch), event_tokens
            )
            semantic_logits = torch.einsum(
                "bd,bcd->bc", fragment_batch.global_pair, conditioned_event
            )
            semantic_loss = self.loss(semantic_logits, labels)
        loss = main_loss + self.semantic_lambda * semantic_loss
        batch_index = torch.arange(
            fragment_batch.batch_size, device=labels.device
        )
        true_representation = representations[batch_index, labels]
        return (
            loss,
            logits,
            labels,
            true_representation,
            event[labels],
        )
