"""Disk-cached chemistry and packed batching for BRICS fragment graphs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
import torch
from torch import nn
from torch_scatter import scatter_add, scatter_max

from ...builder import LEFT
from .brics_fragment_graph import BricsFragmentEncoder, MoleculeGraph


CACHE_FORMAT_VERSION = 1


def molecule_graph_to_dict(graph: MoleculeGraph) -> Dict[str, torch.Tensor]:
    return {
        "atom_features": graph.atom_features,
        "atom_edge_index": graph.atom_edge_index,
        "bond_features": graph.bond_features,
        "atom_to_fragment": graph.atom_to_fragment,
        "fragment_atom_count": graph.fragment_atom_count,
        "fragment_attachment_count": graph.fragment_attachment_count,
        "fragment_edge_index": graph.fragment_edge_index,
        "fragment_edge_features": graph.fragment_edge_features,
    }


def molecule_graph_from_dict(values: Dict[str, torch.Tensor]) -> MoleculeGraph:
    return MoleculeGraph(**values)


@dataclass
class PackedPairs:
    h0: torch.Tensor
    node_pair: torch.Tensor
    node_side: torch.Tensor
    pair_ptr: torch.Tensor
    num_a: torch.Tensor
    num_b: torch.Tensor
    intra_edge_index: torch.Tensor
    intra_edge_features: torch.Tensor
    side_a_index: torch.Tensor
    side_a_mask: torch.Tensor
    side_b_index: torch.Tensor
    side_b_mask: torch.Tensor
    atom_a: List[torch.Tensor]
    atom_b: List[torch.Tensor]
    global_pair: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.num_a.numel())

    @property
    def num_nodes(self) -> int:
        return int(self.h0.size(0))


@LEFT.register_module()
class PackedBricsFragmentEncoder(BricsFragmentEncoder):
    """One atom-GIN call and one packed fragment projection per batch."""

    def __init__(self, graph_cache_file: str, require_graph_cache: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.graph_cache_file = graph_cache_file
        self.require_graph_cache = require_graph_cache
        if not os.path.exists(graph_cache_file):
            if require_graph_cache:
                raise FileNotFoundError(
                    "BRICS graph cache not found: {}. Run "
                    "`python tools/build_brics_graph_cache.py --config <config>` first."
                    .format(graph_cache_file)
                )
        else:
            payload = torch.load(graph_cache_file, map_location="cpu")
            if payload.get("format_version") != CACHE_FORMAT_VERSION:
                raise ValueError("Unsupported BRICS cache format: {}".format(graph_cache_file))
            cached = payload["graphs"]
            missing = set(self.drugname_smiles).difference(cached)
            if missing:
                raise ValueError(
                    "BRICS cache is missing {} drugs; rebuild {}".format(
                        len(missing), graph_cache_file
                    )
                )
            self._graph_cache = {
                name: molecule_graph_from_dict(values) for name, values in cached.items()
            }

    def _encode_unique_drugs(self, names):
        graphs = [self._graph(name) for name in names]
        device = next(self.parameters()).device
        atom_features, atom_edges, bond_features = [], [], []
        memberships, atom_offsets, fragment_offsets = [], [], []
        fragment_atom_count, fragment_attachment_count = [], []
        atom_offset = 0
        fragment_offset = 0
        for graph in graphs:
            atom_offsets.append(atom_offset)
            fragment_offsets.append(fragment_offset)
            atom_features.append(graph.atom_features)
            atom_edges.append(graph.atom_edge_index + atom_offset)
            bond_features.append(graph.bond_features)
            memberships.append(graph.atom_to_fragment + fragment_offset)
            fragment_atom_count.append(graph.fragment_atom_count)
            fragment_attachment_count.append(graph.fragment_attachment_count)
            atom_offset += graph.num_atoms
            fragment_offset += graph.num_fragments

        atom_features = torch.cat(atom_features).to(device)
        atom_edges = torch.cat(atom_edges, dim=1).to(device)
        bond_features = torch.cat(bond_features).to(device)
        membership = torch.cat(memberships).to(device)
        atom_h = self.atom_gin(atom_features, atom_edges, bond_features)

        fragment_sum = scatter_add(atom_h, membership, dim=0, dim_size=fragment_offset)
        counts = torch.bincount(membership, minlength=fragment_offset).to(atom_h.dtype)
        fragment_mean = fragment_sum / counts.clamp_min(1).unsqueeze(-1)
        fragment_max = scatter_max(atom_h, membership, dim=0, dim_size=fragment_offset)[0]
        atom_count = torch.cat(fragment_atom_count).clamp_max(
            self.count_vocab_size - 1
        ).to(device)
        attachment_count = torch.cat(fragment_attachment_count).clamp_max(
            self.attachment_vocab_size - 1
        ).to(device)
        fragment_core = torch.cat(
            [
                fragment_mean,
                fragment_max,
                self.atom_count_embedding(atom_count),
                self.attachment_embedding(attachment_count),
            ],
            dim=-1,
        )

        encoded = {}
        for index, (name, graph) in enumerate(zip(names, graphs)):
            atom_start = atom_offsets[index]
            fragment_start = fragment_offsets[index]
            encoded[name] = {
                "atom": atom_h[atom_start : atom_start + graph.num_atoms],
                "fragment_core": fragment_core[
                    fragment_start : fragment_start + graph.num_fragments
                ],
                "fragment_edge_index": graph.fragment_edge_index.to(device),
                "fragment_edge_features": graph.fragment_edge_features.to(device),
                "atom_global": atom_h[
                    atom_start : atom_start + graph.num_atoms
                ].mean(dim=0),
            }
        return encoded

    def forward(self, inputs) -> PackedPairs:
        drug_a_names = [str(value) for value in inputs[0]]
        drug_b_names = [str(value) for value in inputs[1]]
        unique_names = list(dict.fromkeys(drug_a_names + drug_b_names))
        encoded = self._encode_unique_drugs(unique_names)
        device = next(self.parameters()).device

        cores, sides, node_pairs = [], [], []
        intra_edges, intra_features = [], []
        atom_a, atom_b, global_inputs = [], [], []
        num_a_values, num_b_values, pair_ptr = [], [], [0]
        node_offset = 0
        for pair_index, (name_a, name_b) in enumerate(zip(drug_a_names, drug_b_names)):
            a, b = encoded[name_a], encoded[name_b]
            num_a = int(a["fragment_core"].size(0))
            num_b = int(b["fragment_core"].size(0))
            pair_nodes = num_a + num_b
            cores.extend([a["fragment_core"], b["fragment_core"]])
            sides.append(
                torch.cat(
                    [
                        torch.zeros(num_a, dtype=torch.long, device=device),
                        torch.ones(num_b, dtype=torch.long, device=device),
                    ]
                )
            )
            node_pairs.append(
                torch.full((pair_nodes,), pair_index, dtype=torch.long, device=device)
            )
            intra_edges.extend(
                [
                    a["fragment_edge_index"] + node_offset,
                    b["fragment_edge_index"] + node_offset + num_a,
                ]
            )
            intra_features.extend(
                [a["fragment_edge_features"], b["fragment_edge_features"]]
            )
            atom_a.append(a["atom"])
            atom_b.append(b["atom"])
            global_inputs.append(torch.cat([a["atom_global"], b["atom_global"]]))
            num_a_values.append(num_a)
            num_b_values.append(num_b)
            node_offset += pair_nodes
            pair_ptr.append(node_offset)

        core = torch.cat(cores)
        side = torch.cat(sides)
        h0 = self.fragment_projection(torch.cat([core, self.side_embedding(side)], dim=-1))
        num_a = torch.tensor(num_a_values, dtype=torch.long, device=device)
        num_b = torch.tensor(num_b_values, dtype=torch.long, device=device)
        pair_ptr_tensor = torch.tensor(pair_ptr, dtype=torch.long, device=device)

        max_a, max_b = int(num_a.max()), int(num_b.max())
        side_a_index = torch.zeros((len(num_a_values), max_a), dtype=torch.long, device=device)
        side_b_index = torch.zeros((len(num_b_values), max_b), dtype=torch.long, device=device)
        side_a_mask = torch.zeros_like(side_a_index, dtype=torch.bool)
        side_b_mask = torch.zeros_like(side_b_index, dtype=torch.bool)
        for pair_index, (count_a, count_b) in enumerate(zip(num_a_values, num_b_values)):
            start = pair_ptr[pair_index]
            side_a_index[pair_index, :count_a] = torch.arange(
                start, start + count_a, device=device
            )
            side_b_index[pair_index, :count_b] = torch.arange(
                start + count_a, start + count_a + count_b, device=device
            )
            side_a_mask[pair_index, :count_a] = True
            side_b_mask[pair_index, :count_b] = True

        return PackedPairs(
            h0=h0,
            node_pair=torch.cat(node_pairs),
            node_side=side,
            pair_ptr=pair_ptr_tensor,
            num_a=num_a,
            num_b=num_b,
            intra_edge_index=torch.cat(intra_edges, dim=1),
            intra_edge_features=torch.cat(intra_features),
            side_a_index=side_a_index,
            side_a_mask=side_a_mask,
            side_b_index=side_b_index,
            side_b_mask=side_b_mask,
            atom_a=atom_a,
            atom_b=atom_b,
            global_pair=self.global_pair_projection(torch.stack(global_inputs)),
        )

