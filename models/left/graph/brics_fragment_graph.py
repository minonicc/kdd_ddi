"""Atom-to-BRICS graph encoder used by the BRICS-DDIE experiments.

The atom graph is encoded once with a one-layer edge-aware GIN.  Atom
representations are then pooled inside RDKit BRICS fragments.  This module
does not perform candidate-event conditioning; that belongs to the fragment
reasoner in the classifier so an unguided graph is only computed once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import BRICS
from torch import nn

from ...builder import LEFT


BRICS_LABELS = [
    "1", "2", "3", "4", "5", "6", "7a", "7b", "8", "9", "10",
    "11", "12", "13", "14", "15", "16",
]
BRICS_LABEL_TO_ID = {label: index + 1 for index, label in enumerate(BRICS_LABELS)}

HYBRIDIZATION_TO_ID = {
    value: index
    for index, value in enumerate(
        [
            Chem.rdchem.HybridizationType.S,
            Chem.rdchem.HybridizationType.SP,
            Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3,
            Chem.rdchem.HybridizationType.SP3D,
            Chem.rdchem.HybridizationType.SP3D2,
            Chem.rdchem.HybridizationType.UNSPECIFIED,
        ]
    )
}
CHIRALITY_TO_ID = {
    value: index
    for index, value in enumerate(
        [
            Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
            Chem.rdchem.ChiralType.CHI_OTHER,
        ]
    )
}
STEREO_TO_ID = {
    value: index
    for index, value in enumerate(
        [
            Chem.rdchem.BondStereo.STEREONONE,
            Chem.rdchem.BondStereo.STEREOANY,
            Chem.rdchem.BondStereo.STEREOZ,
            Chem.rdchem.BondStereo.STEREOE,
            Chem.rdchem.BondStereo.STEREOCIS,
            Chem.rdchem.BondStereo.STEREOTRANS,
        ]
    )
}


def _bounded_id(value: int, maximum: int) -> int:
    """Return a categorical id with the last id reserved for out-of-range."""
    return value if 0 <= value < maximum else maximum


def _bond_type_id(bond: Chem.Bond) -> int:
    mapping = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    return mapping.get(bond.GetBondType(), 4)


@dataclass
class MoleculeGraph:
    atom_features: torch.Tensor
    atom_edge_index: torch.Tensor
    bond_features: torch.Tensor
    atom_to_fragment: torch.Tensor
    fragment_atom_count: torch.Tensor
    fragment_attachment_count: torch.Tensor
    fragment_edge_index: torch.Tensor
    fragment_edge_features: torch.Tensor

    @property
    def num_atoms(self) -> int:
        return int(self.atom_features.size(0))

    @property
    def num_fragments(self) -> int:
        return int(self.fragment_atom_count.size(0))


@dataclass
class EncodedDrug:
    atom: torch.Tensor
    fragment_core: torch.Tensor
    fragment_edge_index: torch.Tensor
    fragment_edge_features: torch.Tensor
    atom_global: torch.Tensor


@dataclass
class EncodedPair:
    h0: torch.Tensor
    side: torch.Tensor
    intra_edge_index: torch.Tensor
    intra_edge_features: torch.Tensor
    atom_a: torch.Tensor
    atom_b: torch.Tensor
    global_pair: torch.Tensor
    num_a: int
    num_b: int


def smiles_to_brics_graph(smiles: str) -> MoleculeGraph:
    """Convert SMILES to an atom graph and its lossless BRICS membership graph."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not parse SMILES: {!r}".format(smiles))

    atom_features = []
    for atom in mol.GetAtoms():
        charge = atom.GetFormalCharge()
        atom_features.append(
            [
                _bounded_id(atom.GetAtomicNum(), 119),
                charge + 5 if -5 <= charge <= 5 else 11,
                int(atom.GetIsAromatic()),
                HYBRIDIZATION_TO_ID.get(atom.GetHybridization(), 7),
                _bounded_id(atom.GetDegree(), 11),
                _bounded_id(atom.GetTotalNumHs(), 9),
                CHIRALITY_TO_ID.get(atom.GetChiralTag(), 4),
            ]
        )

    atom_edges, bond_features = [], []
    for bond in mol.GetBonds():
        feature = [
            _bond_type_id(bond),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),
            STEREO_TO_ID.get(bond.GetStereo(), 6),
        ]
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        atom_edges.extend([(begin, end), (end, begin)])
        bond_features.extend([feature, feature])

    brics_bonds = list(BRICS.FindBRICSBonds(mol))
    cut_indices = []
    for (begin, end), _ in brics_bonds:
        cut_indices.append(mol.GetBondBetweenAtoms(int(begin), int(end)).GetIdx())
    cut_mol = Chem.FragmentOnBonds(mol, cut_indices, addDummies=False) if cut_indices else mol
    fragments = Chem.GetMolFrags(cut_mol, asMols=False, sanitizeFrags=False)

    atom_to_fragment = torch.empty(mol.GetNumAtoms(), dtype=torch.long)
    fragment_atom_count = []
    for fragment_id, atom_ids in enumerate(fragments):
        atom_to_fragment[list(atom_ids)] = fragment_id
        fragment_atom_count.append(len(atom_ids))

    fragment_edges, fragment_edge_features = [], []
    attachment_count = [0] * len(fragments)
    for (begin, end), (begin_label, end_label) in brics_bonds:
        source = int(atom_to_fragment[int(begin)])
        target = int(atom_to_fragment[int(end)])
        if source == target:
            continue
        bond = mol.GetBondBetweenAtoms(int(begin), int(end))
        bond_id = _bond_type_id(bond)
        label_source = BRICS_LABEL_TO_ID.get(str(begin_label), 0)
        label_target = BRICS_LABEL_TO_ID.get(str(end_label), 0)
        fragment_edges.extend([(source, target), (target, source)])
        fragment_edge_features.extend(
            [
                [bond_id, label_source, label_target],
                [bond_id, label_target, label_source],
            ]
        )
        attachment_count[source] += 1
        attachment_count[target] += 1

    return MoleculeGraph(
        atom_features=torch.tensor(atom_features, dtype=torch.long),
        atom_edge_index=(
            torch.tensor(atom_edges, dtype=torch.long).t().contiguous()
            if atom_edges else torch.empty((2, 0), dtype=torch.long)
        ),
        bond_features=(
            torch.tensor(bond_features, dtype=torch.long)
            if bond_features else torch.empty((0, 4), dtype=torch.long)
        ),
        atom_to_fragment=atom_to_fragment,
        fragment_atom_count=torch.tensor(fragment_atom_count, dtype=torch.long),
        fragment_attachment_count=torch.tensor(attachment_count, dtype=torch.long),
        fragment_edge_index=(
            torch.tensor(fragment_edges, dtype=torch.long).t().contiguous()
            if fragment_edges else torch.empty((2, 0), dtype=torch.long)
        ),
        fragment_edge_features=(
            torch.tensor(fragment_edge_features, dtype=torch.long)
            if fragment_edge_features else torch.empty((0, 3), dtype=torch.long)
        ),
    )


class CategoricalFeatureEmbedding(nn.Module):
    def __init__(self, cardinalities: Sequence[int], hidden_dim: int):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, hidden_dim) for cardinality in cardinalities]
        )
        for embedding in self.embeddings:
            nn.init.xavier_uniform_(embedding.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        result = self.embeddings[0](features[:, 0])
        for index, embedding in enumerate(self.embeddings[1:], start=1):
            result = result + embedding(features[:, index])
        return result


class OneLayerEdgeGIN(nn.Module):
    """A one-layer GIN whose messages include all requested bond features."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.atom_embedding = CategoricalFeatureEmbedding(
            [120, 12, 2, 8, 12, 10, 5], hidden_dim
        )
        self.bond_embedding = CategoricalFeatureEmbedding([5, 2, 2, 7], hidden_dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        atom_features: torch.Tensor,
        edge_index: torch.Tensor,
        bond_features: torch.Tensor,
    ) -> torch.Tensor:
        x = self.atom_embedding(atom_features)
        aggregate = x.new_zeros(x.shape)
        if edge_index.numel():
            source, target = edge_index
            messages = x[source] + self.bond_embedding(bond_features)
            aggregate.index_add_(0, target, messages)
        return self.norm(self.mlp((1.0 + self.eps) * x + aggregate))


def _segment_mean_max(values: torch.Tensor, membership: torch.Tensor, count: int):
    mean = values.new_zeros((count, values.size(-1)))
    mean.index_add_(0, membership, values)
    denominator = torch.bincount(membership, minlength=count).clamp_min(1).to(values.dtype)
    mean = mean / denominator.unsqueeze(-1)

    # torch.scatter_reduce is not available in the project's PyTorch 1.11.
    maxima = torch.stack([values[membership == index].max(dim=0).values for index in range(count)])
    return mean, maxima


@LEFT.register_module()
class BricsFragmentEncoder(nn.Module):
    """Create atom and BRICS-fragment representations for a batch of drug pairs."""

    def __init__(
        self,
        Allfilename: str,
        hidden_dim: int = 128,
        output_dim: int = 256,
        dropout: float = 0.1,
        count_vocab_size: int = 32,
        attachment_vocab_size: int = 16,
        **kwargs,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.count_vocab_size = count_vocab_size
        self.attachment_vocab_size = attachment_vocab_size

        table = pd.read_csv(Allfilename, usecols=["drug1", "drug2", "smiles1", "smiles2"])
        self.drugname_smiles: Dict[str, str] = {}
        for name, smiles in zip(table["drug1"], table["smiles1"]):
            self.drugname_smiles[str(name)] = str(smiles)
        for name, smiles in zip(table["drug2"], table["smiles2"]):
            self.drugname_smiles[str(name)] = str(smiles)
        self._graph_cache: Dict[str, MoleculeGraph] = {}

        self.atom_gin = OneLayerEdgeGIN(hidden_dim, dropout)
        self.atom_count_embedding = nn.Embedding(count_vocab_size, hidden_dim)
        self.attachment_embedding = nn.Embedding(attachment_vocab_size, hidden_dim)
        self.side_embedding = nn.Embedding(2, hidden_dim)
        self.fragment_projection = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.global_pair_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(output_dim),
        )

    def _graph(self, drug_name: str) -> MoleculeGraph:
        name = str(drug_name)
        if name not in self._graph_cache:
            if name not in self.drugname_smiles:
                raise KeyError("No SMILES found for drug {!r}".format(name))
            self._graph_cache[name] = smiles_to_brics_graph(self.drugname_smiles[name])
        return self._graph_cache[name]

    def _encode_drugs(self, names: Sequence[str]) -> List[EncodedDrug]:
        graphs = [self._graph(name) for name in names]
        device = next(self.parameters()).device
        atom_features, bonds, edges = [], [], []
        atom_offsets = []
        offset = 0
        for graph in graphs:
            atom_offsets.append(offset)
            atom_features.append(graph.atom_features)
            bonds.append(graph.bond_features)
            edges.append(graph.atom_edge_index + offset)
            offset += graph.num_atoms

        atom_features_tensor = torch.cat(atom_features, dim=0).to(device)
        edge_tensor = torch.cat(edges, dim=1).to(device)
        bond_tensor = torch.cat(bonds, dim=0).to(device)
        atom_h = self.atom_gin(atom_features_tensor, edge_tensor, bond_tensor)

        encoded = []
        for graph, atom_offset in zip(graphs, atom_offsets):
            atoms = atom_h[atom_offset : atom_offset + graph.num_atoms]
            membership = graph.atom_to_fragment.to(device)
            mean, maximum = _segment_mean_max(atoms, membership, graph.num_fragments)
            atom_count = graph.fragment_atom_count.clamp_max(self.count_vocab_size - 1).to(device)
            attachment_count = graph.fragment_attachment_count.clamp_max(
                self.attachment_vocab_size - 1
            ).to(device)
            core = torch.cat(
                [
                    mean,
                    maximum,
                    self.atom_count_embedding(atom_count),
                    self.attachment_embedding(attachment_count),
                ],
                dim=-1,
            )
            encoded.append(
                EncodedDrug(
                    atom=atoms,
                    fragment_core=core,
                    fragment_edge_index=graph.fragment_edge_index.to(device),
                    fragment_edge_features=graph.fragment_edge_features.to(device),
                    atom_global=atoms.mean(dim=0),
                )
            )
        return encoded

    def forward(self, inputs) -> List[EncodedPair]:
        drug_a_names = [str(value) for value in inputs[0]]
        drug_b_names = [str(value) for value in inputs[1]]
        # Encode repeated drugs once within a batch while preserving gradients.
        unique_names = list(dict.fromkeys(drug_a_names + drug_b_names))
        unique_encoded = self._encode_drugs(unique_names)
        encoded_by_name = dict(zip(unique_names, unique_encoded))

        pairs = []
        for name_a, name_b in zip(drug_a_names, drug_b_names):
            drug_a, drug_b = encoded_by_name[name_a], encoded_by_name[name_b]
            num_a = drug_a.fragment_core.size(0)
            num_b = drug_b.fragment_core.size(0)
            side_a = torch.zeros(num_a, dtype=torch.long, device=drug_a.atom.device)
            side_b = torch.ones(num_b, dtype=torch.long, device=drug_a.atom.device)
            side = torch.cat([side_a, side_b])
            core = torch.cat([drug_a.fragment_core, drug_b.fragment_core], dim=0)
            h0 = self.fragment_projection(
                torch.cat([core, self.side_embedding(side)], dim=-1)
            )

            edge_a = drug_a.fragment_edge_index
            edge_b = drug_b.fragment_edge_index + num_a
            intra_edges = torch.cat([edge_a, edge_b], dim=1)
            intra_features = torch.cat(
                [drug_a.fragment_edge_features, drug_b.fragment_edge_features], dim=0
            )
            global_pair = self.global_pair_projection(
                torch.cat([drug_a.atom_global, drug_b.atom_global], dim=-1)
            )
            pairs.append(
                EncodedPair(
                    h0=h0,
                    side=side,
                    intra_edge_index=intra_edges,
                    intra_edge_features=intra_features,
                    atom_a=drug_a.atom,
                    atom_b=drug_b.atom,
                    global_pair=global_pair,
                    num_a=num_a,
                    num_b=num_b,
                )
            )
        return pairs

