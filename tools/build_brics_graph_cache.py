#!/usr/bin/env python
"""Build the versioned, CPU-only RDKit/BRICS structure cache."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import os
import time

import pandas as pd
import rdkit
import torch

from models.left.graph.brics_fragment_graph import smiles_to_brics_graph
from models.left.graph.brics_packed import CACHE_FORMAT_VERSION, molecule_graph_to_dict
from tools.config import Config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    source = cfg.model.leftmodel.Allfilename
    output = cfg.model.leftmodel.graph_cache_file
    if os.path.exists(output) and not args.force:
        print("cache already exists: {}".format(output))
        return

    table = pd.read_csv(source, usecols=["drug1", "drug2", "smiles1", "smiles2"])
    name_to_smiles = {}
    for name, smiles in zip(table.drug1, table.smiles1):
        name_to_smiles[str(name)] = str(smiles)
    for name, smiles in zip(table.drug2, table.smiles2):
        name_to_smiles[str(name)] = str(smiles)

    started = time.time()
    graphs = {}
    for index, (name, smiles) in enumerate(name_to_smiles.items(), start=1):
        graphs[name] = molecule_graph_to_dict(smiles_to_brics_graph(smiles))
        if index % 250 == 0 or index == len(name_to_smiles):
            print("built {}/{} drugs".format(index, len(name_to_smiles)), flush=True)

    payload = {
        "format_version": CACHE_FORMAT_VERSION,
        "rdkit_version": rdkit.__version__,
        "source_size": os.path.getsize(source),
        "graphs": graphs,
    }
    os.makedirs(os.path.dirname(output), exist_ok=True)
    temporary = output + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, output)
    print("saved {} drugs to {} in {:.1f}s".format(
        len(graphs), output, time.time() - started
    ))


if __name__ == "__main__":
    main()

