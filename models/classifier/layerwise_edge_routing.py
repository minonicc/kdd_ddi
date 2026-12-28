"""Independent per-layer edge attention, including no-message competition."""
import copy
import math
import torch
from torch import nn
from torch_geometric.utils import softmax as graph_softmax


class LayerwiseEdgeRouter(nn.Module):
    def __init__(self, reasoner):
        super().__init__()
        # Copy initialization, not storage; no RNG consumption or baseline shift.
        self.target = copy.deepcopy(reasoner.static_target)
        self.source = copy.deepcopy(reasoner.static_source)
        self.relation = copy.deepcopy(reasoner.static_relation)
        self.null_key = nn.Parameter(reasoner.null_key.detach().clone())
        self.null_bias = nn.Parameter(reasoner.null_bias.detach().clone())

    def forward(self, h, edge_index, relation, group=None):
        if edge_index.size(1) == 0:
            return h.new_empty((0,))
        source, target = edge_index
        query = self.target(h)
        key = self.source(h[source]) + self.relation(relation)
        null_key = self.null_key if group is None else self.null_key[group]
        null_bias = self.null_bias if group is None else self.null_bias[group]
        scale = math.sqrt(key.size(-1))
        real_logits = (query[target] * key).sum(-1) / scale
        null_logits = (query * null_key).sum(-1) / scale + null_bias
        targets = torch.cat([target, torch.arange(h.size(0), device=h.device)])
        return graph_softmax(torch.cat([real_logits, null_logits]), targets,
                             num_nodes=h.size(0))[:source.size(0)]
