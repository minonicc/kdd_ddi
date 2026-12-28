"""Packed real-token S/K interactions with optional event-guided KG Top-K."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.utils import softmax as graph_softmax, to_dense_batch
from torch_scatter import scatter_add
from torch_sparse import SparseTensor


class SKEvidenceInteraction(nn.Module):
    def __init__(self, hidden_dim, event_dim, mode, dim=64, recompute=True, kg_topk=0):
        super().__init__()
        if mode not in {'pair', 'independent', 'bidirectional'}:
            raise ValueError(mode)
        self.mode, self.dim, self.recompute = mode, dim, recompute
        self.kg_topk = int(kg_topk)
        if self.kg_topk < 0:
            raise ValueError("kg_topk must be nonnegative; 0 means full")
        self.s_proj = nn.Linear(hidden_dim, dim)
        self.k_proj = nn.Linear(hidden_dim, dim)
        score_rng = torch.get_rng_state()
        if mode != 'independent':
            self.q_proj = nn.Linear(event_dim, dim)
            self.score_in = nn.Linear(4 * dim, dim)
            self.score_out = nn.Linear(dim, 1)
        if mode != 'bidirectional':
            torch.set_rng_state(score_rng)
        if mode == 'bidirectional':
            self.k_value = nn.Linear(hidden_dim, dim, bias=False)
            self.s_value = nn.Linear(hidden_dim, dim, bias=False)
            self.s_update = nn.Sequential(nn.Linear(hidden_dim + dim, dim), nn.GELU(), nn.Linear(dim, hidden_dim))
            self.k_update = nn.Sequential(nn.Linear(hidden_dim + dim, dim), nn.GELU(), nn.Linear(dim, hidden_dim))
            self.s_scale = nn.Parameter(torch.tensor(0.1))
            self.k_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.pair = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, hidden_dim))

    @staticmethod
    def pair_indices(sg, kg, batch_size):
        ns = torch.bincount(sg, minlength=batch_size)
        nk = torch.bincount(kg, minlength=batch_size)
        count = ns * nk
        group = torch.repeat_interleave(torch.arange(batch_size, device=sg.device), count)
        local = torch.arange(group.numel(), device=sg.device) - torch.repeat_interleave(count.cumsum(0)-count, count)
        sidx = (ns.cumsum(0)-ns)[group] + local.div(nk[group], rounding_mode='floor')
        kidx = (nk.cumsum(0)-nk)[group] + local.remainder(nk[group])
        return sidx, kidx, group

    @staticmethod
    def readout_state(nodes, event, groups, batch_size, readout):
        logits = readout.key(nodes) @ readout.query(event).T / math.sqrt(nodes.size(-1))
        null = (readout.query(event) * readout.null_key).sum(-1)
        all_logits = torch.cat([logits, null[None].expand(batch_size, -1)])
        all_groups = torch.cat([groups, torch.arange(batch_size, device=groups.device)])
        alpha = graph_softmax(all_logits, all_groups, num_nodes=batch_size)[:nodes.size(0)]
        return logits, alpha

    def forward(self, sn, kn, se, ke, q, sg, kg, batch_size, sr, kr, indices=None):
        sl, sa = self.readout_state(sn, se, sg, batch_size, sr)
        kl, ka = self.readout_state(kn, ke, kg, batch_size, kr)
        si, ki, group = self.pair_indices(sg, kg, batch_size) if indices is None else indices
        # Every input required by backward is explicit. Reentrant checkpointing
        # bounds the retained pair activations to one candidate chunk.
        args = (sn, kn, sl, kl, sa, ka, q, si, ki, group, sg, kg, sr.value.weight, kr.value.weight)
        selection = None
        if self.kg_topk and kn.size(0):
            selection = self.select_kg(kl, sg, kg, batch_size, self.kg_topk)
        def run(*values):
            if selection is not None:
                return self._interact_selected(batch_size, selection, *values)
            return self._interact(batch_size, *values)
        if self.training and self.recompute and torch.is_grad_enabled():
            return checkpoint(run, *args, use_reentrant=True)
        return run(*args)

    @staticmethod
    def select_kg(kl, sg, kg, batch_size, topk):
        """Per-event real-token Top-K. Return packed candidate-specific edges."""
        candidates = kl.size(1)
        dense, mask = to_dense_batch(kl, kg, batch_size=batch_size)
        ids, _ = to_dense_batch(torch.arange(kg.numel(), device=kg.device), kg, batch_size=batch_size)
        score, position = dense.transpose(1, 2).masked_fill(~mask[:, None], -torch.inf).topk(min(topk, dense.size(1)), dim=-1)
        selected = ids[:, None].expand(-1, candidates, -1).gather(-1, position)
        selected = selected[score.isfinite()]
        ns = torch.bincount(sg, minlength=batch_size)
        nk = torch.bincount(kg, minlength=batch_size)
        kc = nk.clamp_max(topk).repeat_interleave(candidates)
        sc = ns.repeat_interleave(candidates)
        counts = sc * kc
        bc = torch.repeat_interleave(torch.arange(batch_size*candidates, device=kg.device), counts)
        local = torch.arange(bc.numel(), device=kg.device) - torch.repeat_interleave(counts.cumsum(0)-counts, counts)
        example, event = bc.div(candidates, rounding_mode='floor'), bc.remainder(candidates)
        slocal = local.div(kc[bc], rounding_mode='floor')
        sidx = (ns.cumsum(0)-ns)[example] + slocal
        selected_idx = (kc.cumsum(0)-kc)[bc] + local.remainder(kc[bc])
        kidx = selected[selected_idx]
        pair_offset = (ns*nk).cumsum(0)-ns*nk
        pair_id = pair_offset[example] + slocal*nk[example] + kidx-(nk.cumsum(0)-nk)[example]
        s_target = (sc.cumsum(0)-sc)[bc] + slocal
        s_bc = torch.repeat_interleave(torch.arange(batch_size*candidates, device=kg.device), sc)
        s_original = (ns.cumsum(0)-ns)[s_bc.div(candidates, rounding_mode='floor')] + torch.arange(s_bc.numel(), device=kg.device) - torch.repeat_interleave(sc.cumsum(0)-sc, sc)
        k_bc = torch.repeat_interleave(torch.arange(batch_size*candidates, device=kg.device), kc)
        present = (ns.gt(0) & nk.gt(0)).repeat_interleave(candidates)
        return sidx, kidx, event, bc, pair_id, s_target, selected_idx, s_original, s_bc, selected, k_bc, present

    @staticmethod
    def weighted_sum(weights, values, target, source, count, sorted_target=True):
        """Fused sparse matmul avoids materializing [pairs,candidates,value_dim]."""
        candidates = weights.size(1)
        if weights.size(0) == 0:
            return values.new_zeros((count, candidates, values.size(-1))) + values.sum() * 0 + weights.sum() * 0
        if not sorted_target:
            order = target.argsort()
            target, source, weights = target[order], source[order], weights[order]
        row = (torch.arange(candidates, device=target.device)[:, None] * count + target[None]).reshape(-1)
        col = source[None].expand(candidates, -1).reshape(-1)
        adj = SparseTensor(row=row, col=col, value=weights.T.contiguous().reshape(-1),
                           sparse_sizes=(candidates * count, values.size(0)), is_sorted=True)
        return adj.matmul(values).reshape(candidates, count, values.size(-1)).transpose(0, 1)

    def _interact(self, batch_size, s, k, sl, kl, sa, ka, q, si, ki, group, sg, kg, sv, kv):
        sp, kp = self.s_proj(s), self.k_proj(k)
        product = sp[si] * kp[ki]
        if self.mode != 'independent':
            # Exact affine factorization avoids repeated event concatenation.
            ws, wk, wq, wp = self.score_in.weight.split(self.dim, dim=1)
            base = (torch.nn.functional.linear(sp, ws)[si]
                    + torch.nn.functional.linear(kp, wk)[ki]
                    + torch.nn.functional.linear(product, wp, self.score_in.bias))
            qe = torch.nn.functional.linear(self.q_proj(q), wq)
            c = self.score_out(torch.nn.functional.gelu(base[:, None] + qe[None])).squeeze(-1)
        if self.mode == 'bidirectional':
            bs = graph_softmax(c, si, num_nodes=s.size(0))
            bk = graph_softmax(c, ki, num_nodes=k.size(0))
            hk = self.weighted_sum(bs, self.k_value(k), si, ki, s.size(0))
            hs = self.weighted_sum(bk, self.s_value(s), ki, si, k.size(0), False)
            sc = s[:, None].expand(-1, q.size(0), -1)
            kc = k[:, None].expand(-1, q.size(0), -1)
            ds = self.s_update(torch.cat([sc, hk], -1))
            dk = self.k_update(torch.cat([kc, hs], -1))
            # Skip the update when the opposite source has no real tokens.
            ds = ds * torch.bincount(kg, minlength=batch_size)[sg].gt(0)[:, None, None]
            dk = dk * torch.bincount(sg, minlength=batch_size)[kg].gt(0)[:, None, None]
            zs = scatter_add(sa[..., None] * torch.nn.functional.linear(sc + self.s_scale*ds, sv), sg, dim=0, dim_size=batch_size)
            zk = scatter_add(ka[..., None] * torch.nn.functional.linear(kc + self.k_scale*dk, kv), kg, dim=0, dim_size=batch_size)
            return zs, zk
        w = sl[si] + kl[ki]
        if self.mode == 'pair': w = w + c
        pi = graph_softmax(w, group, num_nodes=batch_size)
        hidden = self.pair[1](self.pair[0](torch.cat([sp[si], kp[ki], product], -1)))
        pooled = self.weighted_sum(pi, hidden, group, torch.arange(group.numel(), device=group.device), batch_size)
        # The final affine map commutes with normalized aggregation.
        present = torch.bincount(sg, minlength=batch_size).gt(0) & torch.bincount(kg, minlength=batch_size).gt(0)
        return self.pair[2](pooled) * present[:, None, None]

    def _interact_selected(self, batch_size, selection, s, k, sl, kl, sa, ka, q, si, ki, group, sg, kg, sv, kv):
        ei, ej, ec, bc, pair_id, starget, ktarget, so, sbc, selected, kbc, present = selection
        candidates = q.size(0)
        sp, kp = self.s_proj(s), self.k_proj(k)
        product = sp[si] * kp[ki]
        if self.mode != 'independent':
            ws, wk, wq, wp = self.score_in.weight.split(self.dim, dim=1)
            base = (torch.nn.functional.linear(sp, ws)[si]
                    + torch.nn.functional.linear(kp, wk)[ki]
                    + torch.nn.functional.linear(product, wp, self.score_in.bias))
            qe = torch.nn.functional.linear(self.q_proj(q), wq)
            c = self.score_out(torch.nn.functional.gelu(base.index_select(0, pair_id) + qe.index_select(0, ec))).squeeze(-1)
        if self.mode == 'bidirectional':
            bs = graph_softmax(c, starget, num_nodes=so.numel())
            bk = graph_softmax(c, ktarget, num_nodes=selected.numel())
            hk = self.weighted_sum(bs[:, None], self.k_value(k), starget, ej, so.numel()).squeeze(1)
            hs = self.weighted_sum(bk[:, None], self.s_value(s), ktarget, ei, selected.numel(), False).squeeze(1)
            ds = self.s_update(torch.cat([s.index_select(0, so), hk], -1))
            dk = self.k_update(torch.cat([k.index_select(0, selected), hs], -1))
            # Retain every unselected KG token unchanged in the original readout.
            zs = scatter_add(sa[..., None]*torch.nn.functional.linear(s,sv)[:,None], sg, dim=0, dim_size=batch_size)
            zk = scatter_add(ka[..., None]*torch.nn.functional.linear(k,kv)[:,None], kg, dim=0, dim_size=batch_size)
            ds = ds * torch.bincount(kg, minlength=batch_size)[sg[so]].gt(0)[:,None]
            dk = dk * torch.bincount(sg, minlength=batch_size)[kg[selected]].gt(0)[:,None]
            delta_s = sa.reshape(-1).index_select(0, so*candidates+sbc.remainder(candidates))[:,None] * torch.nn.functional.linear(self.s_scale*ds,sv)
            delta_k = ka.reshape(-1).index_select(0, selected*candidates+kbc.remainder(candidates))[:,None] * torch.nn.functional.linear(self.k_scale*dk,kv)
            zs = zs + scatter_add(delta_s, sbc, dim=0, dim_size=batch_size*candidates).reshape(batch_size,candidates,-1)
            zk = zk + scatter_add(delta_k, kbc, dim=0, dim_size=batch_size*candidates).reshape(batch_size,candidates,-1)
            return zs, zk
        w = sl.reshape(-1).index_select(0,ei*candidates+ec) + kl.reshape(-1).index_select(0,ej*candidates+ec)
        if self.mode == 'pair': w = w + c
        pi = graph_softmax(w, bc, num_nodes=batch_size*candidates)
        hidden = self.pair[1](self.pair[0](torch.cat([sp[si],kp[ki],product],-1)))
        pooled = self.weighted_sum(pi[:,None], hidden, bc, pair_id, batch_size*candidates).squeeze(1)
        return (self.pair[2](pooled)*present[:,None]).reshape(batch_size,candidates,-1)

    def _shared_features(self, s, k, si, ki):
        """Event-independent features: one differentiable computation per batch."""
        sp, kp = self.s_proj(s), self.k_proj(k)
        product = sp.index_select(0, si) * kp.index_select(0, ki)
        base = s.new_empty((0,))
        hidden = s.new_empty((0,))
        svalue = s.new_empty((0,))
        kvalue = s.new_empty((0,))
        if self.mode != 'independent':
            ws, wk, _, wp = self.score_in.weight.split(self.dim, dim=1)
            base = (torch.nn.functional.linear(sp, ws).index_select(0, si)
                    + torch.nn.functional.linear(kp, wk).index_select(0, ki)
                    + torch.nn.functional.linear(product, wp, self.score_in.bias))
        if self.mode == 'bidirectional':
            svalue, kvalue = self.s_value(s), self.k_value(k)
        else:
            ws, wk, wp = self.pair[0].weight.split(self.dim, dim=1)
            hidden = self.pair[1](
                torch.nn.functional.linear(sp, ws).index_select(0, si)
                + torch.nn.functional.linear(kp, wk).index_select(0, ki)
                + torch.nn.functional.linear(product, wp, self.pair[0].bias))
        return base, hidden, svalue, kvalue

    def prepare(self, s, k, se, ke, q, sg, kg, batch_size, sr, kr, indices=None):
        """Prepare a forward-local cache. Never detach or reuse across batches."""
        sl, sa = self.readout_state(s, se, sg, batch_size, sr)
        kl, ka = self.readout_state(k, ke, kg, batch_size, kr)
        si, ki, group = self.pair_indices(sg, kg, batch_size) if indices is None else indices
        if self.training and self.recompute and torch.is_grad_enabled() and (s.requires_grad or k.requires_grad):
            features = checkpoint(self._shared_features, s, k, si, ki, use_reentrant=True)
        else:
            features = self._shared_features(s, k, si, ki)
        qe = q.new_empty((0,))
        if self.mode != 'independent':
            wq = self.score_in.weight[:, 2*self.dim:3*self.dim]
            qe = torch.nn.functional.linear(self.q_proj(q), wq)
        return dict(s=s, k=k, sl=sl, kl=kl, sa=sa, ka=ka, q=q, qe=qe,
                    si=si, ki=ki, group=group, sg=sg, kg=kg, batch_size=batch_size,
                    sv=sr.value.weight, kv=kr.value.weight, features=features)

    def forward_prepared(self, cache, start, end):
        """Chunk only event-conditioned work; share parameter gradients normally."""
        c = cache
        sl, kl, sa, ka = (c[name][:, start:end] for name in ('sl','kl','sa','ka'))
        qe = c['qe'][start:end] if self.mode != 'independent' else c['qe']
        selection = None
        if self.kg_topk and c['k'].size(0):
            selection = self.select_kg(kl, c['sg'], c['kg'], c['batch_size'], self.kg_topk)
        args = (c['s'], c['k'], sl, kl, sa, ka, c['q'][start:end], qe,
                *c['features'], c['sv'], c['kv'], c['si'], c['ki'], c['group'], c['sg'], c['kg'])
        def run(*values):
            return self._prepared_interaction(c['batch_size'], selection, *values)
        if self.training and self.recompute and torch.is_grad_enabled():
            return checkpoint(run, *args, use_reentrant=True)
        return run(*args)

    def _prepared_interaction(self, batch_size, selection, s, k, sl, kl, sa, ka,
                              q, qe, base, hidden, svalue, kvalue, sv, kv,
                              si, ki, group, sg, kg):
        candidates = q.size(0)
        if selection is None:
            if self.mode != 'independent':
                compat = self.score_out(torch.nn.functional.gelu(base[:,None] + qe[None])).squeeze(-1)
            if self.mode == 'bidirectional':
                bs = graph_softmax(compat, si, num_nodes=s.size(0))
                bk = graph_softmax(compat, ki, num_nodes=k.size(0))
                hk = self.weighted_sum(bs, kvalue, si, ki, s.size(0))
                hs = self.weighted_sum(bk, svalue, ki, si, k.size(0), False)
                sc = s[:,None].expand(-1,candidates,-1)
                kc = k[:,None].expand(-1,candidates,-1)
                ds = self.s_update(torch.cat([sc,hk],-1))
                dk = self.k_update(torch.cat([kc,hs],-1))
                ds = ds * torch.bincount(kg,minlength=batch_size)[sg].gt(0)[:,None,None]
                dk = dk * torch.bincount(sg,minlength=batch_size)[kg].gt(0)[:,None,None]
                zs = scatter_add(sa[...,None]*torch.nn.functional.linear(sc+self.s_scale*ds,sv),sg,dim=0,dim_size=batch_size)
                zk = scatter_add(ka[...,None]*torch.nn.functional.linear(kc+self.k_scale*dk,kv),kg,dim=0,dim_size=batch_size)
                return zs,zk
            w = sl[si] + kl[ki]
            if self.mode == 'pair':w = w + compat
            pi = graph_softmax(w,group,num_nodes=batch_size)
            pooled = self.weighted_sum(pi,hidden,group,torch.arange(group.numel(),device=group.device),batch_size)
            present = torch.bincount(sg,minlength=batch_size).gt(0) & torch.bincount(kg,minlength=batch_size).gt(0)
            return self.pair[2](pooled)*present[:,None,None]
        ei,ej,ec,bc,pair_id,starget,ktarget,so,sbc,selected,kbc,present = selection
        if self.mode != 'independent':
            compat = self.score_out(torch.nn.functional.gelu(base.index_select(0,pair_id)+qe.index_select(0,ec))).squeeze(-1)
        if self.mode == 'bidirectional':
            bs = graph_softmax(compat,starget,num_nodes=so.numel())
            bk = graph_softmax(compat,ktarget,num_nodes=selected.numel())
            hk = self.weighted_sum(bs[:,None],kvalue,starget,ej,so.numel()).squeeze(1)
            hs = self.weighted_sum(bk[:,None],svalue,ktarget,ei,selected.numel(),False).squeeze(1)
            ds = self.s_update(torch.cat([s.index_select(0,so),hk],-1))
            dk = self.k_update(torch.cat([k.index_select(0,selected),hs],-1))
            zs = scatter_add(sa[...,None]*torch.nn.functional.linear(s,sv)[:,None],sg,dim=0,dim_size=batch_size)
            zk = scatter_add(ka[...,None]*torch.nn.functional.linear(k,kv)[:,None],kg,dim=0,dim_size=batch_size)
            ds = ds * torch.bincount(kg,minlength=batch_size)[sg[so]].gt(0)[:,None]
            dk = dk * torch.bincount(sg,minlength=batch_size)[kg[selected]].gt(0)[:,None]
            delta_s = sa.reshape(-1).index_select(0,so*candidates+sbc.remainder(candidates))[:,None]*torch.nn.functional.linear(self.s_scale*ds,sv)
            delta_k = ka.reshape(-1).index_select(0,selected*candidates+kbc.remainder(candidates))[:,None]*torch.nn.functional.linear(self.k_scale*dk,kv)
            zs = zs + scatter_add(delta_s,sbc,dim=0,dim_size=batch_size*candidates).reshape(batch_size,candidates,-1)
            zk = zk + scatter_add(delta_k,kbc,dim=0,dim_size=batch_size*candidates).reshape(batch_size,candidates,-1)
            return zs,zk
        w = sl.reshape(-1).index_select(0,ei*candidates+ec)+kl.reshape(-1).index_select(0,ej*candidates+ec)
        if self.mode == 'pair':w = w + compat
        pi = graph_softmax(w,bc,num_nodes=batch_size*candidates)
        pooled = self.weighted_sum(pi[:,None],hidden,bc,pair_id,batch_size*candidates).squeeze(1)
        return (self.pair[2](pooled)*present[:,None]).reshape(batch_size,candidates,-1)
