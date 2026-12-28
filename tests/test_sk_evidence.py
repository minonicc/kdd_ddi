import unittest
import torch
from models.classifier.sk_evidence import SKEvidenceInteraction
from models.classifier.packed_brics_ddie_classifier import PackedDDIEReadout


class SKTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.s = torch.randn(5, 8, requires_grad=True)
        self.k = torch.randn(4, 8, requires_grad=True)
        self.sg = torch.tensor([0,0,1,1,1])
        self.kg = torch.tensor([0,0,0,1])
        self.q = torch.randn(3, 6, requires_grad=True)
        self.sr, self.kr = PackedDDIEReadout(8,6), PackedDDIEReadout(8,6)

    def call(self, module):
        return module(self.s,self.k,self.q,self.q,self.q,self.sg,self.kg,2,self.sr,self.kr)

    def test_independent_matches_real_pair_enumeration(self):
        module = SKEvidenceInteraction(8,6,'independent',4,False)
        actual = self.call(module)
        expected = []
        for b in range(2):
            s, k = self.s[self.sg==b], self.k[self.kg==b]
            sl = self.sr.key(s) @ self.sr.query(self.q).T / 8**0.5
            kl = self.kr.key(k) @ self.kr.query(self.q).T / 8**0.5
            sp,kp = module.s_proj(s),module.k_proj(k)
            p = torch.stack([module.pair(torch.cat([si,kj,si*kj])) for si in sp for kj in kp])
            weights = (sl[:,None]+kl[None,:]).reshape(-1,3).softmax(0)
            expected.append(weights.T @ p)
        torch.testing.assert_close(actual,torch.stack(expected))

    def test_pair_matches_unfactored_formula_and_candidate_reordering(self):
        module = SKEvidenceInteraction(8,6,'pair',4,False)
        actual = self.call(module)
        expected = []
        for b in range(2):
            s,k=self.s[self.sg==b],self.k[self.kg==b]
            sp,kp,qp=module.s_proj(s),module.k_proj(k),module.q_proj(self.q)
            sl=self.sr.key(s) @ self.sr.query(self.q).T / 8**0.5
            kl=self.kr.key(k) @ self.kr.query(self.q).T / 8**0.5
            values=[]; scores=[]
            for i,si in enumerate(sp):
                for j,kj in enumerate(kp):
                    values.append(module.pair(torch.cat([si,kj,si*kj])))
                    score=torch.stack([module.score_out(torch.nn.functional.gelu(module.score_in(torch.cat([si,kj,qi,si*kj])))).squeeze() for qi in qp])
                    scores.append(sl[i]+kl[j]+score)
            expected.append(torch.stack(scores).softmax(0).T @ torch.stack(values))
        torch.testing.assert_close(actual,torch.stack(expected))
        order=torch.tensor([2,0,1])
        reordered=module(self.s,self.k,self.q[order],self.q[order],self.q[order],self.sg,self.kg,2,self.sr,self.kr)
        torch.testing.assert_close(reordered,actual[:,order])

    def test_fused_sparse_aggregation_gradients(self):
        w=torch.randn(5,3,requires_grad=True)
        v=torch.randn(4,7,requires_grad=True)
        target=torch.tensor([0,0,1,1,2]);source=torch.tensor([0,2,1,3,2])
        actual=SKEvidenceInteraction.weighted_sum(w,v,target,source,3)
        expected=torch.stack([(w[target==b,:,None]*v[source[target==b],None]).sum(0) for b in range(3)])
        torch.testing.assert_close(actual,expected)
        ga=torch.autograd.grad(actual.square().sum(),(w,v),retain_graph=True)
        ge=torch.autograd.grad(expected.square().sum(),(w,v))
        for a,e in zip(ga,ge):torch.testing.assert_close(a,e)

    def test_topk_covering_all_tokens_matches_full_outputs_and_gradients(self):
        for mode in ['pair','independent','bidirectional']:
            module=SKEvidenceInteraction(8,6,mode,4,False)
            full=self.call(module)
            fulls=full if isinstance(full,tuple) else (full,)
            params=tuple(module.parameters())+(self.s,self.k,self.q)
            gf=torch.autograd.grad(sum(x.square().sum() for x in fulls),params)
            module.kg_topk=10
            selected=self.call(module)
            sels=selected if isinstance(selected,tuple) else (selected,)
            gs=torch.autograd.grad(sum(x.square().sum() for x in sels),params)
            for a,b in zip(fulls,sels):torch.testing.assert_close(a,b)
            for a,b in zip(gf,gs):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)

    def test_topk_independent_matches_event_specific_enumeration(self):
        module=SKEvidenceInteraction(8,6,'independent',4,True,1)
        actual=self.call(module)
        expected=[]
        for b in range(2):
            s,k=self.s[self.sg==b],self.k[self.kg==b]
            sl=self.sr.key(s) @ self.sr.query(self.q).T / 8**0.5
            kl=self.kr.key(k) @ self.kr.query(self.q).T / 8**0.5
            sp,kp=module.s_proj(s),module.k_proj(k)
            events=[]
            for c in range(3):
                kj=kp[kl[:,c].argmax()]
                values=torch.stack([module.pair(torch.cat([si,kj,si*kj])) for si in sp])
                events.append(sl[:,c].softmax(0) @ values)
            expected.append(torch.stack(events))
        torch.testing.assert_close(actual,torch.stack(expected))
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(self.q.grad).all())

    def test_shared_features_match_chunked_outputs_and_gradients(self):
        for mode in ['pair','independent','bidirectional']:
            for topk in [0,1]:
                for recompute in [False,True]:
                    module=SKEvidenceInteraction(8,6,mode,4,recompute,topk)
                    params=tuple(module.parameters())+tuple(self.sr.parameters())+tuple(self.kr.parameters())+(self.s,self.k,self.q)
                    def run(shared):
                        for p in params:p.grad=None
                        cache=module.prepare(self.s,self.k,self.q,self.q,self.q,self.sg,self.kg,2,self.sr,self.kr) if shared else None
                        pieces=[]
                        for start,end in [(0,2),(2,3)]:
                            pieces.append(module.forward_prepared(cache,start,end) if shared else module(self.s,self.k,self.q[start:end],self.q[start:end],self.q[start:end],self.sg,self.kg,2,self.sr,self.kr))
                        outputs=tuple(torch.cat([p[i] for p in pieces],1) for i in range(2)) if mode=='bidirectional' else (torch.cat(pieces,1),)
                        sum(o.square().sum() for o in outputs).backward()
                        return tuple(o.detach().clone() for o in outputs),tuple(None if p.grad is None else p.grad.clone() for p in params)
                    reference,rg=run(False)
                    shared,sg=run(True)
                    for a,b in zip(reference,shared):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
                    for a,b in zip(rg,sg):
                        if a is None or b is None:self.assertIs(a,b)
                        else:torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)

    def test_shared_features_keep_gradients_with_frozen_encoders(self):
        for mode in ['pair','independent','bidirectional']:
            module=SKEvidenceInteraction(8,6,mode,4,True)
            cache=module.prepare(self.s.detach(),self.k.detach(),self.q,self.q,self.q,self.sg,self.kg,2,self.sr,self.kr)
            out=module.forward_prepared(cache,0,3)
            outputs=out if isinstance(out,tuple) else (out,)
            sum(x.square().sum() for x in outputs).backward()
            for name,p in module.named_parameters():
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)

    def test_zero_enhancement_exactly_recovers_null_readout(self):
        module = SKEvidenceInteraction(8,6,'bidirectional',4,False)
        module.s_scale.data.zero_(); module.k_scale.data.zero_()
        zs,zk=self.call(module)
        torch.testing.assert_close(zs,self.sr.attentive(self.s,self.q,self.sg,2))
        torch.testing.assert_close(zk,self.kr.attentive(self.k,self.q,self.kg,2))

    def test_checkpoint_gradients_and_empty_sources(self):
        for mode in ['pair','independent','bidirectional']:
            module = SKEvidenceInteraction(8,6,mode,4,True)
            result = self.call(module)
            loss=sum(x.square().sum() for x in result) if isinstance(result,tuple) else result.square().sum()
            loss.backward()
            for name,p in module.named_parameters():
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)
            empty_k=self.k[:0]
            result=module(self.s,empty_k,self.q,self.q,self.q,self.sg,self.kg[:0],2,self.sr,self.kr)
            if mode=='bidirectional':
                torch.testing.assert_close(result[0],self.sr.attentive(self.s,self.q,self.sg,2))
                self.assertEqual(result[1].abs().sum().item(),0)
            else:
                self.assertEqual(result.abs().sum().item(),0)

if __name__=='__main__': unittest.main()
