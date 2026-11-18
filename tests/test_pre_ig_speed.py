"""Verify nested and adaptive node schedules against the original right-endpoint rule."""
import unittest
import torch

from scripts.benchmark_pre_ig_adaptive import integrate
from scripts.run_pre_ig_speed import RULES, integrated_gradients, mask, nested


class PreIGSpeedTest(unittest.TestCase):
    def test_nested_and_extension_match_independent_rule(self):
        generator=torch.Generator().manual_seed(401)
        features=tuple(torch.randn((n,10),generator=generator).bfloat16() for n in (10,17))
        calls=[]
        def evaluate(features):
            calls.append(torch.is_grad_enabled())
            a,b=[v.bfloat16().float() for v in features]
            return a.sin().sum()*b.cos().sum()+b.square().sum()
        combined=nested(features,evaluate)
        self.assertEqual(sum(calls),10)
        refs={}
        for steps,(scores,diagnostics) in combined.items():
            expected,reference=integrated_gradients(features,evaluate,steps)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(scores,expected)))
            self.assertEqual(diagnostics,reference)
            refs[steps]=expected
        refs[50]=integrated_gradients(features,evaluate,50)[0]
        for rule in RULES:
            for threshold,expected_steps in [(1.,10),(-1.,50)]:
                calls.clear()
                scores,_,did_extend=integrate(features,evaluate,rule,threshold)
                self.assertEqual(sum(calls),expected_steps)
                self.assertEqual(did_extend,expected_steps==50)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(scores,refs[expected_steps])))
                self.assertEqual(mask(scores,rule),mask(refs[expected_steps],rule))


if __name__=='__main__':unittest.main()
