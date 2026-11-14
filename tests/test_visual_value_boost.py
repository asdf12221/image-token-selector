import types
import unittest
import torch
from evaluation.visual_value_boost import selected_positions, clone_and_boost


class ValueBoostTests(unittest.TestCase):
    def test_mapping_multimage_and_random_nested(self):
        ids=torch.tensor([[8,9,9,9,8,9,9,9,9,8]])
        pos, checks=selected_positions(ids,9,[3,4],[[1,1,-1],[0,3,2,1]],50,'gold',0)
        self.assertEqual(pos,[1,6,7])
        self.assertEqual([c['selected'] for c in checks],[1,2])
        small,_=selected_positions(ids,9,[3,4],[[0]*3,[0]*4],25,'random',0)
        large,_=selected_positions(ids,9,[3,4],[[0]*3,[0]*4],75,'random',0)
        self.assertTrue(set(small)<=set(large))

    def test_cache_no_leakage(self):
        v=torch.arange(40,dtype=torch.bfloat16).reshape(1,2,5,4)
        c=types.SimpleNamespace(layers=[types.SimpleNamespace(keys=v.clone(),values=v.clone()),
            types.SimpleNamespace(conv_states=[torch.ones(2,3)],recurrent_states=[torch.ones(2,4)])])
        out,audit=clone_and_boost(c,['full_attention','linear_attention'],[1,3],2)
        self.assertTrue(torch.equal(c.layers[0].values,v))
        self.assertTrue(torch.equal(out.layers[0].values[:,:,1],2*v[:,:,1]))
        self.assertTrue(torch.equal(out.layers[0].values[:,:,2],v[:,:,2]))
        self.assertTrue(torch.equal(out.layers[1].recurrent_states[0],c.layers[1].recurrent_states[0]))
        self.assertTrue(audit[0]['keys_unchanged'])
        same,_=clone_and_boost(c,['full_attention','linear_attention'],[1,3],1)
        self.assertTrue(torch.equal(same.layers[0].values,v))

    def test_invalid_position_and_factor(self):
        v=torch.ones(1,1,2,2)
        c=types.SimpleNamespace(layers=[types.SimpleNamespace(keys=v,values=v)])
        with self.assertRaises(ValueError):clone_and_boost(c,['full_attention'],[0],float('nan'))
        with self.assertRaises(AssertionError):clone_and_boost(c,['full_attention'],[2],2)

    def test_transformers_hybrid_cache(self):
        from transformers import Qwen3_5TextConfig,DynamicCache
        cfg=Qwen3_5TextConfig(num_hidden_layers=2,layer_types=['linear_attention','full_attention'])
        c=DynamicCache(config=cfg)
        c.update_conv_state(torch.ones(1,4,4),0)
        c.update_recurrent_state(torch.ones(1,2,3,3),0)
        v=torch.arange(24,dtype=torch.bfloat16).reshape(1,2,3,4)
        c.update(v.clone(),v.clone(),1)
        out,audit=clone_and_boost(c,cfg.layer_types,[0,2],2)
        self.assertTrue(torch.equal(out.layers[0].conv_states[0],c.layers[0].conv_states[0]))
        self.assertTrue(torch.equal(out.layers[1].values[:,:,0],2*v[:,:,0]))
        self.assertEqual(audit[0]['layer'],1)


if __name__=='__main__':unittest.main()
