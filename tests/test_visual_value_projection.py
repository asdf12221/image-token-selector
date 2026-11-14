import types
import unittest
import torch
from evaluation.visual_value_projection import VisualValueProjection


class ProjectionTests(unittest.TestCase):
    def make_attention(self):
        from transformers import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
        config=Qwen3_5TextConfig(hidden_size=32,num_attention_heads=2,num_key_value_heads=1,head_dim=16)
        config._attn_implementation='eager'
        torch.manual_seed(42)
        attn=Qwen3_5Attention(config,0).eval()
        layer=types.SimpleNamespace(block_type='full_attention',self_attn=attn)
        model=types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[layer])))
        return model,attn

    def test_real_attention_identity_and_first_answer_effect(self):
        model,attn=self.make_attention()
        hidden=torch.randn(1,6,32)
        embeddings=(torch.ones(1,6,16),torch.zeros(1,6,16))
        with torch.no_grad():
            before=attn(hidden,embeddings,None)[0]
            with VisualValueProjection(model,[1,3],6,1) as identity:
                same=attn(hidden,embeddings,None)[0]
            self.assertTrue(torch.equal(before,same))
            keys=[]
            h=attn.k_proj.register_forward_hook(lambda m,a,out:keys.append(out.clone()))
            attn(hidden,embeddings,None)
            with VisualValueProjection(model,[1,3],6,2) as boost:
                changed=attn(hidden,embeddings,None)[0]
                decode=attn(torch.randn(1,1,32),(torch.ones(1,1,16),torch.zeros(1,1,16)),None)
            h.remove()
            for factor in (3,4,8):
                with VisualValueProjection(model,[1,3],6,factor):
                    stronger=attn(hidden,embeddings,None)[0]
                torch.testing.assert_close(stronger-before,(factor-1)*(changed-before),rtol=1e-4,atol=1e-6)
        self.assertTrue(torch.equal(keys[0],keys[1]))
        self.assertFalse(torch.equal(before[:,-1],changed[:,-1]))
        self.assertTrue(boost.audit[0]['selected_values_exact'])
        self.assertEqual(boost.decode_calls,{0:1})
        self.assertEqual(len(attn.v_proj._forward_hooks),0)

    def test_failure_restores_hooks(self):
        model,attn=self.make_attention()
        with self.assertRaises(RuntimeError):
            with VisualValueProjection(model,[0],4,2):
                raise RuntimeError('generation failed')
        self.assertEqual(len(attn.v_proj._forward_hooks),0)


if __name__=='__main__':unittest.main()
