import unittest
import torch

from evaluation.visual_hotspot_mean import replace_selected_with_mean


class HotspotMeanTests(unittest.TestCase):
    def test_deletes_selected_only_and_uses_each_original_image_mean(self):
        a=torch.tensor([[0.,2.],[2.,4.],[7.,9.]])
        b=torch.tensor([[100.,200.],[300.,400.]])
        originals=(a.clone(),b.clone())
        (za,zb),checks=replace_selected_with_mean((a,b),[[1],[0]])
        self.assertTrue(torch.equal(za,torch.tensor([[0.,2.],[3.,5.],[7.,9.]])))
        self.assertTrue(torch.equal(zb,torch.tensor([[200.,300.],[300.,400.]])))
        self.assertTrue(torch.equal(a,originals[0]) and torch.equal(b,originals[1]))
        self.assertTrue(all(c['unselected_unchanged'] and c['selected_equal_original_mean'] for c in checks))

    def test_empty_mask_is_identity_and_bfloat16_output_is_preserved(self):
        x=torch.tensor([[1.,4.],[3.,8.]],dtype=torch.bfloat16)
        (empty,),audit=replace_selected_with_mean((x,),[[]])
        self.assertTrue(torch.equal(empty,x))
        self.assertEqual(audit[0]['actually_changed_tokens'],0)
        (full,),audit=replace_selected_with_mean((x,),[[0,1]])
        self.assertEqual(full.dtype,x.dtype)
        self.assertTrue(torch.equal(full,torch.tensor([[2.,6.],[2.,6.]],dtype=torch.bfloat16)))


if __name__=='__main__':
    unittest.main()
