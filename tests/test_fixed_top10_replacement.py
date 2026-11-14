"""Fixed top-10% donor pool while varying only the original-token retention."""
import unittest
from evaluation.visual_token_replacement import top10_donor_plan,retain_with_random_top10


class FixedTop10Tests(unittest.TestCase):
    def test_donor_pool_is_fixed_across_all_five_retention_ratios(self):
        for n in [14,21,36,96,300]:
            scores=[float((i*17)%11) for i in range(n)]
            ranked=sorted(range(n),key=lambda i:(-scores[i],i))
            plans=[top10_donor_plan(scores,p,900,0,20261102) for p in [10,25,50,75,90]]
            for p,plan in zip([10,25,50,75,90],plans):
                self.assertEqual(plan['kept_indices'],ranked[:n*p//100])
                self.assertEqual(plan['donor_pool_indices'],ranked[:n*10//100])
                kept=set(plan['kept_indices'])
                for i,source in enumerate(plan['source_indices']):
                    self.assertEqual(source,i) if i in kept else self.assertIn(source,ranked[:n*10//100])
                self.assertEqual(plan,top10_donor_plan(scores,p,900,0,20261102))
            for small,large in zip(plans,plans[1:]):
                self.assertTrue(set(small['kept_indices'])<=set(large['kept_indices']))
                for i in set(range(n))-set(large['kept_indices']):
                    self.assertEqual(small['source_indices'][i],large['source_indices'][i])

    def test_vectors_are_copied_from_original_same_image_and_never_averaged(self):
        import torch
        # Two images have deliberately disjoint value ranges.
        images=(torch.arange(36*8,dtype=torch.float32).reshape(36,8).bfloat16(),
                (1000+torch.arange(21*8,dtype=torch.float32)).reshape(21,8).bfloat16())
        scores=tuple(torch.arange(len(x),dtype=torch.float32) for x in images)
        for p in [10,25,50,75,90]:
            outputs,checks=retain_with_random_top10(images,scores,p,900,20261102)
            for original,changed,check in zip(images,outputs,checks):
                self.assertEqual(changed.shape,original.shape)
                for i,source in enumerate(check['source_indices']):
                    self.assertTrue(torch.equal(changed[i],original[source]))
                self.assertEqual(check['donor_percent'],10)
                self.assertEqual(check['retained'],len(original)*p//100)


if __name__=='__main__':
    unittest.main()
