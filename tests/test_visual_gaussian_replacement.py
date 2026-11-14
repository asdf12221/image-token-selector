import unittest

from evaluation.visual_gaussian_replacement import retain_with_gaussian_mean


class GaussianTests(unittest.TestCase):
    def test_zero_noise_recovers_original_mean_and_kept_vectors(self):
        import torch
        x=torch.arange(36*16,dtype=torch.float32).reshape(36,16).bfloat16()
        for percent in (10,25,50,75,90):
            (y,), (check,) = retain_with_gaussian_mean((x,),(torch.arange(36),),percent,42,noise_scale=0)
            kept=check['kept_indices'];others=sorted(set(range(36))-set(kept))
            self.assertTrue(torch.equal(y[kept],x[kept]))
            self.assertTrue(torch.equal(y[others],x.float().mean(0).bfloat16().expand(len(others),-1)))

    def test_position_independence_reproducibility_and_shared_draws(self):
        import torch
        x=torch.arange(36*32,dtype=torch.float32).reshape(36,32)
        score=torch.arange(36,dtype=torch.float32)
        a,ca=retain_with_gaussian_mean((x,),(score,),10,42)
        b,cb=retain_with_gaussian_mean((x,),(score,),75,42)
        again,_=retain_with_gaussian_mean((x,),(score,),10,42)
        common=sorted(set(range(36))-set(cb[0]['kept_indices']))
        self.assertTrue(torch.equal(a[0],again[0]))
        self.assertTrue(torch.equal(a[0][common],b[0][common]))
        self.assertFalse(torch.equal(a[0][0],a[0][1]))
        self.assertEqual(ca[0]['gaussian_samples_sha256'],cb[0]['gaussian_samples_sha256'])

    def test_noise_has_chosen_scale_per_original_channel_and_constant_channels_stay_fixed(self):
        import torch
        generator=torch.Generator().manual_seed(123)
        x=torch.randn((1024,64),generator=generator)*torch.arange(1,65)
        x[:,0]=17
        (y,),_=retain_with_gaussian_mean((x,),(torch.zeros(1024),),0,42)
        self.assertTrue(torch.equal(y[:,0],x[:,0]))
        z=(y[:,1:]-x.mean(0)[1:])/(0.1*x.std(0,unbiased=False)[1:])
        self.assertLess(abs(float(z.mean())),0.02)
        self.assertLess(abs(float(z.std(unbiased=False))-1),0.02)

    def test_images_do_not_share_means_scales_or_rng(self):
        import torch
        x=torch.arange(36*8,dtype=torch.float32).reshape(36,8)
        y=10000+2*x
        outputs,checks=retain_with_gaussian_mean((x,y),(torch.zeros(36),torch.zeros(36)),25,42)
        self.assertNotEqual(checks[0]['rng_seed'],checks[1]['rng_seed'])
        self.assertLess(float(outputs[0].max()),1000)
        self.assertGreater(float(outputs[1].min()),9000)


if __name__=='__main__':
    unittest.main()
