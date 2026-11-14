"""Scientific protocol checks for object-region selection and mean replacement."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from evaluation.visual_regions import (parse_json_object,validate_boxes,region_token_map,
    random_indices,ranked_indices,mean_fill,grounded_objects)


class ProvenanceTests(unittest.TestCase):
    def test_campaign_manifest_never_writes_to_source_files(self):
        import scripts.run_object_region_ablation_v2 as runner
        with tempfile.TemporaryDirectory(prefix='codex-icml2027-region-test-',dir='/tmp') as tmp:
            root=Path(tmp);source=root/'source.py';source.write_text('# immutable original source\n')
            baseline=root/'baseline.jsonl';baseline.write_text('{}\n')
            dataset=root/'datasets/SpinBench/test.jsonl';dataset.parent.mkdir(parents=True);dataset.write_text('{}\n')
            cache=root/'ig'
            for name in ['model','gold']:
                (cache/name).mkdir(parents=True);(cache/name/'config.json').write_text('{}\n')
            row=dict(problem='Find the cup.',images=['image.png'],answer='B',metadata={'secret':'label metadata'})
            with patch.object(runner,'ROOT',root),patch.object(runner,'SOURCE_FILES',[source]),\
                 patch.object(runner,'BASELINE',baseline),patch.object(runner,'IG_CACHE',cache),\
                 patch('evaluation.protocols.load_rows',return_value=[row]):
                output=root/'output'
                public=runner.prepare_campaign(output,[0],3)
                self.assertEqual(source.read_text(),'# immutable original source\n')
                self.assertTrue((output/'manifest.json').is_file())
                self.assertEqual(set(public[0]),{'row_index','question','images'})
                self.assertNotIn('secret',(output/'selection_inputs.jsonl').read_text())
                self.assertEqual(runner.prepare_campaign(output,[0],3),public)


class TensorTests(unittest.TestCase):
    def test_merge_order_matches_installed_transformers_coordinates(self):
        import torch
        from transformers.vision_utils import get_vision_position_ids
        coords=get_vision_position_ids(torch.tensor([[1,4,8]]),2)
        blocks=coords.reshape(8,4,2)
        # Each output merger token combines one contiguous 2x2 input block.
        origins=blocks.min(1).values//2
        self.assertEqual(origins.tolist(),[[0,0],[0,1],[0,2],[0,3],[1,0],[1,1],[1,2],[1,3]])
        for block in blocks:
            self.assertEqual(len(set(map(tuple,block.tolist()))),4)

    def test_mean_fill_is_original_per_image_not_selected_subset(self):
        import torch
        x=torch.tensor([[1,3],[5,7],[9,11]],dtype=torch.bfloat16)
        y,mean,check=mean_fill(x,[0,2])
        self.assertTrue(torch.equal(y[[0,2]],x[[0,2]]))
        self.assertTrue(torch.equal(y[1],torch.tensor([5,7],dtype=x.dtype)))
        self.assertTrue(torch.equal(mean,x.float().mean(0).to(x.dtype)))
        self.assertTrue(check['retained_unchanged'])
        full,_,_=mean_fill(x,[0,1,2]);self.assertTrue(torch.equal(full,x))
        empty,_,_=mean_fill(x,[]);self.assertTrue(torch.equal(empty,mean.expand_as(x)))

    def test_evaluation_conditions_use_real_masks_and_restore_encoder_hook(self):
        import torch
        import scripts.run_object_region_ablation_v2 as runner
        from PIL import Image
        with tempfile.TemporaryDirectory(prefix='codex-icml2027-region-test-',dir='/tmp') as tmp:
            root=Path(tmp);folder=root/'row';folder.mkdir()
            path=root/'original.png';Image.new('RGB',(400,200),'white').save(path)
            original=torch.arange(32,dtype=torch.bfloat16).reshape(8,4)
            grid=torch.tensor([[1,4,8]])
            def encoder(pixel_values,image_grid_thw=None,**kwargs):
                return SimpleNamespace(pooler_output=(original,))
            model=SimpleNamespace(model=SimpleNamespace(get_image_features=encoder),
                config=SimpleNamespace(image_token_id=99,vision_config=SimpleNamespace(spatial_merge_size=2)))
            generated=[]
            def generate(spec,budget):
                values=model.model.get_image_features(None,image_grid_thw=grid).pooler_output[0]
                generated.append(values.clone())
                return ('A' if torch.equal(values,original) else 'B'),dict(generated_tokens=1,budget_exhausted=False)
            adapter=SimpleNamespace(model=model,processor=SimpleNamespace(image_processor=SimpleNamespace(merge_size=2)),generate=generate)
            inputs=SimpleNamespace(input_ids=torch.tensor([[0]+[99]*8+[1]]),pixel_values=None,image_grid_thw=grid)
            public=dict(row_index=0,question='Locate the cup.',images=[str(path)])
            objects=[dict(name='cup',box_xyxy=[0,0,100,100])]
            selection=dict(status='confirmed',images=[dict(sha256=runner.sha256(path),original_size=[400,200],objects=objects)])
            (folder/'selection.json').write_text(json.dumps(selection))
            for target,scores in [('model',list(range(8))),('gold',list(reversed(range(8))))]:
                cache=root/'cache'/target;cache.mkdir(parents=True)
                (cache/'00000.json').write_text(json.dumps(dict(row_index=0,steps=50,target_mode=target,
                    tokens_per_image=[8],scores=[scores])))
            with patch.object(runner,'IG_CACHE',root/'cache'),\
                 patch('scripts.run_visual_ig_ablation.prepare',return_value=inputs),\
                 patch('evaluation.protocols.load_rows',return_value=[{'answer':'A'}]),\
                 patch('evaluation.protocols.sample',return_value={}):
                result=runner.evaluate_row(adapter,public,selection,folder,{0:dict(row_index=0,score={'correct':True})})
                pred={v['condition']:v for v in result['predictions']}
                self.assertEqual(pred['region']['checks'][0]['kept_indices'],[0])
                self.assertEqual(pred['model_ig_matched']['checks'][0]['kept_indices'],[7])
                self.assertEqual(pred['gold_ig_matched']['checks'][0]['kept_indices'],[0])
                self.assertEqual(len(generated),5)
                self.assertIs(model.model.get_image_features,encoder)
                # Original retained cell survives, all seven others are the same mean.
                self.assertTrue(torch.equal(generated[1][0],original[0]))
                self.assertTrue(torch.equal(generated[1][1:],original.float().mean(0).to(original.dtype).expand(7,-1)))
                fallback_folder=root/'fallback';fallback_folder.mkdir()
                failed={'status':'not_visible'};(fallback_folder/'selection.json').write_text(json.dumps(failed))
                before=len(generated)
                result=runner.evaluate_row(adapter,public,failed,fallback_folder,{0:dict(row_index=0,score={'correct':True})})
                self.assertEqual(len(generated)-before,1)
                self.assertTrue(all(v['prediction']=='A' for v in result['predictions']))
                self.assertTrue(all(v['checks'][0]['retained']==8 for v in result['predictions']))


if __name__=='__main__':
    unittest.main()
