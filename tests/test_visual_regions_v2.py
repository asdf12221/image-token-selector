import json
from pathlib import Path
import tempfile
import unittest

from evaluation.visual_regions_v2 import (TechnicalFailure, grounded_objects,
    normalize_boxes, object_name, parse_response)


class Adapter:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.specs = []
        self.budgets = []

    def generate(self, spec, budget):
        self.specs.append(spec)
        self.budgets.append(budget)
        response = next(self.responses)
        if isinstance(response, tuple):
            value, exhausted = response
        else:
            value, exhausted = response, False
        return (value if isinstance(value,str) else json.dumps(value)), dict(
            generated_tokens=12,budget_exhausted=exhausted)


def boxes(box=None):
    return dict(objects=[dict(name='car',box=box or [100,100,800,800])],
                missing=[],no_relevant_objects=False)


ACCEPT = dict(accepted=True,reason='Visible main car and complete extent confirmed')


class ProtocolTests(unittest.TestCase):
    def run_case(self, responses, images=1, reviews=3):
        from PIL import Image
        temporary = tempfile.TemporaryDirectory(prefix='codex-icml2027-region-v2-test-',dir='/tmp')
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        paths = []
        for i in range(images):
            path = root/f'image{i}.png'
            Image.new('RGB',(200,100),'white').save(path)
            paths.append(str(path))
        public = dict(row_index=138,question='One of these vehicles is different. Which?',images=paths)
        adapter = Adapter([dict(objects=['car'])]+responses)
        result = grounded_objects(adapter,public,root/'output',max_reviews=reviews)
        return result, adapter, root/'output'

    def test_outer_json_never_becomes_inner_object(self):
        value, repairs = parse_response('```json\n{"objects":[{"name":"car","box":[0,0,100,100]},]}\n```')
        self.assertEqual(len(value['objects']),1)
        self.assertIn('removed_trailing_comma',repairs)
        with self.assertRaises(TechnicalFailure):
            parse_response('{"objects":[{"name":"car","box":[0,0,100,100]},BROKEN]}')
        with self.assertRaises(TechnicalFailure):
            parse_response('{"objects":[]} {"objects":[]}')
        text='{"objects":[],"reason":"literal comma,] must stay"}'
        self.assertEqual(parse_response(text)[0]['reason'],'literal comma,] must stay')

    def test_singleton_box_is_unwrapped_but_coordinates_are_not_invented(self):
        result, repairs = normalize_boxes(boxes([[100,100,800,800]]),(200,100))
        self.assertEqual(result[0]['box_xyxy'],[20,10,160,80])
        self.assertIn('unwrapped_singleton_box',repairs)
        for bad in ([100,100], [800,100,100,800], [0,0,1001,1000], [False,0,100,100]):
            with self.assertRaises(TechnicalFailure):
                normalize_boxes(boxes(bad),(200,100))

    def test_viewer_and_candidate_labels_are_not_objects(self):
        for name in ('viewer','vehicle A','View B','person in image C'):
            with self.assertRaises(TechnicalFailure):object_name(name)
        self.assertEqual(object_name('mustard_bottle'),'mustard bottle')

    def test_queries_are_local_to_each_candidate_image(self):
        result, adapter, _ = self.run_case([boxes(),ACCEPT,boxes(),ACCEPT],images=2)
        self.assertEqual(result['status'],'confirmed')
        self.assertEqual(len(result['images']),2)
        text=adapter.specs[1]['content'][-1]['text']
        self.assertIn('image 1 of 2',text)
        self.assertIn('image 2 of 2',adapter.specs[3]['content'][-1]['text'])
        self.assertFalse(result['label_access'])

    def test_real_absence_requires_second_image_check_and_uses_full_fallback(self):
        missing=dict(objects=[],missing=['car'],no_relevant_objects=True,reason='Fully occluded')
        result, adapter, _ = self.run_case([missing,dict(missing_confirmed=True,reason='No visible car in original')])
        self.assertEqual(result['status'],'not_visible')
        self.assertIn('full-image',result['fallback'])
        self.assertEqual(len(adapter.specs),3)

    def test_disproved_absence_relocalizes_instead_of_skipping(self):
        missing=dict(objects=[],missing=['car'],no_relevant_objects=True)
        result, _, _ = self.run_case([missing,dict(missing_confirmed=False,reason='Car is visible'),boxes(),ACCEPT])
        self.assertEqual(result['status'],'confirmed')

    def test_malformed_response_retries_and_is_not_absence(self):
        result, adapter, output = self.run_case(['broken JSON',boxes([[100,100,800,800]]),ACCEPT])
        self.assertEqual(result['status'],'confirmed')
        trace=json.loads((output/'trace.json').read_text())
        self.assertFalse(trace[1]['validated'])
        self.assertEqual(trace[2]['attempt'],1)
        self.assertIn('unwrapped_singleton_box',trace[2]['repairs'])
        self.assertEqual(adapter.budgets[1:3],[768,1536])

    def test_retry_exhaustion_is_separate_technical_failure(self):
        result, adapter, _ = self.run_case(['invalid']*3)
        self.assertEqual(result['status'],'technical_failure')
        self.assertNotIn('absence_evidence',result)
        self.assertEqual(len(adapter.specs),4)

    def test_truncation_retries_with_larger_budget(self):
        result, adapter, _ = self.run_case([(boxes(),True),boxes(),ACCEPT])
        self.assertEqual(result['status'],'confirmed')
        self.assertEqual(adapter.budgets[1:3],[768,1536])

    def test_corrected_boxes_must_be_recropped_and_reviewed(self):
        correction=dict(accepted=False,reason='Include bumper',objects=[dict(name='car',box=[100,100,900,800])])
        result, _, output = self.run_case([boxes(),correction,ACCEPT])
        self.assertEqual(result['status'],'confirmed')
        self.assertEqual(result['images'][0]['reviews'],2)
        self.assertEqual(len(list((output/'image_00').glob('*.png'))),2)
        result, _, _ = self.run_case([boxes(),correction],reviews=1)
        self.assertEqual(result['status'],'technical_failure')


if __name__ == '__main__':
    unittest.main()
