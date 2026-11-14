import unittest
from evaluation.visual_hotspot_boost import hotspot_positions


class HotspotPositionTests(unittest.TestCase):
    def test_unequal_images_and_interleaved_text(self):
        images = [dict(tokens=3, masks={'task_freq_050': [2]}),
                  dict(tokens=5, masks={'task_freq_050': [4, 0]})]
        positions, checks = hotspot_positions([5, 6, 7, 21, 22, 23, 24, 25], images, 'task_freq_050')
        self.assertEqual(positions, [7, 25, 21])
        self.assertEqual(checks[1]['selected_indices'], [4, 0])
        self.assertEqual(checks[1]['sequence_positions'], [25, 21])

    def test_unsupported_image_keeps_empty_selection(self):
        images = [dict(tokens=2, masks={'random_010': []}),
                  dict(tokens=3, masks={'random_010': [1]})]
        positions, checks = hotspot_positions([2, 3, 8, 9, 10], images, 'random_010')
        self.assertEqual(positions, [9])
        self.assertEqual(checks[0]['selected'], 0)

    def test_rejects_misaligned_and_duplicate_indices(self):
        with self.assertRaises(ValueError):
            hotspot_positions([1, 2], [dict(tokens=3, masks={'x': []})], 'x')
        with self.assertRaises(ValueError):
            hotspot_positions([1, 2], [dict(tokens=2, masks={'x': [0, 0]})], 'x')


if __name__ == '__main__':
    unittest.main()
