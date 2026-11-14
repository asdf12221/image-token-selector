import math
import unittest
from evaluation.ig_answer_confidence import wrong_answer,confidence

class AnswerConfidenceTests(unittest.TestCase):
    def test_strongest_wrong_is_fixed_excluding_gold_and_stable_ties(self):
        self.assertEqual(wrong_answer(['A','B','C'],[9,7,7],'A'),'B')
        self.assertEqual(wrong_answer(['A','B','C'],[9,7,7],'C'),'A')
        self.assertEqual(wrong_answer(['A','B'],[3,2],'A'),'B')
    def test_conditioned_and_full_vocab_confidence_are_distinct(self):
        r=confidence(['A','B'],[math.log(2),0],'A','B',math.log(10))
        self.assertAlmostEqual(r['gold_probability'],2/3)
        self.assertAlmostEqual(r['gold_full_vocabulary_probability'],.2)
        self.assertAlmostEqual(r['candidate_probability_mass'],.3)
        self.assertTrue(r['candidate_correct'])
    def test_correct_probability_can_drop_under_wrong_target_intervention(self):
        full=confidence(['A','B'],[3,2],'A','B',5)
        changed=confidence(['A','B'],[1,4],'A','B',6)
        self.assertLess(changed['gold_probability'],full['gold_probability'])
        self.assertFalse(changed['candidate_correct'])
        self.assertLess(changed['gold_minus_fixed_wrong_logit'],0)
    def test_uniform_logit_shift_preserves_confidences(self):
        a=confidence(['A','B','C'],[3,1,2],'A','C',5)
        b=confidence(['A','B','C'],[13,11,12],'A','C',15)
        self.assertEqual(a['option_probabilities'],b['option_probabilities'])
        self.assertAlmostEqual(a['gold_full_vocabulary_probability'],b['gold_full_vocabulary_probability'])
    def test_invalid_targets_rejected(self):
        with self.assertRaises(ValueError):confidence(['A','B'],[1,0],'A','A',3)
        with self.assertRaises(ValueError):wrong_answer(['A','A'],[1,2],'A')
        with self.assertRaises(ValueError):wrong_answer(['A','B'],[float('nan'),2],'A')

if __name__=='__main__':unittest.main()
