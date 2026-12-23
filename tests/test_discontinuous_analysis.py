"""Independent checks of projectivity subsets and full-denominator scoring."""
from types import SimpleNamespace
import unittest
from pipeline.dependency import Sentence, Token
from pipeline.discontinuous.analysis import (gold_groups, attachment_counts,
    read_projection, audit_projection, summarize_workload)


def sentence(heads, labels=None):
    labels = labels or ['root' if h == 0 else 'dep' for h in heads]
    return Sentence(tuple(Token(i, chr(96+i), h, label)
                          for i, (h, label) in enumerate(zip(heads, labels), 1)))


class AnalysisTests(unittest.TestCase):
    def test_projective_partition(self):
        groups = gold_groups(sentence([2, 0, 2]))
        self.assertEqual(groups['projective_sentence'], frozenset((1, 2, 3)))
        self.assertFalse(groups['nonprojective_sentence'])
        self.assertFalse(groups['nonprojective_arc'])

    def test_root_crossing_without_crossing_word_arcs(self):
        # Word arcs share a vertex, but word 2 intervenes in 1->3 and
        # is not dominated by 1. Ignoring the root edge would miss this.
        groups = gold_groups(sentence([2, 0, 1]))
        self.assertEqual(groups['nonprojective_arc'], frozenset((3,)))
        self.assertEqual(groups['nonprojective_sentence'], groups['all'])
        self.assertFalse(groups['projective_sentence'])

    def test_crossing_is_not_the_arc_subset_definition(self):
        groups = gold_groups(sentence([3, 4, 0, 3]))
        # Root-headed 3->1 dominates its intervening word, while 4->2
        # does not dominate position 3. Both arcs cross in a drawing.
        self.assertEqual(groups['nonprojective_arc'], frozenset((2,)))

    def test_failed_sentence_stays_in_every_relevant_denominator(self):
        s = sentence([2, 0, 1])
        failed = dict(valid=False, heads=None, deprels=None)
        for name, mask in gold_groups(s).items():
            c = attachment_counts(s, failed, mask)
            self.assertEqual(c['tokens'], len(mask), name)
            self.assertEqual(c['correct_heads'], 0)
            self.assertEqual(c['correct_labeled_arcs'], 0)

    def test_subtype_normalization_and_gold_subset(self):
        s = sentence([2, 0, 1], ['nmod:poss', 'root', 'dep'])
        p = dict(valid=True, heads=[2, 0, 2], deprels=['nmod:other', 'root', 'dep'])
        full = attachment_counts(s, p, gold_groups(s)['all'])
        restricted = attachment_counts(s, p, gold_groups(s)['nonprojective_arc'])
        self.assertEqual(full['correct_heads'], 2)
        self.assertEqual(full['correct_labeled_arcs'], 2)
        self.assertEqual(restricted['tokens'], 1)
        self.assertEqual(restricted['correct_heads'], 0)

    def test_prediction_validation(self):
        with self.assertRaises(ValueError):
            attachment_counts(sentence([2, 0, 2]),
                dict(valid=True, heads=[0, 0, 2], deprels=['root', 'root', 'dep']), {1, 2, 3})

    def test_independent_projection_inverse(self):
        s = sentence([2, 0, 2])
        text = '(ROOT (D_root (D_dep (NN 0=a)) (VB 1=b) (D_dep (NN 2=c))))'
        p = dict(valid=True, heads=[2, 0, 2], deprels=['dep', 'root', 'dep'])
        self.assertEqual(audit_projection(text, s, ['NN', 'VB', 'NN'], p), ('valid_completed', None))

    def test_independent_audit_does_not_repair_child_order(self):
        text = '(ROOT (D_root (VB 1=b) (D_dep (NN 0=a)) (D_dep (NN 2=c))))'
        with self.assertRaisesRegex(ValueError, 'canonical'):
            read_projection(text)

    def test_invalid_completed_is_distinct_from_incomplete(self):
        s = sentence([2, 0, 2])
        failed = dict(valid=False, heads=None, deprels=None)
        invalid = '(ROOT (D_root (NN 0=a) (VB 1=b) (D_dep (NN 2=c))))'
        self.assertEqual(audit_projection(invalid, s, ['NN', 'VB', 'NN'], failed)[0], 'invalid_completed')
        self.assertEqual(audit_projection('# FAILED', s, ['NN', 'VB', 'NN'], failed)[0], 'incomplete')

    def test_false_validity_record_is_rejected(self):
        s = sentence([2, 0, 2])
        p = dict(valid=True, heads=[2, 0, 2], deprels=['dep', 'root', 'dep'])
        changed_pos = '(ROOT (D_root (D_dep (JJ 0=a)) (VB 1=b) (D_dep (NN 2=c))))'
        with self.assertRaisesRegex(ValueError, 'independent inversion'):
            audit_projection(changed_pos, s, ['NN', 'VB', 'NN'], p)

    def test_lexical_returns_are_not_compound_action_counts(self):
        s = sentence([0, 1, 1])
        def actions(kinds):
            return [SimpleNamespace(kind=k, count=n) for k, n in kinds]
        common = [('SHIFT', 1)]*5 + [('BINARY-L', 1)]*2 + [('UNARY', 1)]*3 + [('FINISH', 1)]
        single = summarize_workload('swap', s, actions(common+[('SWAP', 1)]*2))
        compound = summarize_workload('compound-swap', s, actions(common+[('COMPOUNDSWAP', 2)]))
        self.assertEqual(single['returns'], 2)
        self.assertEqual(compound['returns'], 2)
        self.assertEqual(compound['return_actions'], 1)
        self.assertEqual(single['actions']-compound['actions'], 1)
        with self.assertRaisesRegex(ValueError, 'action identity'):
            summarize_workload('swap', s, actions(common))


if __name__ == '__main__':
    unittest.main()
