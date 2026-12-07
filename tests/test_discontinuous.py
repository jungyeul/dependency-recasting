"""Direct round trips preserve crossing arcs and every integer-ID token."""
import itertools
import os
from pathlib import Path
import unittest
from pipeline.path import Sentence, Token, TreeValidationError, validate_dependency_tree
from pipeline.discontinuous.data import project, recover, DirectHeadRules, discontinuous
from pipeline.discontinuous.prepare import backend, Row
from pipeline.discontinuous.runtime import score

ROOT = os.environ.get('DISCONTINUOUS_REPO')

@unittest.skipUnless(ROOT, 'Set DISCONTINUOUS_REPO to the pinned parser checkout')
class DirectProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = backend(Path(ROOT))

    def test_all_small_trees_and_oracles(self):
        checked = 0
        for n in range(1, 5):
            for heads in itertools.product(range(n + 1), repeat=n):
                sentence = Sentence(tuple(Token(i, 'w' + str(i), h,
                    'root' if h == 0 else 'nmod:poss@x%') for i, h in enumerate(heads, 1)))
                try:
                    validate_dependency_tree(sentence, require_single_root=True)
                except TreeValidationError:
                    continue
                for method in ('sr-gap', 'ml-gap', 'set-based'):
                    core = self.backend.core_for(method)
                    tree = project(sentence, ['NN'] * n, core.Node)
                    result = (core.round_trip(tree, rules=DirectHeadRules()) if method == 'sr-gap'
                              else core.round_trip(tree))[0]
                    actual = recover(result, sentence, ['NN'] * n)
                    self.assertEqual([(t.head, t.deprel) for t in actual.tokens],
                                     [(t.head, t.deprel) for t in sentence.tokens])
                    checked += 1
        self.assertEqual(checked, 3 * (1 + 2 + 9 + 64))

    def test_crossing_and_invalid_predictions(self):
        sentence = Sentence((Token(1, 'A', 3, 'obj'), Token(2, 'B', 4, 'aux'),
                             Token(3, 'C', 4, 'advcl'), Token(4, 'D', 0, 'root')))
        core = self.backend.core_for('ml-gap')
        tree = project(sentence, ['NOUN', 'AUX', 'VERB', 'VERB'], core.Node)
        self.assertTrue(discontinuous(tree))
        row = Row(tree, (), 'crossing')
        result = score([row, row], [sentence, sentence], [tree, None])
        self.assertEqual(result['tokens'], 8)
        self.assertEqual(result['malformed_sentences'], 1)
        self.assertEqual(result['LAS'], 50.)
        # A constituent with two direct tokens has no unique dependency anchor.
        terminals = tuple(n for n in tree.nodes() if n.preterminal)
        malformed = core.Node('ROOT', (core.Node('D_root', terminals),))
        with self.assertRaisesRegex(ValueError, 'exactly one direct terminal'):
            recover(malformed, sentence)
