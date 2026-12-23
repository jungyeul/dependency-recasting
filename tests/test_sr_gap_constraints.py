"""Headed SR-GAP constraints, exhaustive small states and decoder integration."""
import importlib.util
import itertools
import os
from pathlib import Path
import random
import unittest

from pipeline.discontinuous.constraints import AnchorPolicy, SR_ROOT, validate_inventory
from pipeline.discontinuous.data import DirectHeadRules, project, recover
from pipeline.discontinuous.example import derivation, sentence as example_sentence, HEADS, RELATIONS
from pipeline.discontinuous.prepare import backend
from pipeline.discontinuous.records import Row
from pipeline.dependency import Sentence, Token, TreeValidationError, validate_dependency_tree

BACKEND = os.environ.get('DISCONTINUOUS_REPO')


@unittest.skipUnless(BACKEND, 'Set DISCONTINUOUS_REPO to the pinned backend')
class SRGapConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = backend(Path(BACKEND))
        cls.core = cls.backend.core_for('sr-gap')

    def actions(self):
        core = self.core
        return [core.SHIFT, core.GAP, core.Action('UNARY', 'D_dep'), core.Action('UNARY', SR_ROOT)] + [
            core.Action(kind, label) for kind in ('LEFT', 'RIGHT')
            for label in ('D_dep', 'D_dep:', 'D_root:', SR_ROOT)]

    def initial(self, n):
        words = tuple(self.core.Node('NN', index=i, word='w' + str(i + 1), head=i) for i in range(n))
        return self.core.State(words, frozenset((SR_ROOT,)))

    def reference(self, n):
        return Sentence(tuple(Token(i, 'w' + str(i), 0 if i == 1 else 1,
                                    'root' if i == 1 else 'dep') for i in range(1, n + 1)))

    def options(self, state, transitions=None):
        transitions = self.actions() if transitions is None else transitions
        policy = AnchorPolicy('sr-gap', state, transitions)
        return [a for a in transitions if policy.reason(a) is None]

    def test_all_small_gold_derivations_and_debinarization(self):
        checked = 0
        core = self.core
        for n in range(1, 5):
            for heads in itertools.product(range(n + 1), repeat=n):
                sentence = Sentence(tuple(Token(i, 'w' + str(i), h, 'root' if h == 0 else 'dep')
                                          for i, h in enumerate(heads, 1)))
                try:
                    validate_dependency_tree(sentence, require_single_root=True)
                except TreeValidationError:
                    continue
                gold = project(sentence, ['NN'] * n, core.Node)
                transformed = core.transform(gold, DirectHeadRules())
                state = self.initial(n)
                for action in core.oracle(transformed):
                    self.assertIsNone(AnchorPolicy('sr-gap', state, self.actions()).reason(action),
                                      (heads, action, state))
                    state = state.apply(action)
                self.assertTrue(state.finished())
                tree = core.restore(state.d[0])
                self.assertEqual(tree.bracket(), gold.bracket())
                actual = recover(tree, sentence, ['NN'] * n)
                self.assertEqual([(t.head, t.deprel) for t in actual.tokens],
                                 [(t.head, t.deprel) for t in sentence.tokens])
                checked += 1
        self.assertEqual(checked, 76)

    def test_every_small_admitted_prefix_can_complete(self):
        def node_key(node):
            return node.label, node.index, node.head, tuple(node_key(c) for c in node.children)
        completed = 0
        for n in range(1, 5):
            seen, recovered = set(), set()
            pending = [(self.initial(n), ())]
            while pending:
                state, path = pending.pop()
                key = (state.position, state.last, tuple(node_key(x) for x in state.s),
                       tuple(node_key(x) for x in state.d))
                if key in seen:
                    continue
                seen.add(key)
                self.assertLess(state.steps, 2 * n * n + 6 * n)
                if state.finished():
                    tree = self.core.restore(state.d[0])
                    actual = recover(tree, self.reference(n), ['NN'] * n)
                    self.assertEqual(sum(not x.preterminal for x in tree.nodes()), n + 1)
                    recovered.add(tuple(t.head for t in actual.tokens))
                    completed += 1
                    continue
                options = self.options(state)
                self.assertTrue(options, (n, path, state))
                pending.extend((state.apply(a), path + (a,)) for a in options)
            self.assertEqual(len(recovered), n ** (n - 1))
        self.assertGreaterEqual(completed, 76)

    def test_random_longer_paths(self):
        rng = random.Random(1111)
        for n in (5, 10, 30, 60):
            for _ in range(15):
                state = self.initial(n)
                while not state.finished():
                    options = self.options(state)
                    self.assertTrue(options, state)
                    state = state.apply(rng.choice(options))
                    self.assertLess(state.steps, 2 * n * n + 6 * n)
                recover(self.core.restore(state.d[0]), self.reference(n), ['NN'] * n)

    def test_longer_gold_trees_with_escaped_relation_labels(self):
        rng = random.Random(1111)
        core = self.core
        for n in (5, 15, 40):
            for _ in range(10):
                order = list(range(1, n + 1))
                rng.shuffle(order)
                heads = {order[0]: 0}
                heads.update((word, rng.choice(order[:i])) for i, word in enumerate(order[1:], 1))
                reference = Sentence(tuple(Token(i, 'w' + str(i), heads[i], 'root' if heads[i] == 0 else
                                                 rng.choice(('dep', 'nmod:poss', 'x@y')))
                                           for i in range(1, n + 1)))
                gold = project(reference, ['NN'] * n, core.Node)
                transformed = core.transform(gold, DirectHeadRules())
                actions = core.oracle(transformed)
                state = self.initial(n)
                for action in actions:
                    self.assertIsNone(AnchorPolicy('sr-gap', state, actions).reason(action))
                    state = state.apply(action)
                self.assertEqual(core.restore(state.d[0]).bracket(), gold.bracket())

    def test_head_direction_temporary_category_and_unary(self):
        core = self.core
        state = self.initial(4).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep')).apply(core.SHIFT)
        policy = AnchorPolicy('sr-gap', state, self.actions())
        self.assertIsNone(policy.reason(core.Action('RIGHT', 'D_dep:')))
        self.assertIn('Head direction', policy.reason(core.Action('LEFT', 'D_dep:')))
        self.assertIsNotNone(policy.reason(core.Action('UNARY', 'D_dep:')))
        state = state.apply(core.Action('RIGHT', 'D_dep:')).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        self.assertIn('parent relation', AnchorPolicy('sr-gap', state).reason(core.Action('LEFT', 'D_other')))
        self.assertIsNone(AnchorPolicy('sr-gap', state).reason(core.Action('LEFT', 'D_dep')))

    def test_last_anchor_and_unfinishable_temporary(self):
        core = self.core
        state = self.initial(2).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep')).apply(core.SHIFT)
        self.assertIn('last available anchor', AnchorPolicy('sr-gap', state).reason(core.Action('UNARY', 'D_dep')))
        # Native SR-GAP permits a temporary group although the only remaining
        # partner is another raw anchor. No later action could close that group.
        state = self.initial(3).apply(core.SHIFT).apply(core.SHIFT).apply(core.SHIFT)
        state = state.apply(core.Action('UNARY', 'D_dep'))
        action = core.Action('LEFT', 'D_dep:')
        self.assertTrue(state.legal(action))
        self.assertIn('another completed dependent', AnchorPolicy('sr-gap', state).reason(action))
        # A native final ROOT unary over a completed projection lacks a direct
        # root anchor and must not be used as a repair.
        unsafe = self.initial(1).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        self.assertTrue(unsafe.legal(core.Action('UNARY', SR_ROOT)))
        self.assertIsNotNone(AnchorPolicy('sr-gap', unsafe).reason(core.Action('UNARY', SR_ROOT)))

    def test_gap_checks_actual_reduction_inventory(self):
        core = self.core
        state = self.initial(4).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.SHIFT)
        self.assertTrue(state.legal(core.GAP))
        self.assertIsNone(AnchorPolicy('sr-gap', state, self.actions()).reason(core.GAP))
        missing = [a for a in self.actions() if a.kind != 'RIGHT']
        self.assertIsNotNone(AnchorPolicy('sr-gap', state, missing).reason(core.GAP))

    def test_pending_temporary_nodes_keep_a_usable_root(self):
        core = self.core
        state = self.initial(4).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.Action('RIGHT', 'D_dep:'))
        state = state.apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        self.assertTrue(state.legal(core.SHIFT))
        self.assertIn('before shifting', AnchorPolicy('sr-gap', state).reason(core.SHIFT))
        self.assertIsNone(AnchorPolicy('sr-gap', state).reason(core.Action('LEFT', 'D_dep')))
        state = state.apply(core.SHIFT)  # unsafe native path for root-reservation diagnostic
        self.assertIn('last available anchor', AnchorPolicy('sr-gap', state).reason(core.Action('UNARY', 'D_dep')))

        state = self.initial(4).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.SHIFT).apply(core.GAP)
        self.assertTrue(state.legal(core.Action('RIGHT', 'D_root:')))
        self.assertIn('all other exposed anchors', AnchorPolicy('sr-gap', state).reason(core.Action('RIGHT', 'D_root:')))

        state = self.initial(6).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.Action('RIGHT', 'D_root:'))
        state = state.apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep')).apply(core.SHIFT)
        self.assertIn('Only one temporary root', AnchorPolicy('sr-gap', state).reason(core.Action('RIGHT', 'D_root:')))

    def test_inventory_and_shared_example(self):
        validate_inventory('sr-gap', self.actions(), [SR_ROOT])
        with self.assertRaises(ValueError):
            validate_inventory('sr-gap', [a for a in self.actions() if a.label != SR_ROOT], [SR_ROOT])
        trace, tree = derivation('sr-gap', self.backend)
        self.assertTrue(any(r['action'] == 'GAP' for r in trace))
        actual = recover(tree, example_sentence())
        self.assertEqual(tuple(t.head for t in actual.tokens), HEADS)
        self.assertEqual(tuple(t.deprel for t in actual.tokens), RELATIONS)

    def test_sparse_inventory_does_not_reserve_an_unfinishable_last_word(self):
        core = self.core
        transitions = [a for a in self.actions()
                       if not (a.kind == 'RIGHT' and a.label == SR_ROOT)]
        state = self.initial(3).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT)
        # The only unread word cannot be the root with this learned inventory.
        policy = AnchorPolicy('sr-gap', state, transitions)
        self.assertEqual(policy.remaining_root_anchors, 1)
        self.assertIsNotNone(policy.reason(core.Action('UNARY', 'D_dep')))
        self.assertIsNone(policy.reason(core.Action('RIGHT', 'D_root:')))
        state = state.apply(core.Action('RIGHT', 'D_root:')).apply(core.SHIFT)
        self.assertFalse(AnchorPolicy('sr-gap', state, transitions).root_anchor_supported(2))
        state = state.apply(core.Action('UNARY', 'D_dep'))
        final = core.Action('LEFT', SR_ROOT)
        self.assertIsNone(AnchorPolicy('sr-gap', state, transitions).reason(final))
        self.assertTrue(state.apply(final).finished())

    def test_unread_non_root_word_can_close_pending_temporary_groups(self):
        core = self.core
        transitions = [a for a in self.actions()
                       if not (a.kind == 'RIGHT' and a.label == SR_ROOT)]
        state = self.initial(5).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.Action('RIGHT', 'D_dep:'))
        state = state.apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT)
        # Word 4 is already available as root; shifting word 5 supplies a
        # dependent for the pending temporary rather than stealing the root.
        policy = AnchorPolicy('sr-gap', state, transitions)
        self.assertEqual(policy.remaining_root_anchors, 1)
        self.assertIsNone(policy.reason(core.SHIFT))
        state = state.apply(core.SHIFT)
        while not state.finished():
            options = self.options(state, transitions)
            self.assertTrue(options, state)
            state = state.apply(options[0])

    def test_sparse_root_inventory_small_prefixes_and_longer_paths(self):
        transitions = [a for a in self.actions()
                       if not (a.kind == 'RIGHT' and a.label == SR_ROOT)]

        def key(node):
            return node.label, node.index, node.head, tuple(key(c) for c in node.children)

        for n in range(1, 5):
            pending, seen, recovered = [self.initial(n)], set(), set()
            while pending:
                state = pending.pop()
                identity = (state.position, state.last, tuple(key(x) for x in state.s),
                            tuple(key(x) for x in state.d))
                if identity in seen:
                    continue
                seen.add(identity)
                if state.finished():
                    actual = recover(self.core.restore(state.d[0]), self.reference(n), ['NN'] * n)
                    recovered.add(tuple(t.head for t in actual.tokens))
                    continue
                options = self.options(state, transitions)
                self.assertTrue(options, (n, state))
                pending.extend(state.apply(a) for a in options)
            self.assertEqual(len(recovered), 1 if n == 1 else (n - 1) * n ** (n - 2))
        rng = random.Random(1111)
        for n in (5, 10, 30, 60):
            for _ in range(15):
                state = self.initial(n)
                while not state.finished():
                    options = self.options(state, transitions)
                    self.assertTrue(options, (n, state))
                    state = state.apply(rng.choice(options))
                    self.assertLess(state.steps, 2 * n * n + 6 * n)
                recover(self.core.restore(state.d[0]), self.reference(n), ['NN'] * n)

    def test_one_sided_temporary_inventory_preserves_a_closing_partner(self):
        core = self.core
        transitions = [a for a in self.actions()
                       if not (a.kind == 'LEFT' and a.label in ('D_dep', 'D_dep:'))]
        state = self.initial(5).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT)
        # An unread token cannot supply a future dependent if shifting would
        # bury this temporary below an unsupported LEFT reduction.
        temporary = core.Action('RIGHT', 'D_dep:')
        self.assertIsNotNone(AnchorPolicy('sr-gap', state, transitions).reason(temporary))
        state = state.apply(core.Action('UNARY', 'D_dep')).apply(core.SHIFT)
        self.assertIsNone(AnchorPolicy('sr-gap', state, transitions).reason(temporary))
        state = state.apply(temporary)
        policy = AnchorPolicy('sr-gap', state, transitions)
        self.assertIsNotNone(policy.reason(core.SHIFT))
        self.assertIsNone(policy.reason(core.Action('RIGHT', 'D_dep')))

    def test_final_suffix_checks_the_actual_directional_inventory(self):
        core = self.core
        transitions = [a for a in self.actions() if a not in (
            core.Action('LEFT', 'D_dep:'), core.Action('RIGHT', SR_ROOT))]
        state = self.initial(5).apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.Action('UNARY', 'D_dep'))
        state = state.apply(core.SHIFT).apply(core.Action('RIGHT', 'D_dep:'))
        state = state.apply(core.SHIFT).apply(core.SHIFT)
        action = core.Action('UNARY', 'D_dep')
        policy = AnchorPolicy('sr-gap', state, transitions)
        self.assertIsNone(policy.local_reason(action))
        self.assertIn('completion', policy.reason(action))
        self.assertTrue(self.options(state, transitions))

    def test_inconclusive_completion_search_does_not_mask_actions(self):
        from unittest.mock import patch
        from pipeline.discontinuous import constraints
        state = self.initial(3).apply(self.core.SHIFT)
        constraints._SR_COMPLETIONS.clear()
        with patch.object(constraints, 'SR_COMPLETION_BUDGET', 0):
            policy = AnchorPolicy('sr-gap', state, self.actions())
            self.assertIsNone(policy.reason(self.core.SHIFT))


@unittest.skipUnless(BACKEND and importlib.util.find_spec('torch'), 'Requires backend and PyTorch')
class SRGapNeuralMaskTests(unittest.TestCase):
    actions = SRGapConstraintTests.actions
    initial = SRGapConstraintTests.initial
    reference = SRGapConstraintTests.reference

    @classmethod
    def setUpClass(cls):
        cls.backend = backend(Path(BACKEND))
        cls.core = cls.backend.core_for('sr-gap')

    def test_production_decoder_with_adverse_binary_scores(self):
        import torch
        from types import SimpleNamespace
        from pipeline.discontinuous.runtime import decode, score
        core, test, transitions = self.core, self, self.actions()
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.transitions = transitions
            def initial(self, trees):
                return [SimpleNamespace(core=test.initial(len(t.leaves))) for t in trees]
            def advance(self, states, actions):
                return [SimpleNamespace(core=s.core.apply(a)) for s, a in zip(states, actions)]
        def fixed(method, model, state):
            return [a if state.legal(a) else None for a in transitions]
        def scored(method, model, states):
            options = [fixed(method, model, s.core) for s in states]
            priority = {'SHIFT': 10., 'GAP': 9., 'LEFT': 8., 'RIGHT': 7., 'UNARY': 2.}
            logits = torch.tensor([[priority[a.kind] if a else float('-inf') for a in row] for row in options])
            return logits, options
        neural = SimpleNamespace(fixed_options=fixed, scored_options=scored,
                                 step_limit=lambda m, model, n: 2*n*n + 6*n,
                                 output_tree=lambda m, model, s: core.restore(s.d[0]))
        references = [self.reference(n) for n in (2, 1, 5, 3)]
        rows = [Row(project(s, ['NN'] * s.n, core.Node), (), str(i)) for i, s in enumerate(references)]
        trees, failures = decode(neural, 'sr-gap', Model(), rows, batch_size=4, constrained=True)
        self.assertEqual(failures, [None] * 4)
        self.assertEqual(score(rows, references, trees, failures)['malformed_sentences'], 0)
        raw, errors = decode(neural, 'sr-gap', Model(), rows, batch_size=4, constrained=False)
        self.assertGreater(score(rows, references, raw, errors)['malformed_sentences'], 0)
