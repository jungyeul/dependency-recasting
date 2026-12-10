"""Gold coverage, all small prefixes, and adverse action-score constraints."""
import importlib.util
import itertools
import os
from pathlib import Path
import random
import unittest

from pipeline.discontinuous.constraints import AnchorPolicy, ROOT_CHAIN, validate_inventory
from pipeline.discontinuous.data import project, recover, discontinuous
from pipeline.discontinuous.prepare import backend
from pipeline.discontinuous.records import Row
from pipeline.dependency import Sentence, Token, TreeValidationError, validate_dependency_tree

BACKEND = os.environ.get('DISCONTINUOUS_REPO')


@unittest.skipUnless(BACKEND, 'Set DISCONTINUOUS_REPO to the pinned backend')
class ConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = backend(Path(BACKEND))

    def actions(self, method, core):
        actions = [core.SHIFT, core.NO_LABEL, core.Action('LABEL', ('D_dep',)),
                   core.Action('LABEL', ROOT_CHAIN)]
        actions += ([core.MERGE, core.GAP] if method == 'ml-gap' else [core.Action('COMBINE')])
        return actions

    def options(self, method, core, state, transitions):
        actions = list(transitions)
        if method == 'set-based':
            actions = [a for a in actions if a.kind != 'COMBINE']
            if any(a.kind == 'COMBINE' for a in transitions):
                actions += [core.Action('COMBINE', item=s) for s in sorted(state.memory, key=max)]
        policy = AnchorPolicy(method, state, transitions)
        return [a for a in actions if policy.reason(a) is None]

    def initial(self, core, n):
        words = tuple(core.Node('NN', index=i, word='w' + str(i + 1)) for i in range(n))
        return core.State(words, frozenset((ROOT_CHAIN,)))

    def reference(self, n):
        return Sentence(tuple(Token(i, 'w' + str(i), 0 if i == 1 else 1,
                                    'root' if i == 1 else 'dep') for i in range(1, n + 1)))

    def test_every_small_gold_derivation_is_preserved(self):
        checked = 0
        for n in range(1, 5):
            for heads in itertools.product(range(n + 1), repeat=n):
                sentence = Sentence(tuple(Token(i, 'w' + str(i), h, 'root' if h == 0 else 'dep')
                                          for i, h in enumerate(heads, 1)))
                try:
                    validate_dependency_tree(sentence, require_single_root=True)
                except TreeValidationError:
                    continue
                for method in ('ml-gap', 'set-based'):
                    core = self.backend.core_for(method)
                    tree = project(sentence, ['NN'] * n, core.Node)
                    state = self.initial(core, n)
                    transitions = self.actions(method, core)
                    for action in core.oracle(tree):
                        reason = AnchorPolicy(method, state, transitions).reason(action)
                        self.assertIsNone(reason, (method, heads, action, reason))
                        state = state.apply(action)
                    self.assertTrue(state.finished())
                    actual = recover(state.get_tree(), sentence, ['NN'] * n)
                    self.assertEqual([(t.head, t.deprel) for t in actual.tokens],
                                     [(t.head, t.deprel) for t in sentence.tokens])
                    checked += 1
        self.assertEqual(checked, 152)

    def test_every_small_legal_prefix_completes_to_valid_dependencies(self):
        # Explore every choice, not just oracle or model-preferred choices.
        completed = 0
        for method in ('ml-gap', 'set-based'):
            core = self.backend.core_for(method)
            transitions = self.actions(method, core)
            for n in range(1, 5):
                seen, pending = set(), [self.initial(core, n)]
                recovered = set()
                while pending:
                    state = pending.pop()
                    if state in seen:
                        continue
                    seen.add(state)
                    self.assertLess(state.steps, 2 * n * n + 6 * n)
                    if state.finished():
                        tree = state.get_tree()
                        actual = recover(tree, self.reference(n), ['NN'] * n)
                        self.assertEqual(len(list(x for x in tree.nodes() if not x.preterminal)), n + 1)
                        self.assertEqual(sum(t.head == 0 for t in actual.tokens), 1)
                        recovered.add(tuple(t.head for t in actual.tokens))
                        completed += 1
                        continue
                    options = self.options(method, core, state, transitions)
                    self.assertTrue(options, (method, n, state))
                    pending.extend(state.apply(a) for a in options)
                self.assertEqual(len(recovered), n ** (n - 1))
        self.assertGreater(completed, 150)

    def test_anchor_merge_root_reservation_and_no_label(self):
        for method in ('ml-gap', 'set-based'):
            core = self.backend.core_for(method)
            state = self.initial(core, 2)
            state = state.apply(core.SHIFT).apply(core.NO_LABEL).apply(core.SHIFT)
            self.assertIn('no structural continuation', AnchorPolicy(method, state).reason(core.NO_LABEL))
            # Deliberately follow the unsafe native action to test the merge guard.
            state = state.apply(core.NO_LABEL)
            merge = core.MERGE if method == 'ml-gap' else core.Action('COMBINE', item=next(iter(state.memory)))
            self.assertTrue(state.legal(merge))
            policy = AnchorPolicy(method, state)
            self.assertIn('two direct anchors', policy.reason(merge))
            state = self.initial(core, 2).apply(core.SHIFT).apply(core.Action('LABEL', ('D_dep',))).apply(core.SHIFT)
            self.assertIn('last available anchor', AnchorPolicy(method, state).reason(core.Action('LABEL', ('D_dep',))))

    def test_gap_lookahead_and_missing_gap_inventory(self):
        core = self.backend.core_for('ml-gap')
        state = self.initial(core, 4)
        for label in [False, True, False]:
            state = state.apply(core.SHIFT)
            state = state.apply(core.Action('LABEL', ('D_dep',)) if label else core.NO_LABEL)
        state = state.apply(core.SHIFT)
        transitions = self.actions('ml-gap', core)
        self.assertIsNone(AnchorPolicy('ml-gap', state, transitions).reason(core.NO_LABEL))
        self.assertIsNotNone(AnchorPolicy('ml-gap', state, [a for a in transitions if a.kind != 'GAP']).reason(core.NO_LABEL))
        state = state.apply(core.NO_LABEL)
        self.assertIsNone(AnchorPolicy('ml-gap', state).reason(core.GAP))
        state = state.apply(core.GAP)
        self.assertTrue(state.legal(core.GAP))
        self.assertIsNotNone(AnchorPolicy('ml-gap', state).reason(core.GAP))
        self.assertIsNone(AnchorPolicy('ml-gap', state).reason(core.MERGE))

    def test_random_longer_derivations(self):
        rng = random.Random(1111)
        for method in ('ml-gap', 'set-based'):
            core = self.backend.core_for(method)
            transitions = self.actions(method, core)
            for n in [5, 10, 30, 60]:
                for _ in range(15):
                    state = self.initial(core, n)
                    while not state.finished():
                        options = self.options(method, core, state, transitions)
                        self.assertTrue(options)
                        state = state.apply(rng.choice(options))
                        self.assertLess(state.steps, 2 * n * n + 6 * n)
                    recover(state.get_tree(), self.reference(n), ['NN'] * n)

    def test_root_chain_and_inventory(self):
        for method in ('ml-gap', 'set-based'):
            core = self.backend.core_for(method)
            transitions = self.actions(method, core)
            validate_inventory(method, transitions, [ROOT_CHAIN])
            with self.assertRaises(ValueError):
                validate_inventory(method, [a for a in transitions if a.label != ROOT_CHAIN], [ROOT_CHAIN])
            state = self.initial(core, 1).apply(core.SHIFT)
            self.assertIsNone(AnchorPolicy(method, state).reason(core.Action('LABEL', ROOT_CHAIN)))


@unittest.skipUnless(BACKEND and importlib.util.find_spec('torch'), 'Requires backend and PyTorch')
class NeuralMaskTests(unittest.TestCase):
    actions = ConstraintTests.actions
    initial = ConstraintTests.initial
    reference = ConstraintTests.reference

    @classmethod
    def setUpClass(cls):
        cls.backend = backend(Path(BACKEND))

    # One integration check uses genuine core states and the production decoder,
    # with adverse logits rather than downloading/training a neural encoder.
    def test_production_decoder_masks_adverse_scores(self):
        import torch
        from types import SimpleNamespace
        from pipeline.discontinuous.runtime import decode, score
        for method in ('ml-gap', 'set-based'):
            core = self.backend.core_for(method)
            transitions = self.actions(method, core)
            test = self
            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = torch.nn.Parameter(torch.zeros(1))
                    self.transitions = transitions
                def initial(self, trees):
                    return [SimpleNamespace(core=test.initial(core, len(tree.leaves))) for tree in trees]
                def advance(self, states, actions):
                    return [SimpleNamespace(core=s.core.apply(a)) for s, a in zip(states, actions)]
            def fixed(method, model, state):
                return [a if state.legal(a) else None for a in transitions]
            def scored(method, model, states):
                options = []
                for s in states:
                    candidates = list(transitions)
                    if method == 'set-based':
                        candidates = [a for a in candidates if a.kind != 'COMBINE']
                        candidates += [core.Action('COMBINE', item=span) for span in sorted(s.core.memory, key=max)]
                    options.append([a if s.core.legal(a) else None for a in candidates])
                width = max(map(len, options))
                for choices in options:
                    choices.extend([None] * (width - len(choices)))
                priority = {'NO_LABEL': 10., 'MERGE': 9., 'COMBINE': 9., 'GAP': 8., 'SHIFT': 5., 'LABEL': 2.}
                logits = torch.tensor([[priority[a.kind] if a else float('-inf') for a in choices] for choices in options])
                return logits, options
            neural = SimpleNamespace(fixed_options=fixed, scored_options=scored,
                                     step_limit=lambda m, model, n: 2*n*n + 6*n,
                                     output_tree=lambda m, model, state: state.get_tree())
            references = [self.reference(n) for n in [2, 1, 5, 3]]
            rows = [Row(project(s, ['NN'] * s.n, core.Node), (), str(i)) for i, s in enumerate(references)]
            model = Model()
            trees, failures = decode(neural, method, model, rows, batch_size=4, constrained=True)
            self.assertEqual(failures, [None] * 4)
            self.assertEqual(score(rows, references, trees, failures)['malformed_sentences'], 0)
            raw, errors = decode(neural, method, model, rows, batch_size=4, constrained=False)
            self.assertGreater(score(rows, references, raw, errors)['malformed_sentences'], 0)
