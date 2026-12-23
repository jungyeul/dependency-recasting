"""Beam ranking, dead-prefix handling, constraint preservation and neural states."""
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from pipeline.discontinuous.beam import decode as beam_decode
from pipeline.discontinuous.prepare import backend
from pipeline.discontinuous.data import project, DirectHeadRules
from pipeline.discontinuous.records import Row
from pipeline.discontinuous.runtime import decode as greedy_decode, score
from pipeline.dependency import Sentence, Token
from tests import test_discontinuous_constraints as span_tests
from tests import test_sr_gap_constraints as sr_tests

TORCH = importlib.util.find_spec('torch')
BACKEND = os.environ.get('DISCONTINUOUS_REPO')


@dataclass(frozen=True)
class ToyState:
    stage: str = 'start'
    steps: int = 0
    words: tuple = ('word',)

    def finished(self):
        return self.stage in ('good', 'bad')


@unittest.skipUnless(TORCH, 'Requires PyTorch')
class BeamRankingTests(unittest.TestCase):
    def fixture(self, branch):
        import torch
        actions = ['A', 'B', 'C', 'D', 'E', 'LOOP']
        chart = {'start': {'A': (branch, .4), 'B': ('b', 0.)},
                 'a': {'C': ('bad', 0.), 'D': ('bad', 0.)},
                 'b': {'E': ('good', 0.)}, 'loop': {'LOOP': ('loop', 0.)}}
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
            def initial(self, trees):
                return [SimpleNamespace(core=ToyState()) for _ in trees]
            def advance(self, states, choices):
                return [SimpleNamespace(core=ToyState(chart[s.core.stage][a][0], s.core.steps + 1))
                        for s, a in zip(states, choices)]
        def fixed(method, model, core):
            return [a if a in chart.get(core.stage, {}) else None for a in actions]
        def scored(method, model, states):
            options = [fixed(method, model, s.core) for s in states]
            return torch.tensor([[chart.get(s.core.stage, {}).get(a, ('', float('-inf')))[1]
                                  for a in actions] for s in states]), options
        neural = SimpleNamespace(fixed_options=fixed, scored_options=scored,
                                 step_limit=lambda *args: 3,
                                 output_tree=lambda m, model, state: state.stage)
        return neural, Model(), [Row(None, (), 'one'), Row(None, (), 'two')]

    def test_beam_recovers_better_complete_path_than_greedy(self):
        neural, model, rows = self.fixture('a')
        greedy, _ = beam_decode(neural, 'toy', model, rows, 2, False, 1)
        beam, failures = beam_decode(neural, 'toy', model, rows, 2, False, 4)
        self.assertEqual(greedy, ['bad', 'bad'])
        self.assertEqual(beam, ['good', 'good'])
        self.assertEqual(failures, [None, None])

    def test_dead_prefix_does_not_abort_surviving_hypothesis(self):
        neural, model, rows = self.fixture('dead')
        greedy, failures = beam_decode(neural, 'toy', model, rows, 2, False, 1)
        beam, errors = beam_decode(neural, 'toy', model, rows, 2, False, 4)
        self.assertEqual(greedy, [None, None])
        self.assertTrue(all(failures))
        self.assertEqual(beam, ['good', 'good'])
        self.assertEqual(errors, [None, None])

    def test_finished_hypothesis_survives_step_bound(self):
        neural, model, rows = self.fixture('loop')
        beam, failures = beam_decode(neural, 'toy', model, rows, 2, False, 4)
        self.assertEqual(beam, ['good', 'good'])
        self.assertEqual(failures, [None, None])


@unittest.skipUnless(TORCH and BACKEND, 'Requires PyTorch and the pinned backend')
class ParserBeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = backend(Path(BACKEND))
        import neural
        cls.neural = neural
        import torch
        torch.set_num_threads(2)

    def fixture(self, method):
        import torch
        core = self.backend.core_for(method)
        if method == 'sr-gap':
            helper = SimpleNamespace(core=core)
            transitions = sr_tests.SRGapConstraintTests.actions(helper)
            initial = lambda n: sr_tests.SRGapConstraintTests.initial(helper, n)
        else:
            transitions = span_tests.ConstraintTests.actions(None, method, core)
            initial = lambda n: span_tests.ConstraintTests.initial(None, core, n)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.transitions, self.core = transitions, core
                if method == 'set-based':
                    self.combine_index = transitions.index(core.Action('COMBINE'))
            def initial(self, trees):
                return [SimpleNamespace(core=initial(len(t.leaves))) for t in trees]
            def advance(self, states, actions):
                return [SimpleNamespace(core=s.core.apply(a)) for s, a in zip(states, actions)]
            def forward(self, states):
                priority = dict(SHIFT=10., GAP=9., LEFT=8., RIGHT=7., UNARY=2.,
                                MERGE=9., COMBINE=9., NO_LABEL=11., LABEL=2.)
                return torch.tensor([[priority[a.kind] for a in transitions] for _ in states])
            def partner_scores(self, states, partners):
                return torch.zeros(sum(map(len, partners)))
        references = [span_tests.ConstraintTests.reference(None, n) for n in (2, 1, 5, 3)]
        rows = [Row(project(s, ['NN'] * s.n, core.Node), (), str(i)) for i, s in enumerate(references)]
        return Model(), rows, references

    def test_width_one_matches_greedy_for_all_three_parsers(self):
        for method in ('sr-gap', 'ml-gap', 'set-based'):
            with self.subTest(method=method):
                model, rows, references = self.fixture(method)
                greedy, g_errors = greedy_decode(self.neural, method, model, rows, 4, True)
                beam, b_errors = beam_decode(self.neural, method, model, rows, 4, True, 1)
                self.assertEqual(g_errors, b_errors)
                self.assertEqual([t.bracket() for t in greedy], [t.bracket() for t in beam])

    def test_width_four_preserves_constraints_under_adverse_scores(self):
        for method in ('sr-gap', 'ml-gap', 'set-based'):
            with self.subTest(method=method):
                model, rows, references = self.fixture(method)
                trees, errors = beam_decode(self.neural, method, model, rows, 4, True, 4)
                self.assertEqual(errors, [None] * len(rows))
                self.assertEqual(score(rows, references, trees, errors)['malformed_sentences'], 0)

    def test_real_neural_states_can_branch_without_downloads(self):
        import torch
        heads = [(0,), (0, 1), (2, 0), (0, 1, 1, 1), (4, 4, 4, 0), (4, 1, 1, 0), (0, 4, 4, 1)]
        references = [Sentence(tuple(Token(i, 'w' + str(i), head, 'root' if head == 0 else 'dep')
                                     for i, head in enumerate(values, 1))) for values in heads]
        for method in ('sr-gap', 'ml-gap', 'set-based'):
            with self.subTest(method=method):
                torch.manual_seed(1111)
                core = self.backend.core_for(method)
                rows = []
                for i, ref in enumerate(references):
                    gold = project(ref, ['NN'] * ref.n, core.Node)
                    actions = (core.oracle(core.transform(gold, DirectHeadRules())) if method == 'sr-gap'
                               else core.oracle(gold))
                    rows.append(Row(gold, actions, str(i)))
                inventory = self.backend.training_inventory(method, core, rows, diagnostic=True)
                model = self.neural.build_model(method, inventory, 16)
                greedy, g_errors = greedy_decode(self.neural, method, model, rows, 2, True)
                width_one, b_errors = beam_decode(self.neural, method, model, rows, 2, True, 1)
                self.assertEqual(g_errors, b_errors)
                self.assertEqual([t.bracket() if t else None for t in greedy],
                                 [t.bracket() if t else None for t in width_one])
                trees, errors = beam_decode(self.neural, method, model, rows, 2, True, 4)
                self.assertEqual(errors, [None] * len(rows))
                self.assertEqual(score(rows, references, trees, errors)['malformed_sentences'], 0)
