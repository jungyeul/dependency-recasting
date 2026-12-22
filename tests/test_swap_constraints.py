"""Constrained single/compound SWAP round trips, finite search and neural IDs."""
import itertools
import os
from pathlib import Path
import random
import unittest

from pipeline.discontinuous.constraints import AnchorPolicy, validate_inventory
from pipeline.discontinuous.data import project, recover, DirectHeadRules
from pipeline.discontinuous.example import sentence as example
from pipeline.discontinuous.prepare import backend
from pipeline.discontinuous.records import Row
from pipeline.discontinuous.swap import round_trip, neural_api
from pipeline.dependency import Sentence, Token, TreeValidationError, validate_dependency_tree

BACKEND = os.environ.get('DISCONTINUOUS_REPO')


@unittest.skipUnless(BACKEND, 'Set DISCONTINUOUS_REPO')
class SwapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = backend(Path(BACKEND))
        cls.core = cls.backend.core_for('swap')

    def actions(self, method):
        c = self.core
        return [c.SHIFT, c.FINISH, c.Action('UNARY', 'ROOT'),
                c.Action('UNARY', 'D_root'), c.Action('UNARY', 'D_dep')] + [
            c.Action(k, label) for k in ('BINARY-L', 'BINARY-R')
            for label in ('D_dep', 'D_dep:', 'D_root', 'D_root:')] + (
            [c.SWAP] if method == 'swap' else [c.Action('COMPOUNDSWAP', count=i) for i in range(1, 5)])

    def initial(self, n):
        c = self.core
        return c.State(tuple(c.Node('NN', index=i, head=i, word='w') for i in range(n)), frozenset(('ROOT',)))

    def test_all_small_gold_trees(self):
        checked = 0
        for n in range(1, 5):
            for heads in itertools.product(range(n + 1), repeat=n):
                s = Sentence(tuple(Token(i, 'w', h, 'root' if h == 0 else 'dep')
                                   for i, h in enumerate(heads, 1)))
                try:
                    validate_dependency_tree(s, require_single_root=True)
                except TreeValidationError:
                    continue
                gold = project(s, ['NN'] * n, self.core.Node)
                for method in ('swap', 'compound-swap'):
                    rebuilt, actions, _ = round_trip(self.core, gold, method == 'compound-swap')
                    actual = recover(rebuilt, s, ['NN'] * n)
                    self.assertEqual([(t.head, t.deprel) for t in actual.tokens],
                                     [(t.head, t.deprel) for t in s.tokens])
                    self.assertEqual(actions, self.core.oracle(self.core.prepare(gold, DirectHeadRules()),
                        compound=method == 'compound-swap'))
                    checked += 1
        self.assertEqual(checked, 152)

    def test_every_small_admitted_prefix_finishes(self):
        def node(n):
            return n.label, n.index, n.head, tuple(node(c) for c in n.children)
        for method in ('swap', 'compound-swap'):
            actions = self.actions(method)
            validate_inventory(method, actions, ['ROOT'])
            for n in range(1, 5):
                pending, seen = [self.initial(n)], set()
                while pending:
                    state = pending.pop()
                    key = (tuple(node(x) for x in state.stack), tuple(node(x) for x in state.buffer),
                           node(state.result) if state.result else None)
                    if key in seen:
                        continue
                    seen.add(key)
                    self.assertLess(state.steps, 3 * n * n + 4 * n + 5)
                    if state.finished():
                        reference = Sentence(tuple(Token(i, 'w', 0 if i == 1 else 1,
                            'root' if i == 1 else 'dep') for i in range(1, n + 1)))
                        recover(self.core.restore(state.result), reference, ['NN'] * n)
                        continue
                    p = AnchorPolicy(method, state, actions)
                    allowed = [a for a in actions if p.reason(a) is None]
                    self.assertTrue(allowed, (method, n, state))
                    pending.extend(state.apply(a) for a in allowed)

    def test_shared_example_derivations(self):
        from pipeline.discontinuous.example import derivation
        for method in ('swap', 'compound-swap'):
            records, rebuilt = derivation(method, self.backend)
            self.assertEqual(records[0]['action'], 'Initial')
            self.assertEqual(records[-1]['action'], 'FINISH')
            self.assertTrue(any('SWAP' in row['action'] for row in records))
            actual = recover(rebuilt, example(), ['PRP', 'VBP', 'JJR', 'NN', 'IN', 'PRP', 'VBP', '.'])
            self.assertEqual([(t.head, t.deprel) for t in actual.tokens],
                             [(t.head, t.deprel) for t in example().tokens])

    def test_gold_temporary_group_after_root_commitment(self):
        # The root already has one dependent when a later child needs a
        # head-outward temporary group. Unread children remain usable even
        # though the pending root is the sole root candidate.
        reference = Sentence(tuple(Token(i, 'w', h, 'root' if h == 0 else 'dep')
                                   for i, h in enumerate((0, 1, 1, 3, 3, 1), 1)))
        gold = project(reference, ['NN'] * 6, self.core.Node)
        for method in ('swap', 'compound-swap'):
            rebuilt, actions, _ = round_trip(self.core, gold, method == 'compound-swap')
            state = self.initial(6)
            for action in actions:
                self.assertIsNone(AnchorPolicy(method, state, self.actions(method)).reason(action),
                                  (method, state.steps, action))
                state = state.apply(action)
            self.assertTrue(state.finished())
            self.assertEqual(recover(rebuilt, reference).tokens, reference.tokens)

    def test_root_cannot_bury_a_pending_nonroot_projection(self):
        for method in ('swap', 'compound-swap'):
            c = self.core
            state = self.initial(5)
            for action in (c.SHIFT, c.SHIFT, c.Action('UNARY', 'D_dep'),
                           c.Action('BINARY-L', 'D_dep:'), c.SHIFT, c.SHIFT,
                           c.Action('UNARY', 'D_dep')):
                state = state.apply(action)
            action = c.Action('BINARY-L', 'D_root:')
            self.assertTrue(state.legal(action))
            reason = AnchorPolicy(method, state, self.actions(method)).reason(action)
            self.assertEqual(reason, 'Close lower temporary projections before committing the root')

    def test_compound_equals_repeated_single_swap(self):
        s = self.initial(5)
        for _ in range(4):
            s = s.apply(self.core.SHIFT)
        compound = s.apply(self.core.Action('COMPOUNDSWAP', count=3))
        single = s
        for _ in range(3):
            single = single.apply(self.core.SWAP)
        self.assertEqual(compound.stack, single.stack)
        self.assertEqual(compound.buffer, single.buffer)

    def test_inventory_and_native_neural_models(self):
        import torch
        import neural
        api = neural_api(neural)
        torch.set_num_threads(2)
        for method in ('swap', 'compound-swap'):
            torch.manual_seed(1111)
            gold = project(example(), ['NN'] * 8, self.core.Node)
            _, actions, _ = round_trip(self.core, gold, method == 'compound-swap')
            rows = [Row(gold, actions, 'example')]
            inventory = self.backend.training_inventory(method, self.core, rows, diagnostic=True)
            validate_inventory(method, inventory['actions'], inventory['roots'])
            model = api.build_model(method, inventory, 16)
            self.assertEqual(len(model.transition_map), len(inventory['actions']))
            loss, _, count = api.teacher_loss(method, model, rows)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(count, len(actions))
            loss.backward()
            from pipeline.discontinuous.runtime import decode
            from pipeline.discontinuous.beam import decode as beam_decode
            for decoder in (decode, beam_decode):
                with self.subTest(method=method, decoder=decoder.__module__):
                    trees, failures = decoder(api, method, model, rows, batch_size=1, constrained=True)
                    self.assertEqual(failures, [None])
                    recover(trees[0], example(), ['NN'] * 8)

    def test_projection_closure_changes_neural_scores(self):
        import torch
        import neural
        api = neural_api(neural)
        for method in ('swap', 'compound-swap'):
            torch.manual_seed(1111)
            gold = project(example(), ['NN'] * 8, self.core.Node)
            _, actions, _ = round_trip(self.core, gold, method == 'compound-swap')
            rows = [Row(gold, actions, 'projection-state-regression')]
            inventory = self.backend.training_inventory(method, self.core, rows, diagnostic=True)
            model = api.build_model(method, inventory, 16)
            model.eval()
            state = model.initial([gold])[0]
            with torch.no_grad():
                for i, action in enumerate(actions):
                    following = model.advance([state], [action])[0]
                    if action.kind == 'UNARY' and action.label != 'ROOT':
                        # These states had exactly equal logits in the old scorer.
                        self.assertEqual(state.core.stack[-1].leaves, following.core.stack[-1].leaves)
                        self.assertEqual(state.core.stack[-1].head, following.core.stack[-1].head)
                        self.assertIn(action, api.fixed_options(method, model, following.core))
                        self.assertIn(actions[i + 1], api.fixed_options(method, model, state.core))
                        self.assertFalse(torch.equal(model([state]), model([following])))
                        self.assertIsNot(state.history, following.history)
                        self.assertIs(state.queue, following.queue)
                        break
                    state = following
                else:
                    self.fail('No unary-closure regression case was exercised')
            model.train()
            loss, _, _ = api.teacher_loss(method, model, rows)
            loss.backward()
            for name in ('transition_embedding', 'constituent_reduce_lstm'):
                parameters = getattr(model, name).parameters()
                self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0
                                    for p in parameters), (method, name))

    def test_neural_stack_matches_core_and_reshift_uses_original_token(self):
        import torch
        import neural
        api = neural_api(neural)
        reference = Sentence(tuple(Token(i, 'w', h, 'root' if h == 0 else 'dep')
                                   for i, h in enumerate((4, 5, 5, 5, 0), 1)))
        for method in ('swap', 'compound-swap'):
            torch.manual_seed(1111)
            gold = project(reference, ['NN'] * 5, self.core.Node)
            _, actions, _ = round_trip(self.core, gold, method == 'compound-swap')
            inventory = self.backend.training_inventory(method, self.core,
                [Row(gold, actions, 'return-state-regression')], diagnostic=True)
            model = api.build_model(method, inventory, 16)
            model.eval()
            state = model.initial([gold])[0]
            returned = False
            with torch.no_grad():
                for action in actions:
                    previous_core = state.core
                    old_brackets = tuple(n.bracket() for n in previous_core.stack)
                    state = model.advance([state], [action])[0]
                    cursor, nodes = state.stack, []
                    while cursor.parent is not None:
                        nodes.append(cursor.value.value.value)
                        cursor = cursor.parent
                    self.assertEqual(list(reversed(nodes)), list(state.core.stack))
                    self.assertEqual(old_brackets, tuple(n.bracket() for n in previous_core.stack))
                    if action.kind in ('SWAP', 'COMPOUNDSWAP'):
                        returned = True
                    elif action.kind == 'SHIFT' and returned:
                        node = state.core.stack[-1]
                        torch.testing.assert_close(state.stack.value.value.tree_hx,
                                                   state.queue[node.index + 1].hx.unsqueeze(0))
            self.assertTrue(returned)
            self.assertTrue(state.core.finished())

    def test_neural_beam_branches_do_not_mutate_shared_prefix(self):
        import torch
        import neural
        api = neural_api(neural)
        for method in ('swap', 'compound-swap'):
            torch.manual_seed(1111)
            gold = project(example(), ['NN'] * 8, self.core.Node)
            _, actions, _ = round_trip(self.core, gold, method == 'compound-swap')
            inventory = self.backend.training_inventory(method, self.core,
                [Row(gold, actions, 'branch-state-regression')], diagnostic=True)
            model = api.build_model(method, inventory, 16)
            model.eval()
            state = model.initial([gold])[0]
            with torch.no_grad():
                for action in actions:
                    options = [a for a in api.fixed_options(method, model, state.core) if a is not None]
                    if len(options) >= 2:
                        original = tuple(n.bracket() for n in state.core.stack)
                        scores = model([state]).clone()
                        branches = model.advance([state, state], options[:2])
                        self.assertEqual(original, tuple(n.bracket() for n in state.core.stack))
                        torch.testing.assert_close(scores, model([state]), rtol=0, atol=0)
                        self.assertIsNot(branches[0].history, branches[1].history)
                        self.assertIs(branches[0].queue, state.queue)
                        break
                    state = model.advance([state], [action])[0]
                else:
                    self.fail('No branch point was exercised')

    def test_compound_counts_have_distinct_neural_targets(self):
        import torch
        import neural
        torch.manual_seed(1111)
        reference = Sentence(tuple(Token(i, 'w', h, 'root' if h == 0 else 'dep')
                                   for i, h in enumerate((4, 5, 5, 5, 0), 1)))
        gold = project(reference, ['NN'] * 5, self.core.Node)
        _, actions, _ = round_trip(self.core, gold, compound=True)
        self.assertTrue(any(a.kind == 'COMPOUNDSWAP' and a.count == 2 for a in actions))
        rows = [Row(gold, actions, 'two-token-return')]
        inventory = self.backend.training_inventory('compound-swap', self.core, rows, diagnostic=True)
        api = neural_api(neural)
        model = api.build_model('compound-swap', inventory, 16)
        first = self.core.Action('COMPOUNDSWAP', count=1)
        second = self.core.Action('COMPOUNDSWAP', count=2)
        self.assertNotEqual(model.transition_map[first], model.transition_map[second])
        loss, _, count = api.teacher_loss('compound-swap', model, rows)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(count, len(actions))
        loss.backward()


if __name__ == '__main__':
    unittest.main()
