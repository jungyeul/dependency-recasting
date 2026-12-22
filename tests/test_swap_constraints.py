"""Constrained single/compound SWAP round trips, finite search and neural IDs."""
import itertools
import os
from pathlib import Path
import random
import unittest

from pipeline.discontinuous.constraints import AnchorPolicy, validate_inventory, ranked_valid_columns
from pipeline.discontinuous.data import project, recover, DirectHeadRules
from pipeline.discontinuous.example import sentence as example
from pipeline.discontinuous.prepare import backend
from pipeline.discontinuous.records import Row
from pipeline.discontinuous.swap import (round_trip, neural_api, SwapPolicy,
                                           completion_exists, completion_key, _COMPLETIONS)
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
                    state = self.initial(n)
                    for action in actions:
                        self.assertIsNone(AnchorPolicy(method, state, self.actions(method)).reason(action))
                        state = state.apply(action)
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

    def test_two_unread_words_do_not_hide_an_impossible_temporary_group(self):
        c = self.core
        for method in ('swap', 'compound-swap'):
            # Final root closure is learned only in the left-headed direction.
            # Reopening this non-root group consumes the only completed partner
            # that could close it while retaining an accessible root anchor.
            inventory = [a for a in self.actions(method)
                         if not (a.kind == 'BINARY-R' and a.label == 'D_root')]
            state = self.initial(5)
            for action in (c.SHIFT, c.SHIFT, c.Action('UNARY', 'D_dep'),
                           c.Action('BINARY-L', 'D_dep:'), c.SHIFT,
                           c.Action('UNARY', 'D_dep')):
                state = state.apply(action)
            reopen = c.Action('BINARY-L', 'D_dep:')
            close = c.Action('BINARY-L', 'D_dep')
            self.assertEqual(len(state.buffer), 2)
            self.assertIsNone(SwapPolicy(state, inventory, completion_checks=False).reason(reopen))
            policy = SwapPolicy(state, inventory)
            self.assertIn('completion', policy.reason(reopen))
            self.assertIsNone(policy.reason(close))
            self.assertFalse(completion_exists(state.apply(reopen), tuple(inventory)))
            self.assertTrue(completion_exists(state.apply(close), tuple(inventory)))

    def test_inconclusive_diagnostic_is_not_a_decoding_certificate(self):
        for method in ('swap', 'compound-swap'):
            inventory = tuple(self.actions(method))
            state = self.initial(45)
            _COMPLETIONS.clear()
            self.assertIsNone(completion_exists(state, inventory, budget=[1]))
            self.assertTrue(completion_exists(state, inventory))
            self.assertIsNone(SwapPolicy(state, inventory).reason(self.core.SHIFT))

    def test_completion_profiles_preserve_learned_closing_directions(self):
        c = self.core
        def temporary(label):
            words = self.initial(3).words
            completed = c.Node('D_dep', (words[1],), head=1)
            group = c.Node(label, (words[0], completed), head=0)
            return c.State(words, frozenset(('ROOT',)), (group,), (words[2],))
        inventory = tuple(self.actions('swap') + [c.Action(k, label)
            for k in ('BINARY-L', 'BINARY-R') for label in ('D_other', 'D_other:')])
        a, b = temporary('D_dep:'), temporary('D_other:')
        self.assertEqual(completion_key(a, inventory), completion_key(b, inventory))
        asymmetric = tuple(x for x in inventory
                           if not (x.kind == 'BINARY-L' and x.label == 'D_other'))
        self.assertNotEqual(completion_key(a, asymmetric), completion_key(b, asymmetric))
        self.assertEqual(completion_exists(a, inventory), completion_exists(b, inventory))

    def test_completion_abstraction_matches_exhaustive_concrete_search(self):
        def node(n):
            return n.label, n.index, n.head, tuple(node(c) for c in n.children)
        def key(state):
            return (tuple(node(n) for n in state.stack),
                    tuple(node(n) for n in state.buffer),
                    node(state.result) if state.result else None)
        c = self.core
        for method in ('swap', 'compound-swap'):
            full = self.actions(method) + [c.Action(k, label)
                for k in ('BINARY-L', 'BINARY-R') for label in ('D_other', 'D_other:')]
            for inventory in (full, [a for a in full if not (
                    a.kind == 'BINARY-R' and a.label == 'D_root') and not (
                    a.kind == 'BINARY-L' and a.label == 'D_other')]):
                initial = self.initial(3)
                pending, states, predecessors, terminals = [initial], {}, {}, set()
                while pending:
                    state = pending.pop(); signature = key(state)
                    if signature in states:
                        continue
                    states[signature] = state
                    self.assertLess(len(states), 20000)
                    if state.finished():
                        terminals.add(signature)
                        continue
                    policy = SwapPolicy(state, inventory, completion_checks=False, closure_checks=False)
                    for action in inventory:
                        if policy.local_reason(action) is not None:
                            continue
                        following = state.apply(action); child = key(following)
                        predecessors.setdefault(child, set()).add(signature)
                        pending.append(following)
                # Backward graph reachability is independent of the compressed
                # forward DFS and its memoized frontier summaries.
                winning, pending = set(terminals), list(terminals)
                while pending:
                    for parent in predecessors.get(pending.pop(), ()):
                        if parent not in winning:
                            winning.add(parent); pending.append(parent)
                self.assertTrue(terminals)
                for signature, state in states.items():
                    self.assertEqual(completion_exists(state, tuple(inventory)),
                                     signature in winning)

    def test_long_sparse_inventory_walks_always_keep_a_completion(self):
        for method in ('swap', 'compound-swap'):
            inventory = [a for a in self.actions(method)
                         if not (a.kind == 'BINARY-R' and a.label == 'D_root')]
            for n in (5, 11, 45):
                state = self.initial(n)
                rng = random.Random(1111 + n)
                while not state.finished():
                    self.assertLess(state.steps, 3 * n * n + 4 * n + 5)
                    allowed = [a for a in inventory if SwapPolicy(state, inventory).reason(a) is None]
                    self.assertTrue(allowed, (method, n, state.steps))
                    state = state.apply(rng.choice(allowed))
                reference = Sentence(tuple(Token(i, 'w', 0 if i == 1 else 1,
                    'root' if i == 1 else 'dep') for i in range(1, n + 1)))
                recover(self.core.restore(state.result), reference, ['NN'] * n)

    def test_right_closing_group_cannot_finish_at_stack_floor(self):
        c = self.core
        for method in ('swap', 'compound-swap'):
            inventory = tuple(self.actions(method) + [c.Action('BINARY-L', 'D_other:'),
                                                     c.Action('BINARY-R', 'D_other')])
            state = self.initial(70)
            for action in (c.SHIFT, c.SHIFT, c.Action('UNARY', 'D_dep'),
                           c.Action('BINARY-L', 'D_other:')):
                state = state.apply(action)
            self.assertIsNone(SwapPolicy(state, inventory, completion_checks=False,
                                        closure_checks=False).local_reason(c.SHIFT))
            self.assertIn('closing partner', SwapPolicy(state, inventory).closure_error)
            # The impossibility follows without enumerating the unread suffix.
            _COMPLETIONS.clear()
            self.assertFalse(completion_exists(state, inventory, budget=[1]))

    def test_temporary_root_cannot_bury_a_later_unreturnable_anchor(self):
        c=self.core
        for method in ('swap','compound-swap'):
            state=self.initial(13);w=state.words
            completed=c.Node('D_dep',(w[0],),head=0)
            child=c.Node('D_dep',(w[1],),head=1)
            root=c.Node('D_root:',(child,w[2]),head=2)
            state=c.State(w,frozenset(('ROOT',)),(completed,w[3],root),w[4:])
            inventory=tuple(self.actions(method))
            unpruned=SwapPolicy(state,inventory,completion_checks=False,closure_checks=False)
            self.assertIsNone(unpruned.local_reason(c.SHIFT))
            self.assertIn('unreturnable',SwapPolicy(state,inventory).closure_error)
            _COMPLETIONS.clear()
            self.assertFalse(completion_exists(state,inventory,budget=[1]))

    def test_left_closing_partner_respects_returnable_raw_blocks(self):
        c = self.core
        for skipped in (1, 2):
            state = self.initial(skipped + 4);words=state.words
            completed = c.Node('D_dep', (words[0],), head=0)
            anchor = skipped + 1
            dependent = c.Node('D_dep', (words[anchor + 1],), head=anchor + 1)
            group = c.Node('D_other:', (words[anchor], dependent), head=anchor)
            state = c.State(words, frozenset(('ROOT',)),
                            (completed,) + words[1:anchor] + (group,), (words[-1],))
            inventory = tuple([a for a in self.actions('compound-swap')
                               if a.kind != 'COMPOUNDSWAP' or a.count == 2] +
                              [c.Action('BINARY-L', 'D_other:'), c.Action('BINARY-R', 'D_other')])
            policy = SwapPolicy(state, inventory, completion_checks=False)
            if skipped == 2:
                self.assertIsNone(policy.closure_error)
                self.assertTrue(completion_exists(state, inventory))
            else:
                self.assertIn('closing partner', policy.closure_error)

    def test_ranked_certification_checks_only_needed_columns(self):
        class Policy:
            def __init__(self, blocked=()):self.seen=[];self.blocked=blocked
            def reason(self, action):
                self.seen.append(action)
                if action == 0:raise AssertionError('Unneeded low-score action was evaluated')
                return 'blocked' if action in self.blocked else None
        actions=[0, 1, 2, 3, None];scores=[1., 2., 3., 3., float('-inf')]
        policy=Policy()
        self.assertEqual(ranked_valid_columns(policy, actions, scores, 1), [2])
        self.assertEqual(policy.seen, [2])
        policy=Policy()
        self.assertEqual(ranked_valid_columns(policy, actions, scores, 2), [2,3])
        self.assertEqual(policy.seen, [2,3])
        policy=Policy((2,))
        self.assertEqual(ranked_valid_columns(policy, actions, scores, 2), [3,1])
        self.assertEqual(policy.seen, [2,3,1])

    def test_global_beam_skips_unused_parent_successors(self):
        from pipeline.discontinuous.beam import certified_beam_candidates
        class Policy:
            def __init__(self): self.seen=[]
            def reason(self, action):
                self.seen.append(action)
                if action == 'unused': raise AssertionError('Lower-ranked branch was checked')
                return 'blocked' if action == 'blocked' else None
        p=Policy()
        pool=[(10., 'finished', None, None), (9., 'a', 'blocked', p),
              (8., 'a', 'keep1', p), (8., 'b', 'keep2', p),
              (7., 'a', 'keep3', p), (6., 'a', 'unused', p)]
        self.assertEqual(certified_beam_candidates(pool,4),
                         [(10.,'finished',None),(8.,'a','keep1'),
                          (8.,'b','keep2'),(7.,'a','keep3')])
        self.assertEqual(p.seen,['blocked','keep1','keep2','keep3'])

    def test_ranked_and_eager_neural_decoding_are_identical(self):
        import torch
        import neural
        from pipeline.discontinuous.runtime import decode
        from pipeline.discontinuous.beam import decode as beam_decode
        api=neural_api(neural);torch.set_num_threads(2)
        for method in ('swap','compound-swap'):
            torch.manual_seed(1111)
            gold=project(example(), ['NN']*8, self.core.Node)
            _,actions,_=round_trip(self.core,gold,method=='compound-swap')
            rows=[Row(gold,actions,'ranked-eager-equivalence')]
            inventory=self.backend.training_inventory(method,self.core,rows,diagnostic=True)
            model=api.build_model(method,inventory,16)
            for decoder in (decode,beam_decode):
                eager,ee=decoder(api,method,model,rows,batch_size=1,constrained=True,
                                ranked_constraints=False)
                ranked,re=decoder(api,method,model,rows,batch_size=1,constrained=True,
                                  ranked_constraints=True)
                self.assertEqual(ee,re)
                self.assertEqual(ee,[None])
                self.assertEqual([x.bracket() for x in eager], [x.bracket() for x in ranked])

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
