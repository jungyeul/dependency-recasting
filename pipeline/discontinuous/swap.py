"""Shared native SWAP semantics, neural features and dependency constraints."""
from collections import OrderedDict
from functools import lru_cache

from .data import relation_value, DirectHeadRules

SWAP_METHODS = ('swap', 'compound-swap')
_COMPLETIONS = OrderedDict()


@lru_cache(maxsize=64)
def _binary_labels(transitions):
    return {kind: frozenset(a.label for a in transitions if a.kind == kind)
            for kind in ('BINARY-L', 'BINARY-R')}


def completion_key(state, transitions):
    """Keep every frontier distinction that can affect a future legal action.

    Completed non-root projections differ only in their leftmost position for
    SWAP access. A temporary projection must preserve its relation, but another
    relation with exactly the same learned closing/continuing directions has
    identical future behavior. Two exposed temporary projections cannot merge,
    so their relation names never need to be compared with each other.
    """
    labels = _binary_labels(transitions)

    def item(n):
        if n.preterminal:
            return ('raw', n.index)
        if n.temporary:
            base = n.label[:-1]
            profile = tuple(label in labels[kind]
                            for kind in ('BINARY-L', 'BINARY-R')
                            for label in (base, n.label))
            return ('temporary', base == 'D_root', profile, n.head, min(n.leaves))
        return (n.label if n.label in ('ROOT', 'D_root') else 'completed', min(n.leaves))
    return (transitions, len(state.words), state.roots,
            tuple(item(n) for n in state.stack), tuple(item(n) for n in state.buffer),
            bool(state.result))


def _remember_completion(key, value):
    _COMPLETIONS[key] = value
    _COMPLETIONS.move_to_end(key)
    if len(_COMPLETIONS) > 20000:
        _COMPLETIONS.popitem(last=False)


def completion_exists(state, transitions, budget=None):
    """Decide structural completion with the fixed learned action inventory.

    Decoding uses the unbounded, finite search; it never treats an unfinished
    search as evidence of viability. ``budget`` is an optional mutable node
    counter for diagnostics only, where None can mean inconclusive. The explicit
    DFS stack avoids Python's recursion limit on long sentences. Only certified
    results enter the cache. Neither words, POS values, model scores nor gold
    arcs enter the completion test.
    """
    if state.finished():
        return True
    key = completion_key(state, transitions)
    if key in _COMPLETIONS:
        _COMPLETIONS.move_to_end(key)
        return _COMPLETIONS[key]
    frames, active = [], set()

    def push(current, signature):
        if budget is not None:
            if budget[0] <= 0:
                return False
            budget[0] -= 1
        policy = SwapPolicy(current, transitions, completion_checks=False)
        actions = [a for a in transitions if policy.local_reason(a) is None]
        # Prefer direct closures over temporary groups and lexical returns.
        # The order affects witness-finding cost, never model action scores.
        actions.sort(key=lambda a: (a.kind != 'FINISH',
                                   a.label not in ('ROOT', 'D_root'),
                                   a.kind in ('SWAP', 'COMPOUNDSWAP'),
                                   a.kind == 'SHIFT', a.label.endswith(':')))
        frames.append((current, signature, iter(actions), set()))
        active.add(signature)
        return True

    if not push(state, key):
        return None
    while frames:
        current, signature, actions, seen = frames[-1]
        for action in actions:
            following = current.apply(action)
            successor = completion_key(following, transitions)
            if successor in seen:
                continue
            seen.add(successor)
            known = True if following.finished() else _COMPLETIONS.get(successor)
            if known is True:
                for _, ancestor, _, _ in frames:
                    _remember_completion(ancestor, True)
                return True
            if known is False:
                continue
            if successor in active:
                raise RuntimeError('SWAP completion abstraction unexpectedly cycled')
            if not push(following, successor):
                return None
            break
        else:
            _remember_completion(signature, False)
            active.remove(signature)
            frames.pop()
    return False

class Backend:
    def __init__(self, native):
        self.native = native

    def __getattr__(self, name):
        return getattr(self.native, name)

    def core_for(self, method):
        return self.native.core_for('swap' if method == 'compound-swap' else method)

    def training_inventory(self, method, core, rows, diagnostic=False):
        inventory = self.native.training_inventory(
            'swap' if method == 'compound-swap' else method, core, rows, diagnostic)
        if method in SWAP_METHODS:
            actions = set(inventory['actions'])
            if method == 'compound-swap':
                actions.discard(core.SWAP)
                maximum = max((a.count for a in actions if a.kind == 'COMPOUNDSWAP'), default=1)
                actions.update(core.Action('COMPOUNDSWAP', count=k) for k in range(1, maximum + 1))
            # ROOT and D_root are training-derived labels. Their two unary
            # closures support singleton inputs without reading evaluation gold.
            actions.update((core.Action('UNARY', 'ROOT'), core.Action('UNARY', 'D_root')))
            inventory['actions'] = sorted(actions, key=self.native.action_key)
            inventory['max_unaries'] = max(2, inventory['max_unaries'])
        return inventory


class NeuralAPI:
    def __init__(self, native):
        self.native = native

    def __getattr__(self, name):
        return getattr(self.native, name)

    def build_model(self, method, inventory, hidden_size):
        if method not in SWAP_METHODS:
            return self.native.build_model(method, inventory, hidden_size)
        from .swap_model import SwapModel
        return SwapModel(method, inventory, hidden_size)

    def fixed_options(self, method, model, state):
        return self.native.fixed_options('swap' if method == 'compound-swap' else method, model, state)

    def scored_options(self, method, model, states):
        return self.native.scored_options('swap' if method == 'compound-swap' else method, model, states)

    def teacher_loss(self, method, model, rows):
        return self.native.teacher_loss('swap' if method == 'compound-swap' else method, model, rows)

    def output_tree(self, method, model, state):
        return self.native.output_tree('swap' if method == 'compound-swap' else method, model, state)

    def step_limit(self, method, model, n):
        return self.native.step_limit('swap' if method == 'compound-swap' else method, model, n)


def neural_api(native):
    return native if isinstance(native, NeuralAPI) else NeuralAPI(native)


def round_trip(core, gold, compound=False):
    prepared = core.prepare(gold, DirectHeadRules())
    actions = core.oracle(prepared, compound=compound)
    words = tuple(core.Node(n.label, index=n.index, word=n.word, head=n.index)
                  for n in core.terminals(gold))
    state = core.State(words, frozenset((gold.label,)))
    for action in actions:
        reason = SwapPolicy(state).reason(action)
        if reason is not None:
            raise ValueError(f'Gold SWAP action {action} was masked: {reason}')
        state = state.apply(action)
    if not state.finished():
        raise ValueError('SWAP oracle failed to finish')
    result = core.restore(state.result)
    if result.bracket() != gold.bracket():
        raise ValueError('SWAP replay changed the indexed projection')
    return result, actions, ()


def validate_inventory(transitions, roots):
    observed = {(a.kind, a.label) for a in transitions}
    required = {('SHIFT', ''), ('FINISH', ''), ('UNARY', 'ROOT'), ('UNARY', 'D_root')}
    if 'ROOT' not in roots or not required <= observed:
        raise ValueError('SWAP inventory requires SHIFT, FINISH and ROOT/D_root unary closure')


class SwapPolicy:
    """One direct anchor per restored projection; native SWAP order preserved."""
    def __init__(self, state, transitions=None, completion_checks=True, closure_checks=True):
        self.state = state
        self.completion_checks = completion_checks
        self.completion_results = {}
        self.transitions = tuple(transitions) if transitions is not None else None
        self.binary = ({k: {a.label for a in self.transitions if a.kind == k}
                        for k in ('BINARY-L', 'BINARY-R')} if self.transitions is not None else None)
        self.frontier = state.stack + state.buffer
        self.anchors = {}
        self.error = None

        def inspect(node):
            if node in self.anchors:
                return self.anchors[node]
            if node.preterminal:
                exposed = node.index
            elif node.label == 'ROOT':
                if len(node.children) != 1 or node.children[0].label != 'D_root':
                    self.error = 'ROOT must wrap exactly one completed D_root projection'
                for child in node.children:
                    inspect(child)
                exposed = None
            else:
                found = [a for child in node.children if (a := inspect(child)) is not None]
                exposed = found[0] if len(found) == 1 else None
                base = node.label[:-1] if node.temporary else node.label
                try:
                    if not relation_value(base):
                        raise ValueError('empty relation')
                except ValueError:
                    self.error = 'A projection needs a dependency-relation label'
                if len(found) != 1 or node.head != exposed:
                    self.error = 'A projection needs exactly one direct lexical anchor as head'
                if any(c.temporary and c.label[:-1] != base for c in node.children):
                    self.error = 'A temporary group must keep its parent relation'
                if not node.temporary:
                    exposed = None
            self.anchors[node] = exposed
            return exposed

        self.available = frozenset(a for n in self.frontier if (a := inspect(n)) is not None)
        committed = [n for n in self.frontier if n.label == 'D_root:']
        candidates = committed or [n for n in self.frontier if n.preterminal]
        self.roots = frozenset(self.anchors[n] for n in candidates if self.usable_root(n))

        self.closure_error = None
        if closure_checks and self.binary is not None and not self.error:
            for i, node in enumerate(state.stack):
                if not node.temporary:
                    continue
                base = node.label[:-1]
                if base == 'D_root' and any(
                        left.preterminal and left.index >= min(node.leaves)
                        for left in state.stack[:i]):
                    # Root cannot become a dependent after closing. A buried
                    # raw item must therefore be returned before closure, but
                    # its original-index guard can never improve as the root
                    # acquires children and its minimum index decreases.
                    self.closure_error = 'A temporary root buries an unreturnable raw anchor'
                    break
                if base in self.binary['BINARY-L']:
                    continue
                if (base not in self.binary['BINARY-R'] or
                        not self.left_closing_partner(i, node)):
                    self.closure_error = 'A temporary group has no accessible learned closing partner'
                    break

    def left_closing_partner(self, index, node):
        """A non-returnable group cannot acquire a new item on its left.

        If left-headed closure is absent, a completed left partner must already
        exist below the group. Only eligible raw terminals can be returned from
        between them. The group's left edge can only decrease during further
        composition, so an ineligible intervening terminal never becomes usable.
        """
        skipped, boundary = 0, min(node.leaves)
        for left in reversed(self.state.stack[:index]):
            if left.preterminal:
                if left.index >= boundary:
                    return False
                skipped += 1
                continue
            if left.temporary:
                return False
            counts = {1 if a.kind == 'SWAP' else a.count
                      for a in self.transitions if a.kind in ('SWAP', 'COMPOUNDSWAP')}
            if skipped == 0 or 1 in counts:
                return True
            reachable = {0}
            for size in range(1, skipped + 1):
                if any(size - k in reachable for k in counts if k > 0):
                    reachable.add(size)
            return skipped in reachable
        return False

    def usable_root(self, node):
        if self.binary is None or 'D_root' in self.binary['BINARY-R']:
            return True
        stack, buffer = self.state.stack, self.state.buffer
        if node in stack:
            index = stack.index(node)
            if index < len(stack) - 1 or buffer:
                return True
            lower = stack[:index]
        else:
            if buffer.index(node) < len(buffer) - 1:
                return True
            lower = stack
        # A rightmost root needs another raw item to return and shift, so that
        # the root can become the left child of the learned final reduction.
        boundary = min(node.leaves)
        for item in reversed(lower):
            if item.preterminal:
                return item.index < boundary
            if item.temporary or 'D_root:' not in self.binary['BINARY-R']:
                return False
            boundary = min(boundary, min(item.leaves))
        return len(self.state.words) == 1

    def can_move_from_stack(self, base):
        return self.binary is None or base in self.binary['BINARY-L'] or base + ':' in self.binary['BINARY-L']

    def reason(self, action):
        reason = self.local_reason(action)
        if reason is not None:
            return reason
        if self.completion_checks and self.transitions is not None:
            following = self.state.apply(action)
            next_policy = SwapPolicy(following, self.transitions, completion_checks=False)
            if next_policy.available and not next_policy.roots:
                return 'Action would strand the root without an inventory-supported finishing direction'
            key = completion_key(following, self.transitions)
            if key not in self.completion_results:
                self.completion_results[key] = completion_exists(following, self.transitions)
            if self.completion_results[key] is not True:
                return 'Action would leave no inventory-supported dependency completion'
        return None

    def local_reason(self, action):
        if action is None or not self.state.legal(action):
            return 'Native transition is illegal'
        if self.error:
            return self.error
        if self.closure_error:
            return self.closure_error
        s, buffer = self.state.stack, self.state.buffer
        if action.kind == 'FINISH':
            return None if s[0].label == 'ROOT' else 'FINISH requires the ROOT wrapper'
        if not self.available:
            if action.kind == 'UNARY' and action.label == 'ROOT' and not buffer and len(s) == 1 and s[0].label == 'D_root':
                return None
            return 'Close the final D_root with ROOT and FINISH'
        if not self.roots:
            return 'No anchor remains available for the sentence root'
        if action.kind in ('SWAP', 'COMPOUNDSWAP'):
            return None
        if action.kind == 'SHIFT':
            if s and s[-1].temporary and not self.can_move_from_stack(s[-1].label[:-1]):
                return 'Close the temporary group before burying its unsupported LEFT continuation'
            if len(buffer) == 1 and len(self.roots) == 1 and buffer[0].index in self.roots and any(
                    n.temporary and n.label != 'D_root:' for n in s):
                return 'Close non-root temporary groups before shifting the sole root anchor'
            return None
        if action.kind not in ('UNARY', 'BINARY-L', 'BINARY-R'):
            return 'Action outside the dependency projection inventory'
        if action.kind == 'UNARY':
            if not s[-1].preterminal or action.label.endswith(':'):
                return 'UNARY closes a raw lexical item; ROOT alone wraps D_root'
            anchor = s[-1].index
            other = s[:-1] + buffer
        else:
            nodes = s[-2:]
            exposed = [self.anchors[n] for n in nodes if self.anchors[n] is not None]
            if len(exposed) != 1:
                return 'A binary reduction requires exactly one direct lexical anchor'
            anchor = exposed[0]
            head = nodes[0].head if action.kind == 'BINARY-L' else nodes[1].head
            if head != anchor:
                return 'Head direction must select the exposed lexical anchor'
            other = s[:-2] + buffer
        base = action.label[:-1] if action.label.endswith(':') else action.label
        try:
            relation_value(base)
        except ValueError:
            return 'Only dependency projections can be constructed below ROOT'
        if action.kind != 'UNARY' and any(n.temporary and n.label[:-1] != base for n in nodes):
            return 'A temporary group must keep its parent relation'
        final = not other
        if final:
            return None if action.label == 'D_root' else 'Only D_root may close the full sentence'
        if action.label == 'D_root':
            return 'D_root is reserved for the full sentence'
        if base != 'D_root' and len(self.roots) - (anchor in self.roots) < 1:
            return 'A non-root projection would consume the final root candidate'
        if action.label.endswith(':'):
            if base == 'D_root' and any(n.label == 'D_root:' for n in other):
                return 'Only one temporary root group can be pending'
            if base == 'D_root' and any(n.temporary and n.label != 'D_root:' for n in other):
                # A committed root cannot become a dependent. An unfinished
                # projection below it cannot be accessed or returned by SWAP,
                # which only returns raw terminals, so neither can ever close.
                return 'Close lower temporary projections before committing the root'
            if base == 'D_root' and not buffer and any(self.anchors[n] is not None for n in other):
                return 'Close other available anchors before the final temporary root'
            completed = any(not n.preterminal and not n.temporary for n in other)
            # Once the root is committed, unread non-root anchors are still
            # usable dependents. Counting only root candidates incorrectly
            # rejected these ordinary head-outward gold combinations.
            future = buffer and self.can_move_from_stack(base) and (
                base == 'D_root' or any(self.roots - {anchor, self.anchors[n]} for n in buffer))
            if not completed and not future:
                return 'A temporary group requires another completed or usable future dependent'
        return None

    def mask(self, actions):
        return [self.reason(action) is None for action in actions]
