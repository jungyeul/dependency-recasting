"""Dependency-anchor legality for discontinuous constituency parsing.

A completed projection consumes its one exposed terminal. Unlabeled frontier
items contain forests of completed projections and at most one exposed terminal.
No dependency arcs or gold structure are inspected by this policy.
"""
from .data import relation_value

CONSTRAINED_METHODS = ('sr-gap', 'ml-gap', 'set-based')
CONSTRAINT_VERSION = 'dependency-anchors-v1'
ROOT_CHAIN = ('ROOT', 'D_root')
SR_ROOT = '@'.join(ROOT_CHAIN)


def constraint_version(method):
    return 'dependency-anchors-sr-gap-v1' if method == 'sr-gap' else CONSTRAINT_VERSION


class AnchorPolicy:
    """Compute the anchor summary once for all candidate actions in a state."""

    def __new__(cls, method, state, transitions=None):
        if method == 'sr-gap':
            return SRGapPolicy(state, transitions)
        return super().__new__(cls)

    def __init__(self, method, state, transitions=None):
        if method not in CONSTRAINED_METHODS:
            raise ValueError('Unknown constrained discontinuous parser: ' + method)
        self.method, self.state = method, state
        self.kinds = ({a.kind for a in transitions} if transitions is not None else
                      {'SHIFT', 'MERGE', 'GAP', 'COMBINE', 'LABEL', 'NO_LABEL'})
        covered = set()
        for _, indices in state.constituents:
            covered.update(indices)
        self.available = frozenset(range(state.position)) - covered
        self.unread = len(state.words) - state.position
        self.remaining_anchors = len(self.available) + self.unread
        if method == 'ml-gap':
            self.focus = state.d[-1] if state.d else frozenset()
            self.other = state.s
            frontier = state.s + state.d
        else:
            self.focus, self.other = state.focus, state.memory
            frontier = tuple(state.memory) + ((state.focus,) if state.focus else ())
        self.counts = {span: len(span & self.available) for span in frontier}

    @property
    def focus_anchors(self):
        return self.counts.get(self.focus, 0)

    def compatible(self, span):
        return self.focus_anchors + self.counts[span] <= 1

    def structural_continuation(self):
        """Can NO_LABEL be followed by an inventory-supported structural move?"""
        if self.unread and 'SHIFT' in self.kinds:
            return True
        if self.method == 'set-based':
            return 'COMBINE' in self.kinds and any(self.compatible(s) for s in self.other)
        if not self.other or 'MERGE' not in self.kinds:
            return False
        if self.compatible(self.other[-1]):
            return True
        return 'GAP' in self.kinds and any(self.compatible(s) for s in self.other[:-1])

    def reason(self, action):
        """Return None for a legal action, otherwise an inspectable explanation."""
        if action is None or not self.state.legal(action):
            return 'Native transition is illegal'
        if any(count > 1 for count in self.counts.values()):
            return 'A frontier item already contains multiple exposed anchors'
        if self.remaining_anchors < 1:
            return 'No anchor remains for the sentence root'
        kind = action.kind
        if kind == 'LABEL':
            if self.focus_anchors != 1:
                return 'A projection needs exactly one direct lexical anchor'
            labels = action.label
            if self.state.final_frontier:
                return None if labels == ROOT_CHAIN else 'Only ROOT over D_root may finish'
            if len(labels) != 1:
                return 'Only the final ROOT wrapper may introduce a unary projection chain'
            try:
                relation = relation_value(labels[0])
            except ValueError:
                return 'A projection needs a dependency-relation label'
            if not relation or relation == 'root':
                return 'The root relation is reserved for the full sentence'
            if self.remaining_anchors < 2:
                return 'A non-root projection would consume the last available anchor'
            return None
        if kind in ('MERGE', 'COMBINE'):
            partner = self.other[-1] if kind == 'MERGE' else action.item
            return None if self.compatible(partner) else 'Combining would give two direct anchors'
        if kind == 'GAP':
            if 'MERGE' in self.kinds and any(self.compatible(s) for s in self.other[:-1]):
                return None
            return 'GAP would leave no compatible item for the required merge'
        if kind == 'NO_LABEL':
            return None if self.structural_continuation() else 'NO_LABEL would leave no structural continuation'
        if kind == 'SHIFT':
            return None
        return 'Action outside the constrained dependency inventory'

    def mask(self, actions):
        return [self.reason(action) is None for action in actions]


def validate_inventory(method, transitions, roots):
    """Check the learned inventory; constraints never invent a learned action."""
    if method not in CONSTRAINED_METHODS:
        raise ValueError('Unknown constrained discontinuous parser: ' + method)
    if method == 'sr-gap':
        if SR_ROOT not in roots or not any(
                a.kind in ('UNARY', 'LEFT', 'RIGHT') and a.label == SR_ROOT for a in transitions):
            raise ValueError('The training inventory must contain ROOT@D_root and a root action')
        if not any(a.kind == 'SHIFT' for a in transitions):
            raise ValueError('The training inventory must contain SHIFT')
        return
    if ROOT_CHAIN not in roots or not any(
            a.kind == 'LABEL' and a.label == ROOT_CHAIN for a in transitions):
        raise ValueError('The training inventory must contain the ROOT/D_root label chain')
    if not any(a.kind == 'SHIFT' for a in transitions):
        raise ValueError('The training inventory must contain SHIFT')


class SRGapPolicy:
    """Headed binary reductions with exactly one exposed lexical anchor.

    A raw terminal or temporary binary node exposes its direct anchor. A
    completed relation projection consumes it. Temporary nodes retain the
    intended parent relation until a real projection closes them; restore()
    then flattens them. No gold tree, dependency arcs or parent links are read.
    """

    def __init__(self, state, transitions=None):
        self.method, self.state = 'sr-gap', state
        self.transitions = tuple(transitions) if transitions is not None else None
        self.unread = len(state.words) - state.position
        self.frontier = state.s + state.d
        self.anchors, self.error = {}, None

        def inspect(node):
            if node in self.anchors:
                return self.anchors[node]
            if node.preterminal:
                anchor = node.index
            else:
                exposed = [a for child in node.children if (a := inspect(child)) is not None]
                anchor = exposed[0] if len(exposed) == 1 else None
                if len(exposed) != 1:
                    self.error = 'A binary projection needs exactly one direct lexical anchor'
                base = self.base_label(node.label)
                if base is None:
                    self.error = 'Invalid dependency projection or temporary-node label'
                if any(child.temporary and child.label[:-1] != base for child in node.children):
                    self.error = 'A temporary node must retain its parent relation'
            if node.head != anchor:
                self.error = 'The binary head must be the exposed lexical anchor'
            result = anchor if node.preterminal or node.temporary else None
            self.anchors[node] = result
            return result

        self.available = frozenset(a for node in self.frontier if (a := inspect(node)) is not None)
        self.remaining_anchors = len(self.available) + self.unread
        self.root_anchors = frozenset(self.anchors[n] for n in self.frontier
                                     if n.preterminal or n.label == 'D_root:')
        self.remaining_root_anchors = len(self.root_anchors) + self.unread

    @staticmethod
    def base_label(label):
        if label == SR_ROOT:
            return ROOT_CHAIN[-1]
        base = label[:-1] if label.endswith(':') else label
        if '@' in base or ':' in base:
            return None
        try:
            return base if relation_value(base) else None
        except ValueError:
            return None

    def label_reason(self, label, final, anchor):
        base = self.base_label(label)
        if base is None:
            return 'A projection needs a dependency-relation label'
        if final:
            return None if label == SR_ROOT else 'Only ROOT@D_root may finish'
        if label == SR_ROOT or (base == 'D_root' and not label.endswith(':')):
            return 'The root relation is reserved for the full sentence'
        if base != 'D_root' and self.remaining_root_anchors - (anchor in self.root_anchors) < 1:
            return 'A non-root projection would consume the last available anchor'
        return None

    def binary_reason(self, action, state):
        if not state.legal(action):
            return 'Native transition is illegal'
        left, right = state.s[-1], state.d[-1]
        anchors = [self.anchors[n] for n in (left, right) if self.anchors[n] is not None]
        if len(anchors) != 1:
            return 'A binary reduction needs exactly one direct lexical anchor'
        head = left.head if action.kind == 'LEFT' else right.head
        if head != anchors[0]:
            return 'Head direction must select the exposed lexical anchor'
        final = state.position == len(state.words) and len(state.s) == len(state.d) == 1
        reason = self.label_reason(action.label, final, anchors[0])
        if reason is not None:
            return reason
        base = self.base_label(action.label)
        if any(n.temporary and n.label[:-1] != base for n in (left, right)):
            return 'A temporary node must retain its parent relation'
        if action.label.endswith(':'):
            others = state.s[:-1] + state.d[:-1]
            if base == 'D_root' and any(n.label == 'D_root:' for n in others):
                return 'Only one temporary root group may be pending'
            if base == 'D_root' and not self.unread and any(
                    self.anchors[n] is not None for n in others):
                return 'Close all other exposed anchors before the final root group'
            completed_partner = any(not n.preterminal and not n.temporary
                                    for n in others)
            roots_after = self.remaining_root_anchors - (
                base != 'D_root' and anchors[0] in self.root_anchors)
            future_partner = self.unread and (base == 'D_root' or roots_after >= 2)
            if not completed_partner and not future_partner:
                return 'A temporary node needs another completed dependent or usable unread token'
        return None

    def reduction_actions(self, example):
        if self.transitions is not None:
            return [a for a in self.transitions if a.kind in ('LEFT', 'RIGHT')]
        # Diagnostics without an inventory assume the full relation vocabulary.
        # Neural decoding always supplies the actual learned action inventory.
        bases = {'D_dep', 'D_root'} | {n.label[:-1] for n in self.frontier if n.temporary}
        labels = {SR_ROOT} | (bases - {'D_root'}) | {b + ':' for b in bases}
        return [type(example)(kind, label) for kind in ('LEFT', 'RIGHT') for label in sorted(labels)]

    def reason(self, action):
        if action is None or not self.state.legal(action):
            return 'Native transition is illegal'
        if self.error:
            return self.error
        if self.remaining_anchors < 1:
            return 'No anchor remains for the sentence root'
        if action.kind == 'SHIFT':
            if self.unread == 1 and self.remaining_root_anchors == 1 and any(
                    n.temporary and n.label != 'D_root:' for n in self.frontier):
                return 'Close pending non-root temporary nodes before shifting the last root anchor'
            return None
        if action.kind == 'UNARY':
            if not self.state.d[-1].preterminal:
                return 'UNARY must close a raw terminal, not an already built projection'
            if action.label.endswith(':'):
                return 'UNARY cannot introduce a temporary binary node'
            final = not self.state.s and len(self.state.d) == 1 and not self.unread
            return self.label_reason(action.label, final, self.state.d[-1].index)
        if action.kind in ('LEFT', 'RIGHT'):
            return self.binary_reason(action, self.state)
        if action.kind == 'GAP':
            probe = self.state
            reductions = self.reduction_actions(action)
            while probe.legal(action):
                probe = probe.apply(action)
                if any(self.binary_reason(a, probe) is None for a in reductions):
                    return None
            return 'GAP would leave no inventory-supported dependency-valid reduction'
        return 'Action outside the constrained dependency inventory'

    def mask(self, actions):
        return [self.reason(action) is None for action in actions]
