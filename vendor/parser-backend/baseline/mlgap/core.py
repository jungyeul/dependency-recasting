"""CCC2019 eager ML-GAP for the three selected corpora; no heads or binary gold."""
from collections import Counter
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class Node:
    label: str
    children: tuple = ()
    index: int = -1
    word: str = ''

    @property
    def preterminal(self):
        return self.index >= 0

    @property
    def leaves(self):
        if self.preterminal:
            return (self.index,)
        return tuple(sorted(i for c in self.children for i in c.leaves))

    def nodes(self):
        yield self
        for child in self.children:
            yield from child.nodes()

    def bracket(self):
        if self.preterminal:
            escaped = self.word.replace('(', '#LRB#').replace(')', '#RRB#')
            return f'({self.label} {self.index}={escaped})'
        return '(' + self.label + ' ' + ' '.join(c.bracket() for c in self.children) + ')'

def read_tree(line):
    """Read one zero-indexed discontinuous bracket tree, preserving words/POS."""
    tokens = re.findall(r'\(|\)|[^\s()]+', line)
    cursor = 0

    def read():
        nonlocal cursor
        if cursor + 2 >= len(tokens) or tokens[cursor] != '(':
            raise ValueError('Expected a labeled nonempty tree')
        label = tokens[cursor + 1]
        cursor += 2
        if tokens[cursor] == '(':
            children = []
            while cursor < len(tokens) and tokens[cursor] == '(':
                children.append(read())
            node = Node(label, tuple(sorted(children, key=lambda c: min(c.leaves))))
        else:
            leaf = tokens[cursor]
            cursor += 1
            if '=' not in leaf:
                raise ValueError('Leaves must use index=word notation')
            index, word = leaf.split('=', 1)
            node = Node(label, index=int(index),
                        word=word.replace('#LRB#', '(').replace('#RRB#', ')'))
        if cursor >= len(tokens) or tokens[cursor] != ')':
            raise ValueError('Unbalanced tree brackets')
        cursor += 1
        return node

    if not tokens:
        raise ValueError('Empty tree')
    tree = read()
    if cursor != len(tokens):
        raise ValueError('Unexpected material after the tree')
    if sorted(tree.leaves) != list(range(len(tree.leaves))):
        raise ValueError('Each surface token index must occur exactly once, from zero')
    if tree.preterminal:
        raise ValueError('A constituent root above POS/word terminals is required')
    return tree

def signature(tree):
    return Counter((n.label, n.leaves) for n in tree.nodes() if not n.preterminal)

def root_label(tree):
    """Return the tuple of labels along the nonterminal root unary chain."""
    if tree.preterminal:
        raise ValueError('The root must be a nonterminal')
    labels = [tree.label]
    current = tree
    while len(current.children) == 1 and not current.children[0].preterminal:
        current = current.children[0]
        labels.append(current.label)
    return tuple(labels)

def gold_constituents(tree):
    """Map each original constituent yield to its full outer-to-inner chain."""
    records = {}

    def visit(node):
        if node.preterminal:
            return
        labels = [node.label]
        while len(node.children) == 1 and not node.children[0].preterminal:
            node = node.children[0]
            labels.append(node.label)
        span = frozenset(node.leaves)
        if span in records:
            raise ValueError('Repeated non-unary constituent yield')
        records[span] = tuple(labels)
        for child in node.children:
            visit(child)

    visit(tree)
    return records

@dataclass(frozen=True, order=True)
class Action:
    kind: str
    label: tuple = ()

    def __post_init__(self):
        # A string label is accepted as a convenience, but not split into chars.
        if isinstance(self.label, str):
            object.__setattr__(self, 'label', (self.label,))
        elif not isinstance(self.label, tuple):
            object.__setattr__(self, 'label', tuple(self.label))

SHIFT=Action('SHIFT')
MERGE=Action('MERGE')
GAP=Action('GAP')
NO_LABEL=Action('NO_LABEL')

@dataclass(frozen=True)
class State:
    words: tuple
    roots: frozenset
    s: tuple = ()
    d: tuple = ()
    position: int = 0
    phase: str = 'structural'
    constituents: tuple = ()
    last: Action = None
    steps: int = 0

    def finished(self):
        return self.phase == 'done'

    @property
    def final_frontier(self):
        return (self.position == len(self.words) and not self.s and len(self.d) == 1)

    def legal(self, action):
        if self.finished() or not isinstance(action, Action):
            return False
        if action.kind == 'SHIFT':
            return (not action.label and self.phase == 'structural'
                    and self.position < len(self.words))
        if action.kind == 'MERGE':
            return (not action.label and self.phase in ('structural', 'gap')
                    and bool(self.s) and bool(self.d))
        if action.kind == 'GAP':
            # Leave at least one S item to merge with the unchanged D top.
            return (not action.label and self.phase in ('structural', 'gap')
                    and len(self.s) > 1 and bool(self.d))
        if action.kind == 'NO_LABEL':
            return (not action.label and self.phase == 'label'
                    and bool(self.d) and not self.final_frontier)
        if action.kind == 'LABEL':
            if self.phase != 'label' or not self.d or not action.label:
                return False
            if not all(isinstance(label, str) and label for label in action.label):
                return False
            if self.final_frontier:
                return action.label in self.roots
            return action.label not in self.roots
        return False

    def apply(self, action, check=True):
        if check and not self.legal(action):
            raise ValueError(f'Illegal {action} in phase={self.phase}, position={self.position}, '
                             f'|S|={len(self.s)}, |D|={len(self.d)}')
        s, d, position = self.s, self.d, self.position
        constituents = self.constituents
        if action.kind == 'SHIFT':
            s, d = s + d, (frozenset((position,)),)
            position += 1
            phase = 'label'
        elif action.kind == 'MERGE':
            s, d = s[:-1] + d[:-1], (s[-1] | d[-1],)
            phase = 'label'
        elif action.kind == 'GAP':
            s, d = s[:-1], (s[-1],) + d
            phase = 'gap'
        elif action.kind == 'NO_LABEL':
            phase = 'structural'
        elif action.kind == 'LABEL':
            constituents += ((action.label, tuple(sorted(d[-1]))),)
            phase = 'done' if self.final_frontier else 'structural'
        else:
            raise ValueError(f'Unknown action {action}')
        return State(self.words, self.roots, s, d, position, phase,
                     constituents, action, self.steps + 1)

    def get_tree(self):
        """Reconstruct the original n-ary tree from the labeled yield sets."""
        if not self.finished():
            raise ValueError('A complete ML-GAP state is required')
        forest = {frozenset((word.index,)): word for word in self.words}
        for labels, indices in sorted(self.constituents, key=lambda pair: len(pair[1])):
            span = frozenset(indices)
            children = [(child_span, node) for child_span, node in forest.items()
                        if child_span <= span]
            if frozenset(i for child_span, _ in children for i in child_span) != span:
                raise ValueError('Constituent yields do not form a tree')
            children.sort(key=lambda pair: min(pair[0]))
            node_children = tuple(node for _, node in children)
            for label in reversed(labels):
                node = Node(label, node_children)
                node_children = (node,)
            for child_span, _ in children:
                del forest[child_span]
            forest[span] = node
        whole = frozenset(range(len(self.words)))
        if set(forest) != {whole}:
            raise ValueError('A complete root constituent is missing')
        result = forest[whole]
        if root_label(result) not in self.roots:
            raise ValueError('Invalid root label chain')
        return result

def initial_state(tree, roots=None):
    words = tuple(sorted((n for n in tree.nodes() if n.preterminal), key=lambda n: n.index))
    if not words or [n.index for n in words] != list(range(len(words))):
        raise ValueError('Provide a nonempty contiguous zero-indexed token sequence')
    if roots is None:
        roots = frozenset((root_label(tree),))
    else:
        roots = frozenset(tuple(label) if not isinstance(label, str) else (label,)
                          for label in roots)
    if not roots:
        raise ValueError('At least one root label chain is required')
    return State(words, roots)

def oracle(tree):
    """Return the deterministic eager ML-GAP gold sequence.

    Complete sibling yields merge as soon as they can be exposed. An unlabeled
    partial n-ary constituent keeps the same parent scope until all children
    have been accumulated. No lexical head or gold binarization is needed.
    """
    records = gold_constituents(tree)
    spans = tuple(records)
    whole = frozenset(tree.leaves)

    def parent_scope(span):
        parents = [candidate for candidate in spans if span < candidate]
        return min(parents, key=len) if parents else None

    state = initial_state(tree)
    actions = []
    while not state.finished():
        if state.phase == 'label':
            labels = records.get(state.d[-1])
            action = Action('LABEL', labels) if labels is not None else NO_LABEL
        else:
            partner = None
            if state.d:
                parent = parent_scope(state.d[-1])
                if parent is not None:
                    for depth, candidate in enumerate(reversed(state.s)):
                        if parent_scope(candidate) == parent:
                            partner = depth
                            break
            if partner == 0:
                action = MERGE
            elif partner is not None:
                action = GAP
            else:
                action = SHIFT
        state = state.apply(action)
        actions.append(action)
        if len(actions) > len(tree.leaves) ** 2 + 5 * len(tree.leaves):
            raise ValueError('Gold oracle did not terminate')
    if signature(state.get_tree()) != signature(tree):
        raise AssertionError('Gold reconstruction differs from original constituency')
    if state.d != (whole,):
        raise AssertionError('Incomplete terminal coverage')
    return tuple(actions)

def terminals(tree):
    return tuple(sorted((n for n in tree.nodes() if n.preterminal),key=lambda n:n.index))

def is_discontinuous(tree):
    return any(not n.preterminal and max(n.leaves)-min(n.leaves)+1!=len(n.leaves) for n in tree.nodes())

def format_action(action):
    return action.kind+("("+"→".join(action.label)+")" if action.label else "")

def format_items(items):
    return str([tuple(sorted(span)) for span in items])

TRACE_HEADERS=["Step","Action","S (bottom → top)","D (bottom → top)","Next phase"]

def round_trip(gold,keep_trace=False):
    actions=oracle(gold)
    words=tuple(Node(n.label,index=n.index,word=n.word) for n in terminals(gold))
    state=State(words,frozenset((root_label(gold),)))
    trace=[]
    for step,action in enumerate(actions,1):
        state=state.apply(action)
        if keep_trace:
            trace.append([step,format_action(action),format_items(state.s),format_items(state.d),state.phase])
    assert state.finished()
    rebuilt=state.get_tree()
    assert rebuilt.bracket()==gold.bracket() and signature(rebuilt)==signature(gold)
    assert [(n.index,n.word,n.label) for n in terminals(rebuilt)]==[(n.index,n.word,n.label) for n in terminals(gold)]
    counts=Counter(a.kind for a in actions);n=len(words)
    assert counts['SHIFT']==n and counts['MERGE']==n-1
    assert counts['LABEL']+counts['NO_LABEL']==2*n-1
    assert len(actions)==4*n-2+counts['GAP']
    return rebuilt,actions,trace

