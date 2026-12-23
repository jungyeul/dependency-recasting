"""CC2019 set-based constituency transitions and deterministic static oracle.

Coavoux and Cohen (NAACL 2019), Table 1 and section 2.2.1:
https://aclanthology.org/N19-1018/

Memory is an unordered frozenset of disjoint token-index sets. SHIFT and
COMBINE alternate with LABEL or NO_LABEL. There is no stack, SWAP, GAP, head
annotation, or explicit gold binarization. The eager static oracle prefers the
most recently stored eligible item, identified by its largest right index.

The immutable tree reader, unary-chain records and yield-based reconstruction
reuse the conventions of this project's ML-GAP tutorial. Unary chains are one
tuple-valued LABEL action, rather than the author's joined-label spelling;
they are expanded losslessly during reconstruction. This module implements
the static oracle only, not the paper's dynamic oracle or statistical model.

Replay uses freshly constructed surface words/POS and immutable action records.
It never receives the gold tree's children or its parent relationships.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re


@dataclass(frozen=True)
class Node:
    label: str
    children: tuple = ()
    index: int = -1
    word: str = ""

    @property
    def preterminal(self):
        return self.index >= 0

    @property
    def leaves(self):
        if self.preterminal:
            return (self.index,)
        return tuple(sorted(i for child in self.children for i in child.leaves))

    def nodes(self):
        yield self
        for child in self.children:
            yield from child.nodes()

    def bracket(self):
        if self.preterminal:
            escaped = self.word.replace("(", "#LRB#").replace(")", "#RRB#")
            return f"({self.label} {self.index}={escaped})"
        return "(" + self.label + " " + " ".join(c.bracket() for c in self.children) + ")"


def read_tree(line):
    """Read the prepared zero-indexed discontinuous bracket tree format."""
    tokens = re.findall(r"\(|\)|[^\s()]+", line)
    cursor = 0

    def read():
        nonlocal cursor
        if cursor + 2 >= len(tokens) or tokens[cursor] != "(":
            raise ValueError("Expected a labelled nonempty tree")
        label = tokens[cursor + 1]
        cursor += 2
        if tokens[cursor] == "(":
            children = []
            while cursor < len(tokens) and tokens[cursor] == "(":
                children.append(read())
            node = Node(label, tuple(sorted(children, key=lambda c: min(c.leaves))))
        else:
            leaf = tokens[cursor]
            cursor += 1
            if "=" not in leaf:
                raise ValueError("Leaves must use index=word notation")
            index, word = leaf.split("=", 1)
            node = Node(label, index=int(index),
                        word=word.replace("#LRB#", "(").replace("#RRB#", ")"))
        if cursor >= len(tokens) or tokens[cursor] != ")":
            raise ValueError("Unbalanced tree brackets")
        cursor += 1
        return node

    if not tokens:
        raise ValueError("Empty tree")
    tree = read()
    if cursor != len(tokens):
        raise ValueError("Unexpected material after the tree")
    if sorted(tree.leaves) != list(range(len(tree.leaves))):
        raise ValueError("Surface indexes must occur exactly once, from zero")
    if tree.preterminal:
        raise ValueError("A nonterminal root above POS/word terminals is required")
    return tree


def signature(tree):
    """Preserve label/yield multiplicity, including repeated unary labels."""
    return Counter((node.label, node.leaves) for node in tree.nodes()
                   if not node.preterminal)


def terminals(tree):
    return tuple(sorted((node for node in tree.nodes() if node.preterminal),
                        key=lambda node: node.index))


def is_discontinuous(tree):
    return any(not node.preterminal
               and max(node.leaves) - min(node.leaves) + 1 != len(node.leaves)
               for node in tree.nodes())


def root_label(tree):
    """Outer-to-inner labels for the root's collapsed unary chain."""
    if tree.preterminal:
        raise ValueError("The root must be a nonterminal")
    labels = [tree.label]
    node = tree
    while len(node.children) == 1 and not node.children[0].preterminal:
        node = node.children[0]
        labels.append(node.label)
    return tuple(labels)


def gold_constituents(tree):
    """Map each gold yield to its complete outer-to-inner unary label chain."""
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
            raise ValueError("Repeated non-unary constituent yield")
        records[span] = tuple(labels)
        for child in node.children:
            visit(child)

    visit(tree)
    return records


@dataclass(frozen=True)
class Action:
    kind: str
    label: tuple = ()
    item: frozenset = frozenset()

    def __post_init__(self):
        if isinstance(self.label, str):
            object.__setattr__(self, "label", (self.label,))
        elif not isinstance(self.label, tuple):
            object.__setattr__(self, "label", tuple(self.label))
        if not isinstance(self.item, frozenset):
            object.__setattr__(self, "item", frozenset(self.item))


SHIFT = Action("SHIFT")
NO_LABEL = Action("NO_LABEL")


def format_span(span):
    return "{" + ",".join(map(str, sorted(span))) + "}"


def format_action(action):
    if action.kind == "COMBINE":
        return "COMBINE(" + format_span(action.item) + ")"
    if action.kind == "LABEL":
        return "LABEL(" + "→".join(action.label) + ")"
    return action.kind


def format_memory(memory):
    # Sorting is only for presentation and canonical tie-breaking, not a stack.
    return "{" + ", ".join(format_span(span) for span in sorted(memory,
                            key=lambda span: (max(span), tuple(sorted(span))))) + "}"


@dataclass(frozen=True)
class State:
    words: tuple
    roots: frozenset
    memory: frozenset = frozenset()
    focus: frozenset = frozenset()
    position: int = 0
    phase: str = "structural"
    constituents: tuple = ()
    steps: int = 0

    def finished(self):
        return self.phase == "done"

    @property
    def final_frontier(self):
        return (self.position == len(self.words) and not self.memory
                and self.focus == frozenset(range(len(self.words))))

    def valid_frontier(self):
        """The focus/memory partition all shifted tokens exactly once."""
        if not 0 <= self.position <= len(self.words):
            return False
        if self.phase not in ("structural", "label", "done"):
            return False
        if self.phase == "label" and self.steps % 2 != 1:
            return False
        if self.phase != "label" and self.steps % 2 != 0:
            return False
        if not self.position:
            return (not self.focus and not self.memory and not self.constituents
                    and self.phase == "structural" and self.steps == 0)
        if not self.focus or max(self.focus) != self.position - 1:
            return False
        seen = set(self.focus)
        for item in self.memory:
            if not item or not isinstance(item, frozenset) or seen.intersection(item):
                return False
            seen.update(item)
        if seen != set(range(self.position)):
            return False
        return self.phase != "done" or self.final_frontier

    def legal(self, action):
        if self.finished() or not isinstance(action, Action) or not self.valid_frontier():
            return False
        if action.kind == "SHIFT":
            return (self.phase == "structural" and not action.label and not action.item
                    and self.position < len(self.words))
        if action.kind == "COMBINE":
            return (self.phase == "structural" and not action.label and bool(self.focus)
                    and bool(action.item) and action.item in self.memory)
        if action.kind == "NO_LABEL":
            return (self.phase == "label" and not action.label and not action.item
                    and not self.final_frontier)
        if action.kind == "LABEL":
            if (self.phase != "label" or not self.focus or action.item or not action.label
                    or not all(isinstance(label, str) and label for label in action.label)):
                return False
            # Root-label inventory is supplied independently of gold structure.
            return not self.final_frontier or action.label in self.roots
        return False

    def apply(self, action):
        if not self.legal(action):
            raise ValueError(f"Illegal {action} in phase={self.phase}, "
                             f"position={self.position}, focus={self.focus}, "
                             f"memory={self.memory}")
        memory, focus, position = self.memory, self.focus, self.position
        constituents = self.constituents
        if action.kind == "SHIFT":
            if focus:
                memory = memory | frozenset((focus,))
            focus = frozenset((position,))
            position += 1
            phase = "label"
        elif action.kind == "COMBINE":
            memory = memory - frozenset((action.item,))
            focus = focus | action.item
            phase = "label"
        elif action.kind == "LABEL":
            constituents += ((action.label, tuple(sorted(focus))),)
            phase = "done" if self.final_frontier else "structural"
        else:  # NO_LABEL
            phase = "structural"
        result = State(self.words, self.roots, memory, focus, position, phase,
                       constituents, self.steps + 1)
        assert result.valid_frontier(), "Focus/memory partition invariant failed"
        return result

    def get_tree(self):
        """Recover the original n-ary tree from labelled yields and fresh tokens."""
        if not self.finished():
            raise ValueError("A complete set-based state is required")
        forest = {frozenset((word.index,)): word for word in self.words}
        for labels, indexes in sorted(self.constituents, key=lambda record: len(record[1])):
            span = frozenset(indexes)
            children = [(child_span, node) for child_span, node in forest.items()
                        if child_span <= span]
            covered = frozenset(i for child_span, _ in children for i in child_span)
            if covered != span:
                raise ValueError("Labelled yields do not form a constituency tree")
            children.sort(key=lambda child: min(child[0]))
            node_children = tuple(node for _, node in children)
            for label in reversed(labels):
                node = Node(label, node_children)
                node_children = (node,)
            for child_span, _ in children:
                del forest[child_span]
            forest[span] = node
        whole = frozenset(range(len(self.words)))
        if set(forest) != {whole}:
            raise ValueError("A complete root constituent is missing")
        tree = forest[whole]
        if root_label(tree) not in self.roots:
            raise ValueError("Invalid root label chain")
        return tree


def initial_state(tree, roots=None):
    words = terminals(tree)
    if not words or [node.index for node in words] != list(range(len(words))):
        raise ValueError("Provide nonempty consecutive zero-indexed words")
    if roots is None:
        roots = frozenset((root_label(tree),))
    else:
        roots = frozenset((label,) if isinstance(label, str) else tuple(label)
                          for label in roots)
    if not roots:
        raise ValueError("A root label inventory is required")
    return State(words, roots)


def oracle(tree):
    """Eager gold combinations, preferring the most recent eligible item.

    Complete sibling yields, or accumulated subsets of siblings, can be
    combined exactly when their nearest proper gold parent is the same.
    The author's insertion-chronology preference is equivalent to decreasing
    maximum token index, since an item's right index is its last SHIFT time.
    """
    records = gold_constituents(tree)
    spans = tuple(records)

    @lru_cache(None)
    def parent_scope(span):
        parents = [candidate for candidate in spans if span < candidate]
        return min(parents, key=len) if parents else None

    state = initial_state(tree)
    actions = []
    n = len(state.words)
    while not state.finished():
        if state.phase == "label":
            labels = records.get(state.focus)
            action = Action("LABEL", labels) if labels is not None else NO_LABEL
        else:
            scope = parent_scope(state.focus) if state.focus else None
            candidates = [item for item in state.memory
                          if scope is not None and parent_scope(item) == scope]
            if candidates:
                partner = max(candidates, key=max)
                action = Action("COMBINE", item=partner)
            else:
                action = SHIFT
        state = state.apply(action)
        actions.append(action)
        if len(actions) > 4 * n - 2:
            raise ValueError("Static oracle exceeded the fixed transition count")
    assert len(actions) == 4 * n - 2
    assert signature(state.get_tree()) == signature(tree)
    return tuple(actions)


TRACE_HEADERS = ["Step", "Action", "Memory (unordered)", "Focus",
                 "Unshifted words", "Next phase"]


def round_trip(gold, keep_trace=False):
    actions = oracle(gold)
    # These are newly allocated POS/word nodes, not any nodes from the gold tree.
    words = tuple(Node(node.label, index=node.index, word=node.word)
                  for node in terminals(gold))
    assert all(not node.children for node in words)
    state = State(words, frozenset((root_label(gold),)))
    trace = []
    for step, action in enumerate(actions, 1):
        assert state.legal(action), (step, action)
        state = state.apply(action)
        if keep_trace:
            trace.append([step, format_action(action), format_memory(state.memory),
                          format_span(state.focus),
                          " ".join(word.word for word in words[state.position:]),
                          state.phase])
    assert state.finished() and state.valid_frontier()
    rebuilt = state.get_tree()
    assert rebuilt.bracket() == gold.bracket(), "Original tree was not regenerated exactly"
    assert signature(rebuilt) == signature(gold), "Constituent label/yield mismatch"
    assert [(n.index, n.word, n.label) for n in terminals(rebuilt)] == [
        (n.index, n.word, n.label) for n in terminals(gold)], "Surface tokens/POS mismatch"
    counts = Counter(action.kind for action in actions)
    n = len(words)
    assert counts["SHIFT"] == n
    assert counts["COMBINE"] == n - 1
    assert counts["LABEL"] + counts["NO_LABEL"] == 2 * n - 1
    assert len(actions) == 4 * n - 2
    assert not counts["SWAP"] and not counts["GAP"]
    return rebuilt, actions, trace
