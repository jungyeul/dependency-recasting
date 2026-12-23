"""Maier-style strict-eager SWAP oracle and fresh-token tree replay.

This is a teaching implementation of the transition semantics and static
extraction in Maier (ACL 2015), not a reproduction of the trained parser.
It uses the same German/English head policy and reversible head-outward
binarization as the three-corpus GAP notebook. Unary nodes remain explicit.

S is stored bottom to top; B is stored front to back. SWAP moves S[-2] to B[0].
Only preterminals may be moved back. A normalized original-order guard requires
each moved terminal to precede the exposed top item. Empty-buffer swaps are
allowed: they are needed by the paper's own Figure 2 derivation. These guards
are stated explicitly because the paper's prose and the historical uparse
decoder do not agree completely with its oracle/example.

The gold oracle never supplies subtrees to replay. Replay receives fresh
word/POS nodes and the extracted actions. No model or external package is used.
"""

from collections import Counter
from dataclasses import dataclass, field
import re


@dataclass(eq=False)
class Node:
    label: str
    children: tuple = ()
    index: int = -1
    word: str = ""
    head: int = -1
    parent: object = field(default=None, repr=False)

    @property
    def preterminal(self):
        return self.index >= 0

    @property
    def leaves(self):
        if self.preterminal:
            return (self.index,)
        return tuple(sorted(i for child in self.children for i in child.leaves))

    @property
    def temporary(self):
        return not self.preterminal and self.label.endswith(":")

    def nodes(self):
        yield self
        for child in self.children:
            yield from child.nodes()

    def bracket(self):
        if self.preterminal:
            word = self.word.replace("(", "#LRB#").replace(")", "#RRB#")
            return f"({self.label} {self.index}={word})"
        return "(" + self.label + " " + " ".join(c.bracket() for c in self.children) + ")"


def read_tree(line):
    """Read prepared indexed/discontinuous bracket notation, preserving tokens."""
    tokens = re.findall(r"\(|\)|[^\s()]+", line)
    position = 0

    def read():
        nonlocal position
        assert tokens[position] == "("
        label = tokens[position + 1]
        position += 2
        if tokens[position] != "(":
            index, word = tokens[position].split("=", 1)
            position += 1
            index = int(index)
            node = Node(label, index=index, head=index,
                        word=word.replace("#LRB#", "(").replace("#RRB#", ")"))
        else:
            children = []
            while tokens[position] == "(":
                children.append(read())
            node = Node(label, tuple(sorted(children, key=lambda c: min(c.leaves))))
        assert tokens[position] == ")"
        position += 1
        return node

    root = read()
    assert position == len(tokens)
    assert root.leaves == tuple(range(len(root.leaves)))
    return root


"""Shared German/English rules for the two headed three-corpus notebooks.

German selection preserves the earlier CC2017 implementation. English selection
follows find_head in the authors' discbracket_to_ctbk.py: left/right prioritize
categories; leftdis/rightdis prioritize positions; fallback uses the first
ordinary left/right direction. LIKE aliases are expanded without relabelling
gold trees. Unary nodes inherit their only child's head, including PRT|ADVP.
No dependency-derived head information is used.
"""
from collections import Counter


class HeadRules:
    def __init__(self, text, profile='german'):
        if profile not in ('german','english'):
            raise ValueError('Head-rule profile must be german or english')
        self.profile = profile
        entries = {}
        for line in text.splitlines():
            fields = line.upper().split()
            if len(fields)<2 or fields[0].startswith('%'):
                continue
            entries.setdefault(fields[0],[]).append((fields[1],tuple(fields[2:])))
        if profile == 'german':
            entries.setdefault('PN',[]).append(('LEFT-TO-RIGHT',()))
        self.rules = {}
        def resolve(label, active=()):
            if label in active:
                raise ValueError('Cyclic head-rule alias: '+label)
            if label in self.rules:
                return self.rules[label]
            if label not in entries:
                raise ValueError('Unknown head-rule alias: '+label)
            rules = []
            for direction,cats in entries[label]:
                if direction == 'LIKE':
                    if len(cats)!=1:
                        raise ValueError('LIKE requires one category')
                    rules.extend(resolve(cats[0],active+(label,)))
                else:
                    expected = {'LEFT-TO-RIGHT','RIGHT-TO-LEFT'} if profile=='german' else {'LEFT','RIGHT','LEFTDIS','RIGHTDIS','LEFT-TO-RIGHT','RIGHT-TO-LEFT'}
                    if direction not in expected:
                        raise ValueError('Unsupported direction '+direction)
                    rules.append((direction,cats))
            self.rules[label] = tuple(rules)
            return self.rules[label]
        for label in entries:
            resolve(label)
        self.missing = Counter()
        self.unary_without_rule = Counter()

    def choose(self,node):
        return self.choose_labels(node.label,tuple(child.label for child in node.children))

    def choose_labels(self,label,children):
        if not children:
            raise ValueError('Head selection requires children')
        rules = self.rules.get(label,())
        if self.profile == 'english' and len(children)==1:
            if not rules:
                self.unary_without_rule[label] += 1
            return 0
        if not rules:
            self.missing[label] += 1
            if self.profile == 'english':
                raise ValueError('No English head rule for multi-child constituent '+label)
            return 0  # original CC2017 unknown-category fallback
        for direction,priority in rules:
            left = direction in ('LEFT','LEFT-TO-RIGHT','LEFTDIS')
            indices = range(len(children)) if left else range(len(children)-1,-1,-1)
            if direction in ('LEFTDIS','RIGHTDIS'):
                for i in indices:
                    if children[i] in priority:
                        return i
            else:
                for category in priority:
                    for i in indices:
                        if children[i] == category:
                            return i
        if self.profile == 'german':
            for direction,_ in rules:
                indices = range(len(children)) if direction=='LEFT-TO-RIGHT' else range(len(children)-1,-1,-1)
                for i in indices:
                    if not children[i].startswith('$'):
                        return i
            return 0 if rules[0][0]=='LEFT-TO-RIGHT' else len(children)-1
        for direction,_ in rules:
            if direction in ('LEFT','LEFT-TO-RIGHT'):
                return 0
            if direction in ('RIGHT','RIGHT-TO-LEFT'):
                return len(children)-1
        raise ValueError('English head rule has no matching category or fallback: '+label)



def prepare(tree, rules):
    """Head annotate and binarize; preserve every original unary node.

    Temporary ':' labels follow the existing CC2017 tutorial rather than the
    '@X' spelling in Maier 2015. This naming change is undone by restore().
    """
    if tree.preterminal:
        return Node(tree.label, index=tree.index, word=tree.word, head=tree.index)
    head_index = rules.choose(tree)
    children = [prepare(child, rules) for child in tree.children]
    head = children[head_index].head
    while len(children) > 2 and head_index > 0:
        pair = tuple(children[head_index - 1:head_index + 1])
        intermediate = Node(tree.label + ":", pair, head=head)
        for child in pair:
            child.parent = intermediate
        children[head_index - 1:head_index + 1] = [intermediate]
        head_index -= 1
    while len(children) > 2:
        pair = tuple(children[head_index:head_index + 2])
        intermediate = Node(tree.label + ":", pair, head=head)
        for child in pair:
            child.parent = intermediate
        children[head_index:head_index + 2] = [intermediate]
    result = Node(tree.label, tuple(children), head=head)
    for child in result.children:
        child.parent = result
    return result


def restore(tree):
    """Remove temporary binarization nodes and restore surface child order."""
    if tree.preterminal:
        return Node(tree.label, index=tree.index, word=tree.word, head=tree.head)
    children = []
    for child in tree.children:
        rebuilt = restore(child)
        if child.temporary:
            children.extend(rebuilt.children)
        else:
            children.append(rebuilt)
    return Node(tree.label, tuple(sorted(children, key=lambda c: min(c.leaves))), head=tree.head)


def signature(tree):
    return Counter((node.label, node.leaves) for node in tree.nodes() if not node.preterminal)


def terminals(tree):
    return tuple(sorted((n for n in tree.nodes() if n.preterminal), key=lambda n: n.index))


def is_discontinuous(tree):
    return any(not n.preterminal and max(n.leaves) - min(n.leaves) + 1 != len(n.leaves)
               for n in tree.nodes())


@dataclass(frozen=True)
class Action:
    kind: str
    label: str = ""
    count: int = 1


SHIFT = Action("SHIFT")
SWAP = Action("SWAP")
FINISH = Action("FINISH")
IDLE = Action("IDLE")


def format_action(action):
    if action.kind == "COMPOUNDSWAP":
        return f"COMPOUNDSWAP({action.count})"
    return action.kind + (f"({action.label})" if action.label else "")


@dataclass
class State:
    words: tuple
    roots: frozenset
    stack: tuple = ()
    buffer: tuple = None
    result: object = None
    steps: int = 0

    def __post_init__(self):
        if self.buffer is None:
            self.buffer = self.words

    def finished(self):
        return self.result is not None

    def legal(self, action):
        """Construction guards for oracle replay, without beam-search pruning.

        In particular, this tutorial places no learned-parser cap on unary
        depth and does not copy uparse's temporary-label search restrictions.
        """
        if action.kind == "IDLE":
            return self.finished()
        if self.finished():
            return False
        if action.kind == "SHIFT":
            return bool(self.buffer)
        if action.kind == "FINISH":
            return (not self.buffer and len(self.stack) == 1
                    and self.stack[0].label in self.roots)
        if action.kind == "UNARY":
            return bool(self.stack) and bool(action.label)
        if action.kind in ("BINARY-L", "BINARY-R"):
            return len(self.stack) >= 2 and bool(action.label)
        if action.kind in ("SWAP", "COMPOUNDSWAP"):
            count = 1 if action.kind == "SWAP" else action.count
            if count < 1 or len(self.stack) < count + 1:
                return False
            top_start = min(self.stack[-1].leaves)
            return all(node.preterminal and node.index < top_start
                       for node in self.stack[-count - 1:-1])
        return False

    def apply(self, action):
        if not self.legal(action):
            raise ValueError(f"Illegal {format_action(action)}; "
                             f"S={[n.leaves for n in self.stack]}, "
                             f"B={[n.leaves for n in self.buffer]}")
        stack, buffer, result = self.stack, self.buffer, self.result
        if action.kind == "SHIFT":
            stack, buffer = stack + (buffer[0],), buffer[1:]
        elif action.kind in ("SWAP", "COMPOUNDSWAP"):
            count = 1 if action.kind == "SWAP" else action.count
            block = stack[-count - 1:-1]
            stack = stack[:-count - 1] + (stack[-1],)
            buffer = block + buffer
        elif action.kind == "UNARY":
            top = stack[-1]
            stack = stack[:-1] + (Node(action.label, (top,), head=top.head),)
        elif action.kind in ("BINARY-L", "BINARY-R"):
            left, right = stack[-2:]
            head = left.head if action.kind == "BINARY-L" else right.head
            stack = stack[:-2] + (Node(action.label, (left, right), head=head),)
        elif action.kind == "FINISH":
            result, stack = stack[0], ()
        return State(self.words, self.roots, stack, buffer, result, self.steps + 1)


def oracle(tree, compound=False):
    """Extract strict eager bottom-up actions from a prepared binary gold tree.

    The gold postorder determines the next terminal to shift. Intervening
    terminals are shifted, then immediately returned to the buffer; they are
    never reduced or themselves used as gold subtrees. This is Maier 2015's
    strict eager oracle, expressed as finite postorder events instead of a
    potentially open-ended extraction loop.
    """
    buffer = list(terminals(tree))
    stack = []
    actions = []

    def visit(node):
        if node.preterminal:
            skipped = buffer.index(node)
            for _ in range(skipped + 1):
                stack.append(buffer.pop(0))
                actions.append(SHIFT)
            if skipped:
                if compound:
                    actions.append(Action("COMPOUNDSWAP", count=skipped))
                else:
                    actions.extend([SWAP] * skipped)
                block = stack[-skipped - 1:-1]
                del stack[-skipped - 1:-1]
                buffer[:0] = block
            assert stack[-1] is node
            return
        assert len(node.children) in (1, 2), "Prepare/binarize the gold tree first"
        for child in node.children:
            visit(child)
        if len(node.children) == 1:
            assert stack[-1] is node.children[0]
            actions.append(Action("UNARY", node.label))
            stack[-1] = node
        else:
            assert tuple(stack[-2:]) == node.children
            side = "L" if node.head == node.children[0].head else "R"
            assert node.head == node.children[0 if side == "L" else 1].head
            actions.append(Action("BINARY-" + side, node.label))
            stack[-2:] = [node]

    visit(tree)
    assert not buffer and stack == [tree]
    actions.append(FINISH)
    return tuple(actions)


TRACE_HEADERS = ["Step", "Action", "S (bottom → top)", "B (front → back)"]


def format_items(items):
    return "[" + ", ".join(n.label + "{" + ",".join(map(str, n.leaves)) + "}"
                            for n in items) + "]"


def round_trip(gold, keep_trace=False, compound=False, rules=None):
    if rules is None:
        rules = globals().get("HEAD_RULES")
    if rules is None:
        raise ValueError("Supply rules=HeadRules(text), or define HEAD_RULES in the notebook")
    prepared = prepare(gold, rules)
    actions = oracle(prepared, compound=compound)
    # Deliberately do not reuse gold or prepared nodes, their children or parents.
    words = tuple(Node(n.label, index=n.index, word=n.word, head=n.index)
                  for n in terminals(gold))
    assert all(n.parent is None and not n.children for n in words)
    state = State(words, frozenset((gold.label,)))
    trace = []
    for step, action in enumerate(actions, 1):
        state = state.apply(action)
        if keep_trace:
            trace.append([step, format_action(action), format_items(state.stack),
                          format_items(state.buffer)])
    assert state.finished() and not state.stack and not state.buffer
    assert signature(state.result) == signature(prepared), "Binarized structure mismatch"
    assert state.result.bracket() == prepared.bracket(), "Binarized tree mismatch"
    assert [(n.label, n.leaves, n.head) for n in state.result.nodes()] == [
        (n.label, n.leaves, n.head) for n in prepared.nodes()], "Lexical heads differ"
    rebuilt = restore(state.result)
    assert rebuilt.bracket() == gold.bracket(), "Original tree was not regenerated exactly"
    assert signature(rebuilt) == signature(gold)
    assert [(n.index, n.word, n.label) for n in terminals(rebuilt)] == [
        (n.index, n.word, n.label) for n in terminals(gold)]
    counts = Counter(a.kind for a in actions)
    returned = sum(a.count for a in actions if a.kind == "COMPOUNDSWAP") + counts["SWAP"]
    n = len(words)
    assert counts["SHIFT"] == n + returned
    assert counts["BINARY-L"] + counts["BINARY-R"] == n - 1
    assert counts["UNARY"] == sum(len(node.children) == 1 for node in prepared.nodes())
    assert counts["FINISH"] == 1 and counts["IDLE"] == 0
    assert len(actions) == 2 * n + counts["UNARY"] + returned + counts["SWAP"] + counts["COMPOUNDSWAP"]
    assert returned <= n * (n - 1) // 2
    return rebuilt, actions, trace
