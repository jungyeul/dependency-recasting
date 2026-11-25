"""Dependency-label brackets with an ordered, immutable POS yield."""
from urllib.parse import unquote

from .data import Node, preterminals, read_tree, label_atom
from .path import UP_ARROW, DOWN_ARROW, strip_path_markers

FORMAT = 'deprel-only-pos-copy-v2'


def body(tree):
    if tree.label == 'ROOT':
        if len(tree.children) != 1:
            raise ValueError('Expected one dependency tree under the internal wrapper')
        tree = tree.children[0]
    if tree.label != 'root' or tree.preterminal():
        raise ValueError('The outer dependency label must be root')
    return tree


def linearize(tree, pos=None):
    """Serialize a dependency tree, optionally copying a supplied POS yield."""
    tree = body(tree)
    own_pos = [node.label for node in preterminals(tree)]
    tags = list(own_pos if pos is None else pos)
    if len(tags) != len(own_pos):
        raise ValueError('Source and target must have the same number of POS tags')
    tags = iter(tags)
    tokens = []

    def visit(node):
        if node.preterminal():
            tokens.append(next(tags))
            return
        if sum(child.preterminal() for child in node.children) != 1:
            raise ValueError('Each dependency projection must have one direct POS child')
        tokens.append('(' + node.label)
        for child in node.children:
            visit(child)
        tokens.append(')' + node.label)

    visit(tree)
    if any(not t or any(c.isspace() or c in '()' for c in t.lstrip('()')) for t in tokens):
        raise ValueError('Tree symbols must be single whitespace-delimited tokens')
    return tokens


def pos_yield(tokens):
    return [token for token in tokens if not token.startswith(('(', ')'))]


def restore(tokens, predicted_tree):
    """Restore words from the predicted tree in their original surface order."""
    source = linearize(predicted_tree)
    if skeleton(tokens) != skeleton(source):
        raise ValueError('An edited tree must preserve source bracketing and POS positions')
    for original, edited in zip(source, tokens, strict=True):
        if original.startswith('(') and relation_parts(original[1:])[1] != relation_parts(edited[1:])[1]:
            raise ValueError('An edited tree must preserve source PATH markers')
    points = list(preterminals(body(predicted_tree)))
    if pos_yield(tokens) != [node.label for node in points]:
        raise ValueError('An edited tree must copy every source POS tag once, in order')
    words = iter(node.children[0] for node in points)
    stack, result = [], None
    for token in tokens:
        if token.startswith('('):
            label = token[1:]
            if not label or label == 'ROOT' or (label == 'root') != (not stack and result is None):
                raise ValueError('Invalid dependency opening label')
            stack.append(Node(label, []))
        elif token.startswith(')'):
            if not stack or stack[-1].label != token[1:]:
                raise ValueError('Mismatched dependency closing label')
            node = stack.pop()
            if sum(child.preterminal() for child in node.children) != 1:
                raise ValueError('Each projection must have one direct POS child')
            if stack:
                stack[-1].children.append(node)
            elif result is None:
                result = node
            else:
                raise ValueError('Multiple dependency roots')
        else:
            if not stack:
                raise ValueError('POS outside a dependency projection')
            stack[-1].children.append(Node(token, [next(words)]))
    if stack or result is None:
        raise ValueError('Incomplete dependency tree')
    # Existing Stanza recovery expects an internal wrapper. It is absent from
    # both T5 source and target strings.
    return Node('ROOT', [result])

def relation_parts(label):
    decoded = unquote(label)
    return strip_path_markers(decoded), ''.join(c for c in decoded if c in (UP_ARROW, DOWN_ARROW))


def skeleton(tokens):
    return ['(' if t.startswith('(') else ')' if t.startswith(')') else t for t in tokens]


def projection_nodes(tree):
    """Map each surface word to its incoming dependency projection."""
    nodes = {}
    def visit(node):
        for child in node.children:
            if child.preterminal():
                nodes[len(nodes) + 1] = node
            else:
                visit(child)
    visit(body(tree))
    return nodes


def relabel(tree, labels):
    """Change base dependency labels and retain source PATH decorations."""
    result = read_tree(str(tree))
    nodes = projection_nodes(result)
    if set(nodes) != set(labels):
        raise ValueError('One dependency label is required for every source word')
    for index, node in nodes.items():
        old_base, markers = relation_parts(node.label)
        base = labels[index]
        if old_base == 'root':
            if base != 'root':
                raise ValueError('The source root label must stay fixed')
        elif base == 'root':
            raise ValueError('A non-root source projection cannot become root')
        node.label = label_atom(base) + markers
    return result


class TreeGrammar:
    """Keep source brackets, POS, root placement, and PATH markers fixed."""
    def __init__(self, relations, source, ua_only=False):
        self.relations = tuple(relations)
        self.source = tuple(source)
        self.pos = tuple(pos_yield(source))
        self.stack = []
        self.position = self.copied = 0
        self.complete = False
        self.ua_only = ua_only
        if not self.pos or self.source[0] != '(root' or self.source[-1] != ')root':
            raise ValueError('The source must have one outer root projection')
        if len(self.source) != 3 * len(self.pos):
            raise ValueError('The source needs one dependency projection per POS tag')

    def allowed(self):
        if self.complete:
            return ['</s>']
        expected = self.source[self.position]
        if expected.startswith('('):
            if self.position == 0:
                return ['(root']
            if self.ua_only and relation_parts(expected[1:])[0] != 'UA':
                return [expected]
            markers = relation_parts(expected[1:])[1]
            choices = ['(' + label for label in self.relations
                       if relation_parts(label)[0] != 'root' and relation_parts(label)[1] == markers
                       and (not self.ua_only or relation_parts(label)[0] not in ('UA', 'dummy'))]
            if not choices:
                raise ValueError('No relation preserves this source PATH marker pattern')
            return choices
        if expected.startswith(')'):
            return [')' + self.stack[-1]]
        return ['<copy-pos>']

    def advance(self, action):
        if action not in self.allowed():
            raise ValueError(f'Illegal label-only tree action {action}')
        if action == '</s>':
            return action
        expected = self.source[self.position]
        if action == '<copy-pos>':
            token = expected
            self.copied += 1
        elif action.startswith('('):
            self.stack.append(action[1:])
            token = action
        else:
            self.stack.pop()
            token = action
        self.position += 1
        self.complete = self.position == len(self.source)
        if self.complete and (self.stack or self.copied != len(self.pos)):
            raise ValueError('Source bracket or POS sequence was not preserved')
        return token
