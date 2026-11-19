"""Dependency-label brackets with an ordered, immutable POS yield."""
from .data import Node, preterminals

FORMAT = 'deprel-brackets-pos-copy-v1'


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


class TreeGrammar:
    """Generate labeled brackets and copy the next source POS exactly once."""

    def __init__(self, relations, pos):
        self.relations = tuple(relations)
        self.pos = tuple(pos)
        self.stack = []
        self.opened = 0
        self.copied = 0
        self.complete = False

    def allowed(self):
        if self.complete:
            return ['</s>']
        if not self.stack:
            return ['(root']
        choices = []
        if self.opened < len(self.pos):
            choices.extend('(' + label for label in self.relations if label != 'root')
        label, has_pos = self.stack[-1]
        if not has_pos:
            choices.append('<copy-pos>')
        elif len(self.stack) > 1 or self.copied == len(self.pos):
            choices.append(')' + label)
        return choices

    def advance(self, action):
        if action not in self.allowed():
            raise ValueError(f'Illegal tree action {action}')
        if action == '</s>':
            return action
        if action == '<copy-pos>':
            token = self.pos[self.copied]
            self.copied += 1
            self.stack[-1][1] = True
            return token
        if action.startswith('('):
            self.stack.append([action[1:], False])
            self.opened += 1
        else:
            self.stack.pop()
            self.complete = not self.stack
        return action
