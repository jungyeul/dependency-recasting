"""Lossless dependency projection and strict inverse, without projectivization."""
from collections import Counter
from dataclasses import replace
from urllib.parse import quote, unquote
from pipeline.dependency import Sentence, Token, validate_dependency_tree
from pipeline.lexical import normalized_word


def relation_label(label):
    return 'D_' + quote(label, safe='-_')


def relation_value(label):
    if not label.startswith('D_'):
        raise ValueError('Expected a dependency projection label: ' + label)
    return unquote(label[2:])


def tag_label(tag):
    return quote(tag, safe='-_:;,.!?$')


def project(sentence, predicted_tags, node_type):
    validate_dependency_tree(sentence, require_single_root=True)
    if len(predicted_tags) != sentence.n:
        raise ValueError('Predicted POS/token counts differ')
    dependents = {i: [] for i in range(sentence.n + 1)}
    for token in sentence.tokens:
        dependents[token.head].append(token.idx)
    def build(h):
        token = sentence.tokens[h - 1]
        terminal = node_type(tag_label(predicted_tags[h - 1]), index=h - 1,
                             word=normalized_word(token.form))
        if hasattr(terminal, 'head'):
            terminal.head = h - 1
        children = [terminal] + [build(d) for d in dependents[h]]
        children.sort(key=lambda c: min(c.leaves))
        return node_type(relation_label(token.deprel), tuple(children))
    return node_type('ROOT', (build(dependents[0][0]),))


class DirectHeadRules:
    """SR-GAP oracle heads are the supplied dependency anchors, never phrase rules."""
    def choose(self, node):
        if node.label == 'ROOT' and len(node.children) == 1:
            return 0
        heads = [i for i, child in enumerate(node.children) if child.preterminal]
        if len(heads) != 1:
            raise ValueError('A gold dependency projection needs one direct terminal')
        return heads[0]


def recover(tree, reference, predicted_tags=None):
    if tree is None:
        raise ValueError('Decoding did not produce a complete tree')
    if tree.label != 'ROOT' or len(tree.children) != 1 or tree.children[0].preterminal:
        raise ValueError('Expected one complete ROOT-wrapped dependency projection')
    terminals = sorted((n for n in tree.nodes() if n.preterminal), key=lambda n: n.index)
    if [n.index for n in terminals] != list(range(reference.n)):
        raise ValueError('Terminal indices were lost or duplicated')
    if [n.word for n in terminals] != [normalized_word(t.form) for t in reference.tokens]:
        raise ValueError('Terminal words changed')
    if predicted_tags is not None and [n.label for n in terminals] != [tag_label(t) for t in predicted_tags]:
        raise ValueError('The parser changed the supplied POS tags')
    heads, labels = {}, {}
    def anchor(node):
        direct = [c for c in node.children if c.preterminal]
        if len(direct) != 1:
            raise ValueError('A dependency projection does not have exactly one direct terminal')
        return direct[0].index + 1
    def visit(node, parent):
        h = anchor(node)
        if h in heads:
            raise ValueError('Duplicate dependency anchor')
        label = relation_value(node.label)
        if not label or (label == 'root') != (parent == 0):
            raise ValueError('The root relation is reserved for the sentence-root anchor')
        heads[h], labels[h] = parent, label
        for child in node.children:
            if not child.preterminal:
                visit(child, h)
    visit(tree.children[0], 0)
    if set(heads) != set(range(1, reference.n + 1)):
        raise ValueError('A terminal has no dependency projection')
    tokens = []
    for token in reference.tokens:
        fields = list(token.fields)
        if fields:
            fields[6:8] = [str(heads[token.idx]), labels[token.idx]]
        tokens.append(replace(token, head=heads[token.idx], deprel=labels[token.idx], fields=tuple(fields)))
    result = Sentence(tuple(tokens), dict(reference.metadata))
    validate_dependency_tree(result, require_single_root=True)
    return result


def discontinuous(tree):
    return any(max(n.leaves) - min(n.leaves) + 1 != len(n.leaves)
               for n in tree.nodes() if not n.preterminal)


def constituent_counts(gold, prediction):
    signature = lambda tree: Counter((n.label, n.leaves) for n in tree.nodes() if not n.preterminal)
    g = signature(gold)
    p = signature(prediction) if prediction is not None else Counter()
    return sum((g & p).values()), sum(g.values()), sum(p.values())
