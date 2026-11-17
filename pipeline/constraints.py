"""Train-derived label roles and strict dependency recovery without fixing."""
from collections import Counter
import json

from .data import atom, preterminals, read_tree
from .path import recover_path, sentence_with_annotations


def write_spec(train_file, output):
    relations, tags = set(), set()
    def visit(node):
        if node.preterminal():
            tags.add(node.label)
        else:
            if node.label != 'ROOT':
                relations.add(node.label)
            for child in node.children:
                visit(child)
    with train_file.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                visit(read_tree(line))
    if 'root' not in relations or not tags or relations & tags:
        raise ValueError('Invalid or overlapping relation/POS roles in training targets')
    spec = {'schema': 1, 'relation_labels': sorted(relations), 'source_pos_labels': sorted(tags),
            'wrapper': 'ROOT', 'sentence_relation': 'root',
            'anchor_unit': 'completed_POS_node', 'action_inventory': 'unchanged_train_derived',
            'supervision': 'static', 'loss': 'unchanged_unmasked_cross_entropy'}
    text = json.dumps(spec, indent=2, ensure_ascii=False) + '\n'
    if output.exists() and output.read_text(encoding='utf-8') != text:
        raise ValueError('Existing dependency constraint specification changed')
    output.write_text(text, encoding='utf-8')
    return spec


def recover_without_fixing(tree, template):
    """Use the supplied shared validator/recovery; invalid output is an error."""
    from urllib.parse import unquote
    from stanza.models.constituency.tree_reader import read_trees
    from stanza.models.constituency.dependency_common import recover_dependencies
    if tree.label != 'ROOT' or len(tree.children) != 1 or tree.children[0].preterminal():
        raise ValueError('Constrained output must have one ROOT wrapper and one root projection')
    points = list(preterminals(tree))
    if [point.children[0] for point in points] != [atom(token.form) for token in template.tokens]:
        raise ValueError('Constrained prediction changed the input terminal sequence')
    relations = set()
    def visit(node):
        if not node.preterminal():
            relations.add(node.label)
            for child in node.children:
                visit(child)
    current = tree.children[0]
    visit(current)
    native = read_trees(str(current), use_tqdm=False)[0]
    # Stanza decodes PTB -LRB-/-RRB- leaves to literal parentheses. The encoded
    # surface yield was checked above; validate using its native equivalent.
    tagged = [(point.children[0].label, point.label) for point in native.yield_preterminals()]
    arcs = recover_dependencies(native, tagged, relations)
    heads = {dependent: head for head, dependent, _ in arcs}
    labels = {dependent: unquote(label) for _, dependent, label in arcs}
    encoded = sentence_with_annotations(template, heads, labels)
    restored = recover_path(encoded)
    counts = Counter(projections=template.n, no_head=0, multiple_head=0, root_violation=0)
    return restored.recovered, True, counts, len(restored.unresolved), str(tree)
