"""Surface order targets, deterministic manual fixing, and PATH recovery.

These are data/evaluation adapters. The copied canonical TD/BU parsers and
their inference guards are used without modification. No learned UA labeler.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import unquote

from .path import (conllu_blocks, is_projective, parse_conllu, projectivize_path,
                   recover_path, rewrite_block, sentence_with_annotations, validate_dependency_tree)


@dataclass
class Node:
    label: str
    children: list

    def preterminal(self):
        return len(self.children) == 1 and isinstance(self.children[0], str)

    def __str__(self):
        return '(' + self.label + ' ' + ' '.join(map(str, self.children)) + ')'


def atom(text):
    # Match the ordinary PTB representation accepted by Stanza's reader.
    text = text.replace('(', '-LRB-').replace(')', '-RRB-')
    if text in ('*E*', '*T*', '*O*'):
        text = text.replace('*', '%2A')
    return ''.join('%%%04X' % ord(c) if c.isspace() else c for c in text)


def label_atom(text):
    # Stanza strips constituency function tags at -=#*. Protect dependency
    # relations/POS without altering the parser or its tree reader.
    return re.sub(r'[-=#*%]', lambda match: '%%%02X' % ord(match[0]), atom(text))


def read_tree(text):
    tokens = re.findall(r'\(|\)|[^\s()]+', text)
    position = 0

    def visit():
        nonlocal position
        if position >= len(tokens) or tokens[position] != '(':
            raise ValueError('Expected opening bracket')
        position += 1
        if position >= len(tokens) or tokens[position] in ('(', ')'):
            raise ValueError('Missing node label')
        label = tokens[position]
        position += 1
        children = []
        while position < len(tokens) and tokens[position] != ')':
            if tokens[position] == '(':
                children.append(visit())
            else:
                children.append(tokens[position])
                position += 1
        if position >= len(tokens) or not children:
            raise ValueError('Unclosed or empty tree')
        position += 1
        return Node(label, children)

    tree = visit()
    if position != len(tokens):
        raise ValueError('Trailing material after tree')
    return tree


def preterminals(tree):
    if tree.preterminal():
        yield tree
    else:
        for child in tree.children:
            if not isinstance(child, Node):
                raise ValueError('Bare word outside a POS node')
            yield from preterminals(child)


def to_surface_tree(sentence, pos='xpos'):
    validate_dependency_tree(sentence, require_single_root=True)
    if not is_projective(sentence):
        raise ValueError('Surface order targets require projective input')
    by_id = {t.idx: t for t in sentence.tokens}
    dependents = {i: [] for i in range(sentence.n + 1)}
    for token in sentence.tokens:
        dependents[token.head].append(token.idx)

    def visit(index):
        token = by_id[index]
        column = 4 if pos == 'xpos' else 3
        tag = token.fields[column]
        if tag == '_':
            tag = token.fields[3] if token.fields[3] != '_' else 'X'
        items = [(index, Node(label_atom(tag), [atom(token.form)]))]
        for dependent in dependents[index]:
            node, leftmost = visit(dependent)
            items.append((leftmost, node))
        items.sort(key=lambda pair: pair[0])
        return Node(label_atom(token.deprel), [node for _, node in items]), items[0][0]

    projection, _ = visit(dependents[0][0])
    tree = Node('ROOT', [projection])
    if [p.children[0] for p in preterminals(tree)] != [atom(t.form) for t in sentence.tokens]:
        raise ValueError('Conversion changed the terminal order')
    return tree


def prepare_split(source, target_dir, split, pos='xpos'):
    target_dir.mkdir(parents=True, exist_ok=True)
    trees, encoded_blocks = [], []
    stats = Counter()
    for number, lines in enumerate(conllu_blocks(source), 1):
        parsed = parse_conllu('\n'.join(lines) + '\n')
        if len(parsed) != 1:
            raise ValueError(f'{source}: expected one sentence in block {number}')
        original = parsed[0]
        validate_dependency_tree(original, require_single_root=True)
        result = projectivize_path(original)
        trees.append(str(to_surface_tree(result.encoded, pos)))
        encoded_blocks.append('\n'.join(rewrite_block(lines, result.encoded.heads, result.encoded.deprels)))
        recovered = recover_path(result.encoded).recovered
        stats.update(sentences=1, tokens=original.n,
                     nonprojective_sentences=int(not is_projective(original)),
                     lift_steps=len(result.lifts),
                     gold_roundtrip_head_errors=sum(original.heads[i] != recovered.heads[i] for i in original.heads),
                     gold_roundtrip_label_errors=sum(original.deprels[i] != recovered.deprels[i] for i in original.heads))
    if not trees:
        raise ValueError('Empty input split: ' + str(source))
    (target_dir / (split + '.mrg')).write_text('\n'.join(trees) + '\n', encoding='utf-8')
    (target_dir / (split + '.projective.conllu')).write_text('\n\n'.join(encoded_blocks) + '\n\n', encoding='utf-8')
    return dict(stats)


def projection(tree):
    if tree.label == 'ROOT' and len(tree.children) == 1 and isinstance(tree.children[0], Node) and not tree.children[0].preterminal():
        return tree.children[0]
    return tree


def load_manual_fixer():
    # Keep preparation/dry runs and constrained recovery independent of NLTK.
    try:
        from nltk.tree import Tree
        from .repair import check_illformed, fix_illformed
    except ModuleNotFoundError as error:
        raise RuntimeError('Original fix_illformed requires NLTK. Install with: '
                           'python -m pip install -r requirements.txt') from error
    return Tree, check_illformed, fix_illformed


def recover_tree(tree, template):
    """Apply the unchanged original fix_illformed, never gold arcs/POS."""
    pts = list(preterminals(tree))
    if [p.children[0] for p in pts] != [atom(t.form) for t in template.tokens]:
        raise ValueError('Predicted leaves do not match input sentence')
    current = projection(tree)
    violations = Counter()

    def inspect(node, top=False):
        if node.preterminal():
            return
        anchors = sum(child.preterminal() for child in node.children)
        violations['projections'] += 1
        violations['no_head'] += int(anchors == 0)
        violations['multiple_head'] += int(anchors > 1)
        violations['root_violation'] += int((node.label == 'root') != top)
        for child in node.children:
            if not child.preterminal():
                inspect(child)

    inspect(current, top=True)
    violations['root_violation'] += int(current.preterminal())
    valid = not any(violations[key] for key in ('no_head', 'multiple_head', 'root_violation'))
    if current.preterminal():
        current = Node('root', [current])

    Tree, check_illformed, fix_illformed = load_manual_fixer()

    def to_nltk(node):
        return Tree(node.label, [to_nltk(child) if isinstance(child, Node) else child
                                 for child in node.children])

    original = to_nltk(current)
    # Reserve the original fixer's placeholder without reinterpreting a
    # prediction whose relation label happens to be 'dummy'. The fixer only
    # branches on 'punct' and 'TOP', so this escape cannot alter its decisions.
    saved_dummy = '%64ummy'
    while any(node.label() == saved_dummy for node in original.subtrees()):
        saved_dummy = '%' + saved_dummy
    for node in original.subtrees():
        if node.label() == 'dummy':
            node.set_label(saved_dummy)
    expected = original.leaves()
    fixed = original
    if check_illformed(original):
        try:
            fixed = fix_illformed(original.copy(deep=True))
            if fixed.leaves() != expected or check_illformed(fixed):
                raise ValueError('Original fix_illformed changed the yield or left anchor violations')
        except (IndexError, ValueError) as error:
            from .repair import robust_fix
            fixed, _ = robust_fix(original)
            violations['manual_fallback_sentences'] += 1
            if fixed.leaves() != expected or check_illformed(fixed):
                raise ValueError('Manual repair fell back and did not preserve yield and headedness') from error

    def from_nltk(node, top=False):
        label = 'dummy' if node.label() == saved_dummy else 'UA' if node.label() == 'dummy' else node.label()
        if top:
            label = 'root'
        elif label == 'root' and not isinstance(node[0], str):
            label = 'UA'
        return Node(label, [from_nltk(child) if isinstance(child, Tree) else child for child in node])

    current = from_nltk(fixed, top=True)
    encoded = encode_repaired_tree(current, template)
    recovered = recover_path(encoded)
    return recovered.recovered, valid, violations, len(recovered.unresolved), str(Node('ROOT', [current]))


def encode_repaired_tree(tree, template):
    """Read repaired HEADs and DEPRELs before PATH restoration."""
    current = projection(tree)
    points = list(preterminals(current))
    if [p.children[0] for p in points] != [atom(t.form) for t in template.tokens]:
        raise ValueError('Repaired leaves do not match input sentence')
    # Assign IDs after repair, by surface position; repeated words stay distinct.
    indices = {id(point): token.idx for point, token in zip(points, template.tokens)}
    heads, labels = {}, {}

    def attach(node, governor):
        anchors = [child for child in node.children if child.preterminal()]
        if len(anchors) != 1:
            raise AssertionError('Manual fixing did not produce one anchor')
        head = indices[id(anchors[0])]
        heads[head], labels[head] = governor, 'root' if governor == 0 else unquote(node.label)
        for child in node.children:
            if not child.preterminal():
                attach(child, head)

    attach(current, 0)
    if set(heads) != set(range(1, template.n + 1)):
        raise AssertionError('Recovery lost or duplicated a terminal')
    encoded = sentence_with_annotations(template, heads, labels)
    validate_dependency_tree(encoded, require_single_root=True)
    return encoded


def evaluate_predictions(gold_file, predictions_file, output_dir, split, recovery_function=None,
                         allow_incomplete=False, discard_malformed=False):
    if discard_malformed and recovery_function is None:
        raise ValueError('Discarding malformed trees requires an explicit unrepaired recovery function')
    blocks = list(conllu_blocks(gold_file))
    originals = parse_conllu(Path(gold_file).read_text(encoding='utf-8'))
    lines = Path(predictions_file).read_text(encoding='utf-8').splitlines()
    if not allow_incomplete:
        if any(not line.strip() for line in lines):
            raise ValueError(f'{split}: unconstrained predictions contain an empty row')
    if len(lines) != len(originals):
        raise ValueError(f'Incomplete decoding: {len(lines)}/{len(originals)} trees. No sentence may be silently omitted.')
    outputs, normalized, completed_gold, failures = [], [], [], []
    malformed, failure_reasons = [], {}
    counts = Counter(manual_fallback_sentences=0)
    for number, (source, original, line) in enumerate(zip(blocks, originals, lines), 1):
        if not line.strip():
            failures.append(number)
            normalized.append('')
            continue
        recover = recovery_function or recover_tree
        try:
            recovered, valid, violations, unresolved, fixed = recover(read_tree(line), original)
        except Exception as error:
            if discard_malformed and isinstance(error, ValueError):
                failures.append(number)
                malformed.append(number)
                failure_reasons[str(number)] = str(error)
                normalized.append('')
                continue
            raise ValueError(f'{split} sentence {number}: dependency recovery failed: {error}') from error
        counts.update(violations)
        counts.update(sentences=1, tokens=original.n, valid_sentences=int(valid),
                      unresolved_path_tokens=unresolved,
                      ua_arcs=sum(label == 'UA' for label in recovered.deprels.values()))
        outputs.append('\n'.join(rewrite_block(source, recovered.heads, recovered.deprels)))
        completed_gold.append(source)
        normalized.append(fixed)
    output_dir.mkdir(parents=True, exist_ok=True)
    conllu = output_dir / (split + '.recovered.conllu')
    conllu.write_text('\n\n'.join(outputs) + ('\n\n' if outputs else ''), encoding='utf-8')
    (output_dir / (split + '.normalized.mrg')).write_text('\n'.join(normalized) + '\n', encoding='utf-8')
    total_tokens = sum(original.n for original in originals)
    coverage = counts['tokens'] / total_tokens
    scores = (attachment_scores(completed_gold, (block.splitlines() for block in outputs))
              if outputs else dict(uas=0.0, las=0.0))
    scores = {key: score * coverage for key, score in scores.items()}
    result = dict(counts, **scores,
                  sentences=len(blocks), tokens=total_tokens, ua_arcs=counts['ua_arcs'],
                  completed_sentences=len(outputs), failed_sentence_indices=failures,
                  valid_percent=100 * counts['valid_sentences'] / len(outputs) if outputs else None,
                  complete_percent=100 * len(outputs) / len(blocks),
                  ua_percent=100 * counts['ua_arcs'] / total_tokens,
                  punctuation='included; official CoNLL-2018 UAS/LAS on fixed basic-word segmentation', predictions=str(conllu))
    if discard_malformed:
        result.update(malformed_sentence_indices=malformed,
                      malformed_sentences=len(malformed), failure_reasons=failure_reasons,
                      failed_decode_sentences=len(failures) - len(malformed),
                      wellformed_percent=100 * counts['valid_sentences'] / len(blocks),
                      malformed_scoring='zero correct attachments for all tokens; full gold split denominator')
    (output_dir / (split + '.metrics.json')).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def basic_view(sentence_blocks):
    # Score fixed integer-ID word segmentation while preserving all rows on disk.
    return '\n\n'.join('\n'.join(line for line in block
        if line.startswith('#') or line.split('\t', 1)[0].isdigit()) for block in sentence_blocks) + '\n\n'


def attachment_scores(gold, predictions):
    from .conll18_ud_eval import evaluate, load_conllu
    with StringIO(basic_view(gold)) as gold_stream, StringIO(basic_view(predictions)) as prediction_stream:
        scores = evaluate(load_conllu(gold_stream), load_conllu(prediction_stream))
    return dict(uas=100 * scores['UAS'].f1, las=100 * scores['LAS'].f1)
