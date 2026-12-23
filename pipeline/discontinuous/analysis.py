"""Audit saved parses and quantify non-projectivity and oracle workload.

This module performs no training, model selection, or decoding. A manifest
supplies the prepared cache and saved prediction directories for each parser.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import re

from pipeline.common import sha256, write_json
from pipeline.dependency import (Sentence, Token, conllu_blocks, is_descendant,
                                 is_projective, parse_conllu, validate_dependency_tree)
from pipeline.shared_data import aligned_rows, read_jsonl
from pipeline.discontinuous.data import recover

GROUPS = ('all', 'projective_sentence', 'nonprojective_sentence', 'nonprojective_arc')
METHODS = ('swap', 'compound-swap', 'sr-gap', 'ml-gap', 'set-based')


def gold_groups(sentence):
    """Use dominance projectivity, including the artificial-root convention.

    A gold arc h->d is non-projective iff a strictly intervening lexical
    position is not a descendant of h. The root 0 dominates every word.
    This is not a test of whether an arc crosses another drawn word arc.
    """
    validate_dependency_tree(sentence, require_single_root=True)
    heads = sentence.heads
    bad = frozenset(t.idx for t in sentence.tokens
                    if any(not is_descendant(i, t.head, heads)
                           for i in range(min(t.idx, t.head) + 1, max(t.idx, t.head))))
    assert bool(bad) == (not is_projective(sentence))
    all_words = frozenset(range(1, sentence.n + 1))
    return {'all': all_words,
            'projective_sentence': frozenset() if bad else all_words,
            'nonprojective_sentence': all_words if bad else frozenset(),
            'nonprojective_arc': bad}


def empty_counts():
    return dict(sentences=0, tokens=0, correct_heads=0, correct_labeled_arcs=0)


def percentages(counts):
    return {**counts,
            'UAS': 100 * counts['correct_heads'] / counts['tokens'] if counts['tokens'] else None,
            'LAS': 100 * counts['correct_labeled_arcs'] / counts['tokens'] if counts['tokens'] else None}


def attachment_counts(sentence, prediction, indices):
    """Failed sentences receive no credit, including on restricted gold subsets."""
    result = dict(sentences=int(bool(indices)), tokens=len(indices),
                  correct_heads=0, correct_labeled_arcs=0)
    if not prediction['valid']:
        if prediction.get('heads') is not None or prediction.get('deprels') is not None:
            raise ValueError('A failed prediction must have null heads and labels')
        return result
    heads, labels = prediction['heads'], prediction['deprels']
    if len(heads) != sentence.n or len(labels) != sentence.n:
        raise ValueError('Prediction length differs from the original sentence')
    actual = Sentence(tuple(Token(t.idx, t.form, int(h), label)
                            for t, h, label in zip(sentence.tokens, heads, labels, strict=True)))
    validate_dependency_tree(actual, require_single_root=True)
    if any((t.head == 0) != (t.deprel == 'root') for t in actual.tokens):
        raise ValueError('Predicted root label does not match the root head')
    for t, h, label in zip(sentence.tokens, heads, labels, strict=True):
        if t.idx not in indices:
            continue
        correct = t.head == h
        result['correct_heads'] += correct
        result['correct_labeled_arcs'] += correct and t.deprel.split(':')[0] == label.split(':')[0]
    return result


@dataclass
class IndexedNode:
    label: str
    children: tuple = ()
    index: int = -1
    word: str = ''

    @property
    def preterminal(self):
        return self.index >= 0

    @property
    def leaves(self):
        return (self.index,) if self.preterminal else tuple(i for c in self.children for i in c.leaves)

    def nodes(self):
        yield self
        for child in self.children:
            yield from child.nodes()


def read_projection(text):
    """Parse the saved indexed hierarchy without sorting or repairing children."""
    tokens = re.findall(r'\(|\)|[^\s()]+', text)
    position = 0

    def node():
        nonlocal position
        if position + 2 >= len(tokens) or tokens[position] != '(':
            raise ValueError('Invalid indexed projection')
        label = tokens[position + 1]
        position += 2
        if tokens[position] != '(':
            index, word = tokens[position].split('=', 1)
            position += 1
            result = IndexedNode(label, index=int(index),
                                 word=word.replace('#LRB#', '(').replace('#RRB#', ')'))
        else:
            children = []
            while position < len(tokens) and tokens[position] == '(':
                children.append(node())
            result = IndexedNode(label, tuple(children))
        if position >= len(tokens) or tokens[position] != ')':
            raise ValueError('Unbalanced indexed projection')
        position += 1
        return result

    result = node()
    if position != len(tokens):
        raise ValueError('Trailing material after indexed projection')
    for n in result.nodes():
        if not n.preterminal:
            minima = [min(c.leaves) for c in n.children]
            if minima != sorted(minima):
                raise ValueError('Projection children are not in canonical index order')
    return result


def audit_projection(text, sentence, tags, prediction):
    if text.startswith('# FAILED'):
        if prediction['valid']:
            raise ValueError('Valid dependency record has no saved completed projection')
        return 'incomplete', None
    try:
        tree = read_projection(text)
        restored = recover(tree, sentence, tags)
        if [t.head for t in restored.tokens] != prediction.get('heads') or [t.deprel for t in restored.tokens] != prediction.get('deprels'):
            raise ValueError('Independent inversion disagrees with saved dependency predictions')
    except (ValueError, IndexError) as error:
        if prediction['valid']:
            raise ValueError('Saved valid prediction failed independent inversion: ' + str(error)) from error
        return 'invalid_completed', str(error)
    if not prediction['valid']:
        raise ValueError('Saved failure unexpectedly passed independent inversion')
    return 'valid_completed', None


class References:
    def __init__(self):
        self.cache = {}

    def get(self, job):
        ready_path = Path(job['cache']) / 'READY.json'
        ready = json.loads(ready_path.read_text())
        info = ready['splits']['test']
        key = job['corpus']
        fingerprint = (info['gold_sha256'], info['pos_sha256'])
        if key not in self.cache:
            source, pos = Path(info['gold_source']), Path(info['pos_source'])
            if sha256(source) != fingerprint[0] or sha256(pos) != fingerprint[1]:
                raise ValueError('Gold or shared predicted POS fingerprint changed')
            sentences = parse_conllu(source.read_text())
            tags = [t for _, t in aligned_rows(list(conllu_blocks(source)), read_jsonl(pos))]
            groups = [gold_groups(s) for s in sentences]
            if len(sentences) != info['sentences'] or sum(s.n for s in sentences) != info['tokens']:
                raise ValueError('Reference counts differ from the prepared cache')
            if sum(bool(g['nonprojective_sentence']) for g in groups) != info['nonprojective']:
                raise ValueError('Projectivity classification differs from conversion audit')
            self.cache[key] = fingerprint, sentences, tags, groups
        old, sentences, tags, groups = self.cache[key]
        if old != fingerprint:
            raise ValueError('Controlled parser comparison has different gold/POS inputs')
        return sentences, tags, groups


def analyze_prediction(job, directory, refs):
    directory = Path(directory)
    report = json.loads((directory / 'result.json').read_text())
    if report['checkpoint_sha256'] != job['expected_checkpoint_sha256']:
        raise ValueError('Prediction uses a different selected model')
    if report['selected_epoch'] != job['selected_epoch'] or report['dependency_constraints'] != job['constraint_version']:
        raise ValueError('Prediction uses a different selected epoch or final constraint version')
    sentences, tags, groups = refs.get(job)
    predictions = read_jsonl(directory / 'test.predictions.jsonl')
    trees = (directory / 'test.mrg').read_text().splitlines()
    if len(predictions) != len(sentences) or len(trees) != len(sentences):
        raise ValueError('Saved prediction count differs from the full test split')
    totals = {g: empty_counts() for g in GROUPS}
    audit = Counter()
    failures = []
    for i, (sentence, pos, masks, record, text) in enumerate(zip(sentences, tags, groups, predictions, trees, strict=True)):
        sid = sentence.metadata.get('sent_id', str(i + 1))
        if str(record['id']) != str(sid):
            raise ValueError('Prediction/reference sentence IDs differ')
        category, explanation = audit_projection(text, sentence, pos, record)
        audit[category] += 1
        if not record['valid']:
            failures.append(dict(id=record['id'], tokens=sentence.n, category=category,
                                 error=record.get('error'), audit_error=explanation,
                                 gold_nonprojective=bool(masks['nonprojective_sentence'])))
        for group, indices in masks.items():
            counts = attachment_counts(sentence, record, indices)
            for k, v in counts.items():
                totals[group][k] += v
    primary = report['splits']['test']
    for k in ('tokens', 'correct_heads', 'correct_labeled_arcs'):
        if totals['all'][k] != primary[k]:
            raise ValueError(f'Subset re-evaluation does not reproduce primary {k}')
    if len(failures) != primary['malformed_sentences']:
        raise ValueError('Independent failure count differs from primary evaluation')
    for key in ('tokens', 'correct_heads', 'correct_labeled_arcs'):
        assert totals['all'][key] == totals['projective_sentence'][key] + totals['nonprojective_sentence'][key]
    return dict(id=job['id'], corpus=job['corpus'], method=job['method'],
                groups={g: percentages(v) for g, v in totals.items()},
                audit=dict(audit), failures=failures,
                beam_size=report['beam_size'], selected_epoch=report['selected_epoch'],
                checkpoint_sha256=report['checkpoint_sha256'],
                final_constraints=report['dependency_constraints'],
                selection_constraints=report.get('checkpoint_dependency_constraints'),
                decoder_source_sha256=report.get('decoder_source_sha256'),
                reused_unchanged_greedy=bool(report.get('reused_unchanged_greedy', False)))


def analyze_saved(manifest, output, search):
    refs, reports = References(), []
    field = 'beam_output' if search == 'beam4' else 'greedy_output'
    for job in manifest['jobs']:
        result = analyze_prediction(job, job[field], refs)
        assert result['beam_size'] == (4 if search == 'beam4' else 1)
        reports.append(result)
        print(search, job['id'], 'verified', flush=True)
    value = dict(search=search, corpora=manifest['corpora'], methods=list(METHODS), runs=reports,
                 nonprojective_arc_definition='An intervening token is not dominated by the gold head; root 0 dominates all tokens.',
                 includes_punctuation=True, subtype_normalization=True,
                 failure_scoring='Zero correct attachments for all selected gold tokens in a failed sentence.')
    write_json(Path(output) / (search + '-subsets.json'), value)
    return value


def oracle_actions(b, method, gold):
    from pipeline.discontinuous.data import DirectHeadRules
    core = b.core_for(method)
    if method in ('swap', 'compound-swap'):
        return core.oracle(core.prepare(gold, DirectHeadRules()), compound=method == 'compound-swap')
    return (core.round_trip(gold, rules=DirectHeadRules()) if method == 'sr-gap'
            else core.round_trip(gold))[1]


def summarize_workload(method, sentence, actions):
    count = Counter(a.kind for a in actions)
    n = sentence.n
    heads = set(t.head for t in sentence.tokens)
    u = sum(i not in heads for i in range(1, n + 1))
    r = count['SWAP'] + sum(a.count for a in actions if a.kind == 'COMPOUNDSWAP')
    b, g = count['COMPOUNDSWAP'], count['GAP']
    expected = {'swap': 2*n+u+1+2*r, 'compound-swap': 2*n+u+1+r+b,
                'sr-gap': 2*n+u-1+g, 'ml-gap': 4*n-2+g, 'set-based': 4*n-2}[method]
    if len(actions) != expected:
        raise ValueError(f'Observed {method} oracle length violates its exact action identity')
    return dict(words=n, leaf_words=u, actions=len(actions), returns=r, return_actions=b, gaps=g)


def analyze_workload(manifest, output):
    from pipeline.discontinuous.prepare import backend
    from pipeline.discontinuous.records import load_cache
    b, refs, reports = backend(Path(manifest['backend'])), References(), []
    for job in manifest['jobs']:
        rows = load_cache(Path(job['cache']) / 'test.pkl')
        sentences, _, _ = refs.get(job)
        records = [summarize_workload(job['method'], sentence, oracle_actions(b, job['method'], row.gold))
                   for row, sentence in zip(rows, sentences, strict=True)]
        totals = {k: sum(x[k] for x in records) for k in records[0]}
        inventory = load_cache(Path(job['cache']) / 'inventory.pkl')
        lengths = sorted(x['actions'] for x in records)
        result = dict(id=job['id'], corpus=job['corpus'], method=job['method'], sentences=len(records),
                      totals=totals, mean={k: v / len(records) for k, v in totals.items()},
                      p95_actions=lengths[ceil(.95 * len(lengths))-1], maximum_actions=max(lengths),
                      action_classes=len(inventory['actions']))
        reports.append(result)
        write_json(Path(output) / 'oracle-workload.json', dict(corpora=manifest['corpora'], runs=reports))
        print('workload', job['id'], 'verified', flush=True)
    by_id = {r['id']: r for r in reports}
    for c in manifest['corpora']:
        single, compound = by_id[c+'/swap'], by_id[c+'/compound-swap']
        assert single['totals']['returns'] == compound['totals']['returns']
        assert single['totals']['actions'] - compound['totals']['actions'] == single['totals']['returns'] - compound['totals']['return_actions']
    return reports


def verify_gold_prefixes(manifest, output, sample_size=1000, seed=1111):
    """Certify every audited prefix by replaying its fixed-inventory suffix.

    A complete legal oracle is itself a witness for each remaining suffix,
    so the audit need not rediscover those witnesses through completion search.
    """
    import random
    from pipeline.discontinuous.prepare import backend
    from pipeline.discontinuous.records import load_cache
    from pipeline.discontinuous.swap import SwapPolicy
    b = backend(Path(manifest['backend']))
    core = b.core_for('swap')
    reports = []
    for method in ('swap', 'compound-swap'):
        job = next(j for j in manifest['jobs'] if j['corpus'] == 'en_penn' and j['method'] == method)
        rows = load_cache(Path(job['cache']) / 'train.pkl')
        actions = load_cache(Path(job['cache']) / 'inventory.pkl')['actions']
        inventory = frozenset(actions)
        sample = random.Random(seed).sample(rows, min(sample_size, len(rows)))
        rejected, steps = [], 0
        for row in sample:
            words = tuple(core.Node(n.label, index=n.index, head=n.index, word=n.word)
                          for n in core.terminals(row.gold))
            state = core.State(words, frozenset(('ROOT',)))
            for action in row.actions:
                reason = ('Action absent from the fixed learned inventory' if action not in inventory
                          else SwapPolicy(state, actions, completion_checks=False).local_reason(action))
                steps += 1
                if reason:
                    rejected.append(dict(id=row.sid, step=state.steps, action=str(action), reason=reason))
                    break
                state = state.apply(action)
            if not rejected and (not state.finished() or core.restore(state.result).bracket() != row.gold.bracket()):
                raise ValueError('Gold oracle witness did not finish with its reference projection')
        reports.append(dict(method=method, sentences=len(sample), steps=steps,
                            rejected=rejected, sampling_seed=seed,
                            verification='complete fixed-inventory static-oracle witnesses'))
        if rejected:
            raise ValueError('The final decoding mask rejects a gold training action')
    write_json(Path(output) / 'gold-prefix-audit.json', reports)
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=('beam4', 'greedy', 'workload', 'verification', 'all'), default='all')
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    if a.stage in ('verification', 'all'):
        verify_gold_prefixes(manifest, a.output)
    if a.stage in ('beam4', 'all'):
        analyze_saved(manifest, a.output, 'beam4')
    if a.stage in ('workload', 'all'):
        analyze_workload(manifest, a.output)
    if a.stage in ('greedy', 'all'):
        analyze_saved(manifest, a.output, 'greedy')


if __name__ == '__main__':
    main()
