"""Train a multilingual UPOS label-only editor with equal language weight."""
import argparse
import json
from pathlib import Path
import statistics

from .common import check_config, read_json, sha256, write_json
from .data import label_atom
from .pos_tags import UPOS
from .tree_linearization import FORMAT, relation_parts
from .ud_tree_editor import (aggregate, emit, load_split, prepare_files, train_editor, vocabulary)


def merge_split(records, split, systems, seeds):
    merged = dict(groups={}, gold=[], templates=[], total=0, group_totals={}, group_sentences={})
    for record in records:
        name, editor = record['corpus'], Path(record['editor'])
        config = read_json(editor / 'tree-config.json')
        if config.get('pos') != 'upos' or config.get('format') != FORMAT:
            raise ValueError(f'{name}: expected a prepared UPOS label-only dataset')
        if config['systems'] != systems or config['seeds'] != seeds:
            raise ValueError('All generic inputs must use the same parser systems and seeds')
        heldout = split == 'train'
        trees = Path(config['heldout_trees'] if heldout else config[split + '_trees'])
        cache = read_json(editor / 'upos' / (split + '.json'))
        if (cache['configuration']['source'] != 'stanza-predicted-upos'
                or cache['configuration']['tree_sha256'] != sha256(trees)):
            raise ValueError(f'{name}: predicted UPOS cache differs from the source data')
        data = load_split(Path(config['heldout_beam'] if heldout else config['full_beam']),
            config.get('corpus'), 'test' if heldout else split,
            Path(config['heldout_gold'] if heldout else config[split + '_gold']), trees,
            systems, seeds, cache['tags'], config.get('wrong_head_labels', 'keep'))
        offset = len(merged['gold'])
        for group, (rows, metrics) in data['groups'].items():
            pooled = name + '/' + group
            merged['groups'][pooled] = (
                [dict(row, local_index=row['index'], index=offset + row['index']) for row in rows], metrics)
            merged['group_totals'][pooled] = data['total']
            merged['group_sentences'][pooled] = len(data['gold'])
        merged['gold'].extend(data['gold'])
        merged['templates'].extend(data['templates'])
        merged['total'] += data['total']
    return merged


def summarize(reports, corpora, systems, seeds):
    per_treebank = {
        name: aggregate({key[len(name) + 1:]: value for key, value in reports.items()
                         if key.startswith(name + '/')}, systems, seeds)
        for name in corpora}
    keys = ('uas_before', 'uas_after', 'las_before', 'las_after', 'delta_uas_pp', 'delta_las_pp')
    macro = {system: {key: statistics.mean(per_treebank[name][system][key]['mean'] for name in corpora)
                      for key in keys} for system in systems}
    return dict(per_treebank=per_treebank, macro=macro, macro_weighting='equal treebank weight')



def compare_editors(records, output):
    """Compare the generic and individual editors on identical test inputs."""
    generic = read_json(output / 'COMPLETE.json')
    if generic.get('format') != FORMAT or generic.get('pos_type') != 'upos':
        raise ValueError('Expected completed generic UPOS label-only results')
    rows, pending = [], []
    for record in records:
        name = record['corpus']
        path = Path(record['editor']) / 'COMPLETE.json'
        specific = read_json(path) if path.is_file() else None
        if specific and (specific.get('format') != FORMAT or specific.get('pos_type') != 'upos'):
            raise ValueError(name + ': incompatible language-specific editor')
        if not specific:
            pending.append(name)
        for system, general in generic['test']['summary']['per_treebank'][name].items():
            local = specific['test']['summary'][system] if specific else None
            if local and abs(local['las_before']['mean'] - general['las_before']['mean']) > 1e-6:
                raise ValueError('Generic and language-specific test baselines differ')
            rows.append(dict(corpus=name, system=system, uas=general['uas_before']['mean'],
                initial_las=general['las_before']['mean'],
                language_specific_las=local['las_after']['mean'] if local else None,
                generic_las=general['las_after']['mean'],
                generic_minus_language_specific=(general['las_after']['mean'] - local['las_after']['mean']) if local else None))
    write_json(output / 'comparison.json', dict(status='complete' if not pending else 'partial',
        format=FORMAT, pos='upos', language_weighting='equal', pending=pending, test=rows))
    columns = ['corpus', 'system', 'uas', 'initial_las', 'language_specific_las', 'generic_las',
               'generic_minus_language_specific']
    (output / 'comparison.tsv').write_text('\t'.join(columns) + '\n' +
        ''.join('\t'.join('' if row[key] is None else str(row[key]) for key in columns) + '\n' for row in rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', type=Path, required=True, help='JSON manifest listing corpus and editor directories')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='t5-base')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--systems', nargs='+', choices=('td', 'bu'), default=['td', 'bu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[1111])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=1111)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--compare-only', action='store_true', help='Refresh the individual-versus-generic comparison')
    args = parser.parse_args()
    args.pos = 'upos'
    records = read_json(args.datasets)['datasets']
    corpora = [record['corpus'] for record in records]
    if len(records) < 2 or len(set(corpora)) != len(corpora):
        parser.error('Select at least two distinct treebanks')
    if len(set(args.systems)) != len(args.systems) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Systems and seeds must be distinct')
    if min(args.epochs, args.patience, args.batch_size, args.grad_accum) <= 0 or args.learning_rate <= 0:
        parser.error('Training settings must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.compare_only:
        compare_editors(records, args.output)
        return
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                     if k != 'prepare_only'}
    configuration.update(format=FORMAT, corpora=corpora, language_weighting='equal',
        input_manifests={record['corpus']: sha256(Path(record['editor']) / 'tree-config.json') for record in records})
    check_config(args.output / 'tree-config.json', configuration)
    if (args.output / 'COMPLETE.json').is_file():
        compare_editors(records, args.output)
        return
    configs = [read_json(Path(record['editor']) / 'tree-config.json') for record in records]
    policies = {config.get('wrong_head_labels', 'keep') for config in configs}
    if len(policies) != 1:
        raise ValueError('Generic inputs must use the same wrong-head label policy')
    datasets = {split: merge_split(records, split, args.systems, args.seeds) for split in ('train', 'dev', 'test')}
    relations, tags = set(), set(UPOS)
    for config in configs:
        labels, _ = vocabulary(Path(config['train_trees']), [], 'upos')
        relations.update(labels)
    labels, _ = vocabulary(Path(configs[0]['train_trees']), datasets.values(), 'upos')
    relations.update(labels)
    parts = [relation_parts(label) for label in relations]
    relations.update(label_atom(base) + markers for base in {b for b, _ in parts} if base != 'root'
                     for markers in {m for _, m in parts})
    relations, tags = sorted(relations), sorted(tags)
    prepare_files(args.output, datasets, relations, tags, 'upos', next(iter(policies)))
    emit(event='prepared_generic_pairs', format=FORMAT, corpora=corpora, weighting='equal-language',
         examples={split: sum(len(rows) for rows, _ in data['groups'].values()) for split, data in datasets.items()})
    if args.prepare_only:
        return
    # Two parser groups per language: equal group weight gives equal language weight.
    train_editor(args, configuration, datasets, relations, tags,
                 summary=lambda reports: summarize(reports, corpora, args.systems, args.seeds))
    compare_editors(records, args.output)


if __name__ == '__main__':
    main()
