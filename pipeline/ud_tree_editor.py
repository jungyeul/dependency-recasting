"""Train or prepare a T5 tree editor with paired labels and exact POS copying."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import statistics

from .common import SEEDS, check_config, describe, read_json, sha256, write_json
from .constraints import recover_without_fixing
from .data import attachment_scores, preterminals, read_tree
from .path import conllu_blocks, parse_conllu, rewrite_block
from .tree_linearization import FORMAT, linearize, pos_yield, restore, relabel, relation_parts, skeleton
from .pos_tags import UPOS, PredictedUPOS, replace_pos
from .data import label_atom


def emit(**record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def tree_lines(path):
    with path.open(encoding='utf-8') as stream:
        return [read_tree(line) for line in stream if line.strip()]


def load_split(beam, corpus, split, gold_file, tree_file, systems, seeds, pos_sequences=None,
               wrong_head_labels='keep'):
    gold = list(conllu_blocks(gold_file))
    templates = parse_conllu(gold_file.read_text(encoding='utf-8'))
    trees = tree_lines(tree_file)
    if not (len(gold) == len(templates) == len(trees)):
        raise ValueError(f'{split}: mismatched gold CoNLL-U and tree files')
    if pos_sequences is not None and len(pos_sequences) != len(trees):
        raise ValueError('UPOS cache and source sentence counts differ')
    groups = {}
    for system in systems:
        for seed in seeds:
            directory = (beam / corpus / f'{system}_constrained' if corpus else beam / system) / f'seed_{seed}'
            if not corpus:
                directory /= 'beam4'
            manifest = read_json(directory / 'run.json')
            if (manifest.get('status', 'complete') != 'complete' or manifest['checkpoint_condition'] != 'constrained'
                    or manifest['beam_width'] != 4):
                raise ValueError(f'Expected completed constrained beam-4 output at {directory}')
            rows = []
            with (directory / f'{split}.raw.jsonl').open(encoding='utf-8') as stream:
                for index, (line, template, gold_tree) in enumerate(zip(stream, templates, trees, strict=True), 1):
                    prediction = json.loads(line)
                    if prediction['sentence'] != index:
                        raise ValueError(f'{directory}: sentence alignment changed')
                    if prediction['tree'] is None:
                        continue
                    tree = read_tree(prediction['tree'])
                    if pos_sequences is not None:
                        replace_pos(tree, pos_sequences[index - 1])
                    initial, *_ = recover_without_fixing(tree, template)
                    source = linearize(tree)
                    tags = pos_yield(source)
                    labels = dict(initial.deprels)
                    for token in template.tokens:
                        if initial.heads[token.idx] == 0 or token.deprel == 'root':
                            continue
                        if wrong_head_labels == 'gold' or initial.heads[token.idx] == token.head:
                            labels[token.idx] = token.deprel
                    target = linearize(relabel(tree, labels))
                    if skeleton(source) != skeleton(target):
                        raise ValueError('A label-only target changed source bracketing')
                    if [p.children[0] for p in preterminals(tree)] != [p.children[0] for p in preterminals(gold_tree)]:
                        raise ValueError(f'{directory}: predicted and reference words differ at sentence {index}')
                    if pos_yield(target) != tags:
                        raise ValueError('Source and target POS sequences differ')
                    # Round-trip every pair through the same decoder used at evaluation.
                    restored = restore(target, tree)
                    recovered, *_ = recover_without_fixing(restored, template)
                    if recovered.heads != initial.heads or recovered.deprels != labels:
                        raise ValueError('A label-only target changed heads or its intended relations')
                    rows.append(dict(index=index, source=source, target=target, pos=tags,
                                     predicted_tree=str(tree), heads=initial.heads,
                                     relations=initial.deprels))
            metrics = read_json(directory / f'{split}.metrics.json')
            if len(rows) != metrics['completed_sentences']:
                raise ValueError(f'{directory}: completed prediction count differs')
            groups[f'{system}/seed_{seed}'] = (rows, metrics)
    return dict(groups=groups, gold=gold, templates=templates, total=sum(t.n for t in templates))


def vocabulary(train_tree_file, datasets, pos='xpos'):
    relations = {'root'}
    tags = set(UPOS) if pos == 'upos' else set()
    for tree in tree_lines(train_tree_file):
        for token in linearize(tree):
            if token.startswith('('):
                relations.add(token[1:])
            elif not token.startswith(')') and pos == 'xpos':
                tags.add(token)
    for data in datasets:
        for rows, _ in data['groups'].values():
            for row in rows:
                tags.update(row['pos'])
                for token in row['source']:
                    if token.startswith('('):
                        relations.add(token[1:])
    parts = [relation_parts(label) for label in relations]
    bases, markers = {base for base, _ in parts}, {mark for _, mark in parts}
    relations.update(label_atom(base) + mark for base in bases if base != 'root' for mark in markers)
    if pos == 'upos' and not tags <= UPOS:
        raise ValueError('An UPOS editor vocabulary contains XPOS tags')
    return sorted(relations), sorted(tags)


def prepare_files(output, datasets, relations, tags, pos='xpos', wrong_head_labels='keep'):
    for split, data in datasets.items():
        target = output / f'{split}.jsonl'
        temporary = target.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            for group, (rows, _) in data['groups'].items():
                for row in rows:
                    record = dict(group=group, sentence=row.get('local_index', row['index']), source=' '.join(row['source']),
                                  target=' '.join(row['target']), pos=row['pos'])
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        temporary.replace(target)
    write_json(output / 'PREPARED.json', dict(format=FORMAT, relations=relations, pos_tags=tags,
        pos_type=pos, editing='DEPREL only; source brackets, POS, root placement, and PATH markers fixed',
        wrong_head_labels=wrong_head_labels,
        counts={split: {name: len(rows) for name, (rows, _) in data['groups'].items()}
                for split, data in datasets.items()},
        coverage={split: dict(expected_pairs=sum(data.get('group_sentences', {}).get(name, len(data['gold']))
                                                 for name in data['groups']),
                              prepared_pairs=sum(len(rows) for rows, _ in data['groups'].values()),
                              missing_predictions=sum(data.get('group_sentences', {}).get(name, len(data['gold'])) - len(rows)
                                                      for name, (rows, _) in data['groups'].items()))
                  for split, data in datasets.items()},
        source='predicted paired-label dependency tree with bare POS tags',
        target='source tree structure with supervised DEPREL substitutions',
        word_restoration='original predicted-tree words in left-to-right order',
        copying='ordered source POS pointers with joint T5 generation/copy scoring'))


def encode_rows(tokenizer, data):
    for rows, _ in data['groups'].values():
        for row in rows:
            ids = [tokenizer.convert_tokens_to_ids(t) for t in row['source']]
            if tokenizer.unk_token_id in ids:
                raise ValueError('Unknown input tree symbol')
            row['input_ids'] = ids + [tokenizer.eos_token_id]
            row['copy_positions'] = [i for i, token in enumerate(row['source']) if not token.startswith(('(', ')'))]


def collate(tokenizer, model, examples):
    import torch
    inputs = tokenizer.pad({'input_ids': [r['input_ids'] for r, _ in examples]},
                            padding=True, return_tensors='pt')
    length = max(len(r['target']) + 1 for r, _ in examples)
    labels = torch.full((len(examples), length), -100, dtype=torch.long)
    decoder = torch.full_like(labels, tokenizer.pad_token_id)
    copied = torch.zeros_like(labels)
    positions = torch.zeros((len(examples), max(len(r['pos']) for r, _ in examples)), dtype=torch.long)
    for batch_id, (row, _) in enumerate(examples):
        count = 0
        for index, token in enumerate(row['target'] + ['</s>']):
            copied[batch_id, index] = count
            if token.startswith(('(', ')')) or token == '</s>':
                labels[batch_id, index] = model.action_index[token]
            else:
                if token != row['pos'][count]:
                    raise ValueError('A training target added, deleted, or changed a POS tag')
                labels[batch_id, index] = model.copy_index
                count += 1
            if index + 1 < length:
                decoder[batch_id, index + 1] = (tokenizer.eos_token_id if token == '</s>'
                                                else tokenizer.convert_tokens_to_ids(token))
        if count != len(row['pos']):
            raise ValueError('A training target omitted a POS tag')
        if row.get('ua_only'):
            for index, token in enumerate(row['source']):
                if not token.startswith(('(', ')')) or relation_parts(token[1:])[0] != 'UA':
                    labels[batch_id, index] = -100
            labels[batch_id, len(row['target']):] = -100
        copied[batch_id, len(row['target']) + 1:] = count
        positions[batch_id, :count] = torch.tensor(row['copy_positions'])
    return dict(inputs, labels=labels, decoder_input_ids=decoder, copied=copied,
                copy_positions=positions, lengths=torch.tensor([len(r['pos']) for r, _ in examples]),
                weights=torch.tensor([weight for _, weight in examples]))


def evaluate(model, data, device, batch_size, output=None):
    reports = {}
    for name, (rows, baseline) in data['groups'].items():
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]['source']))
        tokens = model.generate_trees([rows[i] for i in order], device, batch_size)
        generated = dict(zip(order, tokens, strict=True))
        refs, predicted, serialized = [], [], []
        counts = Counter()
        for index, row in enumerate(rows):
            template = data['templates'][row['index'] - 1]
            tree = restore(generated[index], read_tree(row['predicted_tree']))
            recovered, *_ = recover_without_fixing(tree, template)
            if recovered.heads != row['heads']:
                raise ValueError('Label-only post-editing changed a dependency head')
            block = data['gold'][row['index'] - 1]
            refs.append(block)
            predicted.append(rewrite_block(block, recovered.heads, recovered.deprels))
            counts['head_changes'] += sum(recovered.heads[i] != h for i, h in row['heads'].items())
            counts['relation_changes'] += sum(recovered.deprels[i] != label for i, label in row['relations'].items())
            counts['tree_copies'] += generated[index] == row['source']
            serialized.append(dict(sentence=row.get('local_index', row['index']), tree=str(tree), linearized=' '.join(generated[index])))
        coverage = sum(len(r['pos']) for r in rows) / data.get('group_totals', {}).get(name, data['total'])
        scores = attachment_scores(refs, predicted) if rows else dict(uas=0.0, las=0.0)
        report = dict(uas_before=baseline['uas'], las_before=baseline['las'],
                      uas_after=scores['uas'] * coverage, las_after=scores['las'] * coverage,
                      completed=len(rows), sentences=data.get('group_sentences', {}).get(name, len(data['gold'])), **counts)
        report.update(delta_uas_pp=report['uas_after'] - report['uas_before'],
                      delta_las_pp=report['las_after'] - report['las_before'])
        if abs(report['delta_uas_pp']) > 1e-6 or counts['head_changes']:
            raise ValueError('Label-only evaluation changed UAS or dependency heads')
        reports[name] = report
        if output is not None:
            folder = output / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'edited.conllu').write_text(''.join('\n'.join(b) + '\n\n' for b in predicted), encoding='utf-8')
            (folder / 'edited.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in serialized), encoding='utf-8')
            write_json(folder / 'scores.json', report)
    return reports


def aggregate(reports, systems, seeds):
    keys = ('uas_before', 'uas_after', 'las_before', 'las_after', 'delta_uas_pp', 'delta_las_pp')
    return {system: {key: describe([reports[f'{system}/seed_{seed}'][key] for seed in seeds]) for key in keys}
            for system in systems}


def train_editor(args, configuration, datasets, relations, tags, summary=None, evaluation=evaluate):
    if (args.output / 'STARTED.json').is_file():
        raise ValueError('An editor run already started. Preserve its artifacts before restarting.')
    from functools import partial
    import platform
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from transformers import (AutoTokenizer, T5ForConditionalGeneration, get_constant_schedule_with_warmup,
                              __version__ as transformers_version)
    from .pos_copy_t5 import POSCopyT5, add_tree_tokens

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    backbone = T5ForConditionalGeneration.from_pretrained(args.model)
    add_tree_tokens(tokenizer, backbone, relations, tags)
    ua_only = configuration.get('editing') == 'UA only'
    model = POSCopyT5(backbone, tokenizer, relations, ua_only=ua_only)
    for data in datasets.values():
        encode_rows(tokenizer, data)
    train = datasets['train']['groups']
    if ua_only:
        train = {name: ([row for row in rows if row.get('ua_ids') and row.get('supervised', True)], baseline)
                 for name, (rows, baseline) in train.items()}
        train = {name: value for name, value in train.items() if value[0]}
        if not train:
            raise ValueError('No UA-containing, root-compatible training examples')
    total = sum(len(rows) for rows, _ in train.values())
    language_groups = Counter(name.split('/')[0] for name in train)
    examples = []
    for name, (rows, _) in train.items():
        if not rows:
            raise ValueError(f'No completed held-out training predictions for {name}')
        weight = total / (len(train) * len(rows))
        if ua_only and configuration.get('equal_language_weight'):
            weight = total / (len(language_groups) * language_groups[name.split('/')[0]] * len(rows))
        examples.extend((row, weight) for row in rows)
    write_json(args.output / 'STARTED.json', dict(format=FORMAT, configuration=configuration,
        examples=total, pool={name: len(rows) for name, (rows, _) in train.items()},
        software=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers_version),
        copying='joint generation/copy scores; POS copied once in source order',
        checkpoint_selection='mean development LAS across the selected parser runs'))
    tokenizer.save_pretrained(args.output / 'tokenizer')
    device = torch.device(args.device)
    model.to(device)
    backbone.gradient_checkpointing_enable()
    bf16 = False
    if device.type == 'cuda':
        with torch.cuda.device(device):
            bf16 = torch.cuda.is_bf16_supported()
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                        collate_fn=partial(collate, tokenizer, model))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = get_constant_schedule_with_warmup(optimizer, (len(loader) + args.grad_accum - 1) // args.grad_accum)
    best, best_epoch = float('-inf'), 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels, weights = batch.pop('labels'), batch.pop('weights')
            group_size = min(args.grad_accum, len(loader) - index // args.grad_accum * args.grad_accum)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(**batch)
                losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
                loss = (losses.sum(dim=1) / labels.ne(-100).sum(dim=1) * weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite POS-copy editor loss')
            (loss / group_size).backward()
            loss_sum += loss.item()
            if (index + 1) % args.grad_accum == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        reports = evaluation(model, datasets['dev'], device, args.batch_size)
        score = statistics.mean(r['las_after'] for r in reports.values())
        if score > best:
            best, best_epoch = score, epoch
            model.save(args.output / 'best_model')
        record = dict(epoch=epoch, loss=loss_sum / len(loader), mean_dev_las=score,
                      best_epoch=best_epoch, dev=reports)
        history.append(record)
        write_json(args.output / 'history.json', history)
        emit(**record)
        if epoch - best_epoch >= args.patience:
            break
    del model, backbone, optimizer, scheduler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model = POSCopyT5.load(args.output / 'best_model', tokenizer).to(device)
    final = dict(format=FORMAT, pos_type=args.pos, editing='UA only' if ua_only else 'DEPREL only', best_epoch=best_epoch, epochs_completed=len(history))
    for split in ('dev', 'test'):
        scores = evaluation(model, datasets[split], device, args.batch_size, args.output / 'final' / split)
        final[split] = dict(runs=scores, summary=summary(scores) if summary else aggregate(scores, args.systems, args.seeds))
    write_json(args.output / 'COMPLETE.json', final)
    emit(event='complete', best_epoch=best_epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('heldout-beam', 'full-beam', 'train-trees', 'heldout-trees', 'dev-trees', 'test-trees',
                 'heldout-gold', 'dev-gold', 'test-gold', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--corpus', help='Dataset directory in the server beam output layout')
    parser.add_argument('--systems', nargs='+', choices=('td', 'bu'), default=['td', 'bu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--pos', choices=('xpos', 'upos'), default='xpos')
    parser.add_argument('--lang', help='Stanza language code, required for predicted UPOS')
    parser.add_argument('--resources', type=Path, default=Path(os.environ.get('STANZA_RESOURCES_DIR', Path.home() / 'stanza_resources')))
    parser.add_argument('--retag-package', default='default')
    parser.add_argument('--wrong-head-labels', choices=('keep', 'gold'), default='keep')
    parser.add_argument('--model', default='t5-base')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=1111)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.corpus and (Path(args.corpus).name != args.corpus or args.corpus in ('.', '..')):
        parser.error('--corpus must be one directory name')
    if len(set(args.systems)) != len(args.systems) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Systems and seeds must be distinct')
    if min(args.epochs, args.patience, args.batch_size, args.grad_accum) <= 0 or args.learning_rate <= 0:
        parser.error('Training settings must be positive')
    if args.pos == 'upos' and not args.lang:
        parser.error('--lang is required when --pos upos is selected')
    args.output.mkdir(parents=True, exist_ok=True)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                     if key != 'prepare_only'}
    configuration.update(format=FORMAT, inputs={str(p): sha256(p) for p in
        (args.train_trees, args.heldout_trees, args.dev_trees, args.test_trees,
         args.heldout_gold, args.dev_gold, args.test_gold)})
    check_config(args.output / 'tree-config.json', configuration)
    if (args.output / 'COMPLETE.json').is_file():
        return
    datasets = {}
    tagger = PredictedUPOS(args.lang, args.resources, args.retag_package, args.device) if args.pos == 'upos' else None
    try:
        for split in ('train', 'dev', 'test'):
            heldout = split == 'train'
            tree_file = args.heldout_trees if heldout else getattr(args, split + '_trees')
            sequences = tagger.tags(tree_file, args.output / 'upos' / (split + '.json')) if tagger else None
            datasets[split] = load_split(args.heldout_beam if heldout else args.full_beam, args.corpus,
                'test' if heldout else split, args.heldout_gold if heldout else getattr(args, split + '_gold'),
                tree_file, args.systems, args.seeds, sequences, args.wrong_head_labels)
    finally:
        if tagger:
            tagger.close()
    relations, tags = vocabulary(args.train_trees, datasets.values(), args.pos)
    prepare_files(args.output, datasets, relations, tags, args.pos, args.wrong_head_labels)
    emit(event='prepared_tree_pairs', format=FORMAT, pos_type=args.pos,
         examples={s: sum(len(r) for r, _ in d['groups'].values()) for s, d in datasets.items()})
    if args.prepare_only:
        return
    if (args.output / 'STARTED.json').is_file():
        raise ValueError('An editor run already started. Preserve its artifacts before restarting.')

    train_editor(args, configuration, datasets, relations, tags)

if __name__ == '__main__':
    main()
