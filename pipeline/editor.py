#!/usr/bin/env python3
"""Train one sequence-to-sequence relation editor on pooled constrained parses."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path
import random
import statistics

from .data import attachment_scores, read_tree
from .path import conllu_blocks, parse_conllu, rewrite_block
from .constraints import recover_without_fixing
from .t5 import add_vocabulary, collate, event, generate_labels
from .common import write_json, describe


KEEP = '<keep>'


class RelationConstraint:
    """At each step emit KEEP or one non-root relation, then EOS."""
    def __init__(self, label_ids, queries, eos_id, pad_id):
        self.queries, self.eos_id, self.pad_id = queries, eos_id, pad_id
        self.by_id = {value: label for label, value in label_ids.items()}
        self.nonroot_ids = [value for label, value in label_ids.items() if label != 'root']

    def __call__(self, batch_id, input_ids):
        return self.nonroot_ids if len(input_ids) <= len(self.queries[batch_id]) else [self.eos_id]

    def decode(self, batch_id, output):
        length = len(self.queries[batch_id])
        labels = output[1:length + 1]
        if (len(output) < length + 2 or output[0] != self.pad_id
                or output[length + 1] != self.eos_id or any(t != self.pad_id for t in output[length + 2:])
                or any(t not in self.nonroot_ids for t in labels)):
            raise ValueError('Malformed dependency-relation sequence')
        return [self.by_id[t] for t in labels]


def features(tree, heads, relations):
    position = 0

    def linearize(node):
        nonlocal position
        if node.preterminal():
            position += 1
            return f'COPY_{position} {node.label}'
        children = ' '.join(linearize(child) for child in node.children)
        return f'( {node.label} {children} )'

    queries = [{'id': i, 'head': h, 'relation': relations[i]} for i, h in sorted(heads.items()) if h]
    query_text = ' ; '.join(f"COPY_{q['id']} head COPY_{q['head']} relation {q['relation']}" for q in queries)
    return queries, f'revise dependency relations: {linearize(tree.children[0])} queries: {query_text}'


def load_split(beam, split, gold_path, inventory, systems, seeds, supervision=False):
    gold = list(conllu_blocks(gold_path))
    templates = parse_conllu(gold_path.read_text(encoding='utf-8'))
    if len(gold) != len(templates):
        raise ValueError(f'{split}: gold sentences and CoNLL-U blocks differ')
    total = sum(sentence.n for sentence in templates)
    groups = {}
    for system in systems:
        for seed in seeds:
            name = f'{system}/seed_{seed}'
            path = beam / system / f'seed_{seed}' / 'beam4'
            manifest = json.loads((path / 'run.json').read_text())
            if (manifest['checkpoint_condition'] != 'constrained'
                    or manifest['beam_width'] != 4):
                raise ValueError(f'{path}: expected beam-4 from an independent constrained checkpoint')
            rows = []
            with (path / f'{split}.raw.jsonl').open(encoding='utf-8') as stream:
                for i, (line, template) in enumerate(zip(stream, templates, strict=True), 1):
                    row = json.loads(line)
                    if row['sentence'] != i:
                        raise ValueError(f'{path} {split}: mismatched sentence {i}')
                    if row['tree'] is None:
                        continue
                    tree = read_tree(row['tree'])
                    prediction, *_ = recover_without_fixing(tree, template)
                    queries, source = features(tree, prediction.heads, prediction.deprels)
                    example = dict(index=i, original_corpus_row=i, source=source, queries=queries,
                                   heads=prediction.heads, relations=prediction.deprels)
                    if supervision:
                        example['targets'] = [
                            None if template.heads[q['id']] != q['head'] else
                            KEEP if template.deprels[q['id']] == q['relation'] else template.deprels[q['id']]
                            for q in queries]
                        if not any(label is not None for label in example['targets']):
                            continue
                        if any(label is not None and label not in inventory for label in example['targets']):
                            raise ValueError(f'{path} {split}: gold label outside training inventory')
                    rows.append(example)
            metrics = json.loads((path / f'{split}.metrics.json').read_text())
            if not supervision and len(rows) != metrics['completed_sentences']:
                raise ValueError(f'{path} {split}: completed prediction count differs')
            groups[name] = (rows, metrics)
    return groups, gold, total


def encode(tokenizer, rows, source_limit, capacity):
    encoded = []
    for row in rows:
        if len(row['heads']) > capacity:
            raise ValueError(f"Sentence {row['index']} exceeds the {capacity} position tokens")
        ids = tokenizer.encode(row['source'], add_special_tokens=True, truncation=False) if row['queries'] else []
        if len(ids) > source_limit:
            raise ValueError(f"Sentence {row['index']} needs {len(ids)} source tokens, limit {source_limit}")
        encoded.append(ids)
    return encoded


def training_batch(tokenizer, examples):
    import torch
    inputs, decisions, masks, weights = zip(*examples)
    batch = collate(tokenizer, list(zip(inputs, decisions)))
    targets = batch['labels']
    decoder_ids = torch.full_like(targets, tokenizer.pad_token_id)
    decoder_ids[:, 1:] = targets[:, :-1].clamp_min(0)
    for row, mask in enumerate(masks):
        positions = torch.tensor([index for index, appears in enumerate(mask) if not appears],
                                 dtype=torch.long)
        targets[row, positions] = -100
    batch['decoder_input_ids'] = decoder_ids
    batch['weights'] = torch.tensor(weights)
    return batch


def edits(row, decisions):
    relations = dict(row['relations'])
    for query, relation in zip(row['queries'], decisions, strict=True):
        if relation != KEEP:
            relations[query['id']] = relation
    return relations


def evaluate(model, tokenizer, data, encoded, label_ids, device, batch_size, output=None):
    groups, gold, total = data
    reports = {}
    for name, (rows, baseline) in groups.items():
        # Batch sentences of similar length to reduce encoder and decoder padding.
        order = sorted(range(len(rows)), key=lambda i: len(encoded[name][i]))
        decisions = generate_labels(model, tokenizer, [rows[i] for i in order],
                                    [encoded[name][i] for i in order], label_ids, device,
                                    batch_size, constraint_type=RelationConstraint)
        by_index = dict(zip(order, decisions, strict=True))
        refs, predictions = [], []
        change_count = 0
        for index, row in enumerate(rows):
            block = gold[row['index'] - 1]
            relations = edits(row, by_index[index])
            change_count += sum(label != row['relations'][i] for i, label in relations.items())
            refs.append(block)
            predictions.append(rewrite_block(block, row['heads'], relations))
        coverage = sum(len(row['heads']) for row in rows) / total
        scores = attachment_scores(refs, predictions) if rows else dict(uas=0.0, las=0.0)
        uas, las = scores['uas'] * coverage, scores['las'] * coverage
        if abs(uas - baseline['uas']) > 1e-8:
            raise ValueError(f'{name}: post-editing changed UAS or sentence alignment')
        report = dict(uas=uas, las_before=baseline['las'], las_after=las,
                      delta_las_pp=las - baseline['las'], relation_changes=change_count,
                      completed=baseline['completed_sentences'], sentences=baseline['sentences'])
        reports[name] = report
        if output is not None:
            directory = output / name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'edited.conllu').write_text(
                ''.join('\n'.join(block) + '\n\n' for block in predictions), encoding='utf-8')
            write_json(directory / 'scores.json', report)
    return reports


def aggregate(results, systems, seeds):
    return {system: {key: describe([results[f'{system}/seed_{seed}'][key] for seed in seeds])
                     for key in ('uas', 'las_before', 'las_after', 'delta_las_pp')}
            for system in systems}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('heldout-beam', 'full-beam', 'train-gold', 'heldout-gold', 'dev-gold', 'test-gold', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--systems', nargs='+', choices=('td', 'bu'), required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--model', default='t5-base')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--source-limit', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=1111)
    args = parser.parse_args()
    if (args.output / 'COMPLETE.json').is_file():
        return
    if (args.output / 'STARTED.json').is_file():
        event(event='restarting_editor_from_base_model')

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, T5ForConditionalGeneration, get_constant_schedule_with_warmup

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    inventory = {label for sentence in parse_conllu(args.train_gold.read_text(encoding='utf-8'))
                 for label in sentence.deprels.values()}
    if inventory & {KEEP, 'UA', 'dummy'}:
        raise ValueError('Expected ordinary dependency labels in the corpus')
    inventory.add(KEEP)
    train, _, _ = load_split(args.heldout_beam, 'test', args.heldout_gold, inventory, args.systems, args.seeds, True)
    dev = load_split(args.full_beam, 'dev', args.dev_gold, inventory, args.systems, args.seeds)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model)
    capacity = max(len(row['heads']) for groups in (train, dev[0]) for rows, _ in groups.values() for row in rows)
    capacity = max(capacity, 512)
    label_ids = add_vocabulary(tokenizer, model, sorted(inventory), capacity)
    examples = []
    pool = {}
    pool_size = sum(len(rows) for rows, _ in train.values())
    for name, (rows, baseline) in train.items():
        if not rows:
            raise ValueError(f'No head-matching held-out predictions for {name}')
        decisions = Counter(label for row in rows for label in row['targets'])
        pool[name] = dict(examples=len(rows), completed=baseline['completed_sentences'],
                          supervised=sum(n for label, n in decisions.items() if label is not None),
                          replacements=sum(n for label, n in decisions.items() if label not in (None, KEEP)))
        weight = pool_size / (len(train) * len(rows))
        for row, ids in zip(rows, encode(tokenizer, rows, args.source_limit, capacity), strict=True):
            targets = row['targets']
            examples.append((ids, [label_ids[label or KEEP] for label in targets] + [tokenizer.eos_token_id],
                             [label is not None for label in targets] + [True], weight))
    dev_encoded = {name: encode(tokenizer, rows, args.source_limit, capacity) for name, (rows, _) in dev[0].items()}
    write_json(args.output / 'STARTED.json',
               dict(model=args.model, configuration=vars(args) | {key: str(value) for key, value in vars(args).items() if isinstance(value, Path)},
                    pool=pool, checkpoint_selection='mean development LAS across the selected constrained parser runs'))
    tokenizer.save_pretrained(args.output / 'tokenizer')
    model.to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    bf16 = False
    if device.type == 'cuda':
        with torch.cuda.device(device):
            bf16 = torch.cuda.is_bf16_supported()
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                        collate_fn=partial(training_batch, tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    warmup = (len(loader) + args.grad_accum - 1) // args.grad_accum
    scheduler = get_constant_schedule_with_warmup(optimizer, warmup)
    best, best_epoch = -1.0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            weights, labels = batch.pop('weights'), batch.pop('labels')
            group_size = min(args.grad_accum, len(loader) - index // args.grad_accum * args.grad_accum)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(**batch).logits
                losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
                loss = (losses.sum(dim=1) / labels.ne(-100).sum(dim=1) * weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite relation editor loss')
            (loss / group_size).backward()
            loss_sum += loss.item()
            if (index + 1) % args.grad_accum == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        reports = evaluate(model, tokenizer, dev, dev_encoded, label_ids, device, args.batch_size)
        mean_las = statistics.mean(report['las_after'] for report in reports.values())
        if mean_las > best:
            best, best_epoch = mean_las, epoch
            model.save_pretrained(args.output / 'best_model', safe_serialization=True)
        record = dict(epoch=epoch, loss=loss_sum / len(loader), mean_dev_las=mean_las, best_epoch=best_epoch,
                      dev=reports)
        history.append(record)
        write_json(args.output / 'history.json', history)
        event(**record)
        if epoch - best_epoch >= args.patience:
            break
    del model, optimizer, scheduler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model = T5ForConditionalGeneration.from_pretrained(args.output / 'best_model', local_files_only=True).to(device)
    test = load_split(args.full_beam, 'test', args.test_gold, inventory, args.systems, args.seeds)
    test_encoded = {name: encode(tokenizer, rows, args.source_limit, capacity) for name, (rows, _) in test[0].items()}
    final = dict(best_epoch=best_epoch, epochs_completed=len(history))
    for split, data, encoded in (('dev', dev, dev_encoded), ('test', test, test_encoded)):
        scores = evaluate(model, tokenizer, data, encoded, label_ids, device, args.batch_size,
                          args.output / 'final' / split)
        final[split] = dict(runs=scores, summary=aggregate(scores, args.systems, args.seeds))
    write_json(args.output / 'COMPLETE.json', final)
    event(event='complete', best_epoch=best_epoch)


if __name__ == '__main__':
    main()
