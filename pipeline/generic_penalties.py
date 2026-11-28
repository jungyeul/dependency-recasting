"""Development-tuned DEPREL edit penalties for frozen, saved UPOS editors."""
from __future__ import annotations

DEVICE = 'cuda:0'
import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time

import torch
from transformers import AutoTokenizer

from .common import configure_device, read_json, write_json, sha256, check_config
from .pos_copy_t5 import POSCopyT5
from .tree_linearization import FORMAT, TreeGrammar, skeleton, pos_yield
from .ud_tree_editor import load_split, encode_rows, evaluate


def emit(**record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


class SourceDecoder:
    def generate_trees(self, rows, device, batch_size):
        return [row['source'] for row in rows]


class PenaltyDecoder:
    def __init__(self, model, penalty, notify=None):
        self.model, self.penalty, self.notify = model, float(penalty), notify

    @torch.inference_mode()
    def generate_trees(self, rows, device, batch_size):
        model = self.model
        model.eval()
        outputs = []
        start_time = time.monotonic()
        last_notice = start_time
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            inputs = model.tokenizer.pad(
                {'input_ids': [r['input_ids'] for r in batch]},
                padding=True, return_tensors='pt').to(device)
            encoder = model.backbone.encoder(**inputs, return_dict=True).last_hidden_state
            positions = torch.zeros((len(batch), max(len(r['pos']) for r in batch)),
                                    dtype=torch.long, device=device)
            lengths = torch.tensor([len(r['pos']) for r in batch], device=device)
            for i, row in enumerate(batch):
                positions[i, :len(row['pos'])] = torch.tensor(row['copy_positions'], device=device)
            grammars = [TreeGrammar(model.relations, r['source']) for r in batch]
            trees = [[] for _ in batch]
            done = [False] * len(batch)
            decoder_ids = torch.full((len(batch), 1), model.tokenizer.pad_token_id,
                                     dtype=torch.long, device=device)
            cache = None
            for _ in range(3 * max(len(r['pos']) for r in batch) + 1):
                decoded = model.backbone.decoder(input_ids=decoder_ids,
                    encoder_hidden_states=encoder, encoder_attention_mask=inputs['attention_mask'],
                    past_key_values=cache, use_cache=True, return_dict=True)
                cache = decoded.past_key_values
                copied = torch.tensor([[g.copied] for g in grammars], device=device)
                logits = model.scores(decoded.last_hidden_state, encoder, positions, copied, lengths)[:, -1]
                choices, free_positions, free_choices = {}, [], []
                for i, grammar in enumerate(grammars):
                    if done[i]:
                        continue
                    allowed = grammar.allowed()
                    indices = torch.tensor([model.action_index[a] for a in allowed], device=device)
                    if len(allowed) == 1:
                        choices[i] = model.action_index[allowed[0]]
                        continue
                    original = grammar.source[grammar.position]
                    if not original.startswith('(') or original == '(root' or original not in allowed:
                        raise ValueError('An edit penalty reached a non-editable position')
                    # Adding lambda to the source label equals subtracting lambda from each replacement.
                    adjusted = logits[i].index_select(0, indices).clone()
                    adjusted[allowed.index(original)] += self.penalty
                    free_positions.append(i)
                    free_choices.append(indices[adjusted.argmax()])
                if free_choices:
                    choices.update(zip(free_positions, torch.stack(free_choices).tolist()))
                next_ids = []
                for i, grammar in enumerate(grammars):
                    if done[i]:
                        next_ids.append(model.tokenizer.pad_token_id)
                        continue
                    token = grammar.advance(model.actions[choices[i]])
                    if token == '</s>':
                        done[i] = True
                        next_ids.append(model.tokenizer.eos_token_id)
                    else:
                        trees[i].append(token)
                        next_ids.append(model.tokenizer.convert_tokens_to_ids(token))
                if all(done):
                    break
                decoder_ids = torch.tensor(next_ids, device=device).unsqueeze(1)
            if not all(done):
                raise RuntimeError('Penalty decoding exceeded the exact source length')
            for row, tree in zip(batch, trees):
                if skeleton(tree) != skeleton(row['source']) or pos_yield(tree) != row['pos']:
                    raise ValueError('Penalty decoding changed source structure or POS')
            outputs.extend(trees)
            now = time.monotonic()
            if self.notify and (now - last_notice >= 30 or len(outputs) == len(rows)):
                self.notify(decoded=len(outputs), total=len(rows), elapsed_seconds=now-start_time)
                last_notice = now
        return outputs


def dataset(editor,split):
    from .generic_alternative_data import generic_data
    return generic_data(editor,split)


def summary(reports):
    return dict(mean_las=statistics.mean(r['las_after'] for r in reports.values()),
                mean_baseline_las=statistics.mean(r['las_before'] for r in reports.values()),
                relation_changes=sum(r['relation_changes'] for r in reports.values()),
                head_changes=sum(r['head_changes'] for r in reports.values()))


def setting_name(penalty):
    return 'keep_source' if penalty == 'source' else 'lambda_' + format(float(penalty), 'g').replace('.', 'p')


def write_status(output, **record):
    record.update(updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid())
    write_json(output / 'PROGRESS.json', record)
    emit(**record)


def score(decoder, data, output, batch_size, root, stage, penalty):
    result_file = output / 'REPORT.json'
    if result_file.exists():
        return read_json(result_file)
    reports = {}
    for name, group in data['groups'].items():
        folder = output / name
        cached = folder / 'scores.json'
        if cached.exists():
            reports[name] = read_json(cached)
            continue
        if isinstance(decoder, PenaltyDecoder):
            decoder.notify = lambda **r: write_status(root, stage=stage, penalty=penalty, group=name, **r)
        size = batch_size
        while True:
            write_status(root, stage=stage, penalty=penalty, group=name,
                         batch_size=size, decoded=0, total=len(group[0]))
            try:
                reports.update(evaluate(decoder, dict(data, groups={name:group}),
                                        DEVICE, size, output))
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                size = max(1, size // 2)
                emit(event='reduce_batch_size', stage=stage, penalty=penalty, group=name, batch_size=size)
        if reports[name]['head_changes'] or abs(reports[name]['delta_uas_pp']) > 1e-6:
            raise ValueError('The edit penalty changed UAS or heads')
    result = dict(runs=reports, **summary(reports))
    write_json(result_file, result)
    return result


def smoke(model, data, editor, output, batch_size):
    name = next(iter(data['groups']))
    rows = data['groups'][name][0]
    archived = {r['sentence']:r['linearized'].split() for r in
                (json.loads(line) for line in (editor / 'final/dev' / name / 'edited.jsonl').open())}
    changed = [r for r in rows if archived[r.get('local_index',r['index'])] != r['source']]
    copies = [r for r in rows if archived[r.get('local_index',r['index'])] == r['source']]
    candidates = changed[:8] + copies[:2] + sorted(rows, key=lambda r:len(r['source']))[-2:]
    sampled, seen = [], set()
    for row in candidates:
        if row['index'] not in seen:
            sampled.append(row)
            seen.add(row['index'])
    original = model.generate_trees(sampled, DEVICE, batch_size)
    zero = PenaltyDecoder(model, 0).generate_trees(sampled, DEVICE, batch_size)
    if zero != original:
        raise ValueError('Zero-penalty decoding differs from the original model implementation')
    historical_matches = sum(a == archived[r.get('local_index',r['index'])] for a,r in zip(zero,sampled))
    if historical_matches != len(sampled):
        raise ValueError('The zero-penalty smoke predictions differ from the archived selected model')
    identity = PenaltyDecoder(model, 1000000).generate_trees(sampled, DEVICE, batch_size)
    if any(a != r['source'] for a,r in zip(identity,sampled)):
        raise ValueError('A very large edit penalty failed to preserve the source exactly')
    report = dict(status='passed', group=name, sampled=len(sampled),
                  historical_matches=historical_matches, zero_matches_original=True,
                  large_penalty_copies_source=True, checkpoint_gradients_enabled=False)
    write_json(output / 'SMOKE.json', report)
    emit(event='smoke_passed', **report)


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--editor', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--penalties', nargs='+', type=float, default=[0.1,0.25,0.5,1,2,4])
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--memory-gib', type=float, default=None)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    DEVICE=configure_device(args.device,args.memory_gib)
    if any(not math.isfinite(p) or p <= 0 for p in args.penalties):
        parser.error('Additional penalties must be finite and positive; zero and source baselines are automatic')
    args.penalties = sorted(set(args.penalties))
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    final = read_json(args.editor / 'COMPLETE.json')
    if final.get('format') != FORMAT or final.get('pos_type') != 'upos':
        raise ValueError('Expected a completed UPOS label-only editor')
    configuration = dict(format=FORMAT, editor=str(args.editor), penalties=[0]+args.penalties+['source'],
        selection='one pooled penalty by equal-language mean dev LAS; also independent per-language penalties from the same sweep',
        tie_break='fewer development edits, then stronger source preference',
        score_adjustment='add lambda to source DEPREL logit at non-root opening labels only',
        weights='frozen; no training', device=DEVICE,
        checkpoint_epoch=final['best_epoch'], complete_sha256=sha256(args.editor/'COMPLETE.json'),
        tree_config_sha256=sha256(args.editor/'tree-config.json'),
        module_sha256=sha256(Path(__file__)))
    check_config(args.output / 'CONFIG.json', configuration)
    if (args.output / 'COMPLETE.json').exists():
        emit(event='already_complete', output=str(args.output))
        return
    write_status(args.output, stage='load_model')
    tokenizer = AutoTokenizer.from_pretrained(args.editor / 'tokenizer', local_files_only=True)
    model = POSCopyT5.load(args.editor / 'best_model', tokenizer).to(DEVICE).eval()
    model.requires_grad_(False)
    data = dataset(args.editor, 'dev')
    encode_rows(tokenizer, data)
    if not (args.output / 'SMOKE.json').exists():
        smoke(model, data, args.editor, args.output, 1)
    if args.smoke_only:
        return
    candidates = []
    baseline = score(SourceDecoder(), data, args.output / 'dev/keep_source', args.batch_size,
                     args.output, 'development', 'source')
    for name, r in baseline['runs'].items():
        if abs(r['delta_las_pp']) > 1e-6:
            raise ValueError('Source-only decoding does not reproduce the starting LAS')
    candidates.append(dict(penalty='source', **baseline))
    zero_file = args.output / 'dev/lambda_0/REPORT.json'
    zero = dict(runs=final['dev']['runs'], **summary(final['dev']['runs']),
                provenance='archived selected-model development predictions; zero verified by smoke test')
    if not zero_file.exists():
        write_json(zero_file, zero)
    candidates.append(dict(penalty=0, **zero))
    for penalty in args.penalties:
        result = score(PenaltyDecoder(model, penalty), data,
                       args.output / 'dev' / setting_name(penalty), args.batch_size,
                       args.output, 'development', penalty)
        candidates.append(dict(penalty=penalty, **result))
        write_json(args.output / 'DEV_COMPARISON.json', candidates)
    def rank(candidate):
        strength = math.inf if candidate['penalty'] == 'source' else float(candidate['penalty'])
        return round(candidate['mean_las'],10), -candidate['relation_changes'], strength
    selected = max(candidates, key=rank)
    selection = dict(penalty=selected['penalty'], selection_split='dev', test_used_for_selection=False,
        mean_dev_las=selected['mean_las'], starting_dev_las=baseline['mean_las'],
        delta_dev_las_pp=selected['mean_las']-baseline['mean_las'],
        dev_relation_changes=selected['relation_changes'],
        ordinary_t5_dev_las=zero['mean_las'], candidates=candidates)
    write_json(args.output / 'SELECTION.json', selection)
    corpora=read_json(args.editor/'tree-config.json')['corpora']
    language_selections={}
    for corpus in corpora:
        options=[]
        for candidate in candidates:
            runs={k:v for k,v in candidate['runs'].items() if k.startswith(corpus+'/')}
            options.append(dict(penalty=candidate['penalty'],runs=runs,**summary(runs)))
        chosen=max(options,key=rank)
        language_selections[corpus]=dict(penalty=chosen['penalty'],mean_dev_las=chosen['mean_las'],
            dev_relation_changes=chosen['relation_changes'],selection_split='dev',test_used_for_selection=False)
    write_json(args.output/'PER_LANGUAGE_SELECTION.json',language_selections)
    del data
    gc.collect()
    write_status(args.output, stage='test_selected_penalty', penalty=selected['penalty'])
    if selected['penalty'] == 0:
        test = dict(runs=final['test']['runs'], **summary(final['test']['runs']),
                    provenance='archived selected-model test predictions at lambda zero')
        write_json(args.output / 'test/REPORT.json', test)
    else:
        test_data = dataset(args.editor, 'test')
        encode_rows(tokenizer, test_data)
        decoder = SourceDecoder() if selected['penalty'] == 'source' else PenaltyDecoder(model, selected['penalty'])
        test = score(decoder, test_data, args.output / 'test', args.batch_size,
                     args.output, 'test_selected_penalty', selected['penalty'])
    comparison = {}
    for name, r in test['runs'].items():
        comparison[name] = dict(r, ordinary_t5_las=final['test']['runs'][name]['las_after'],
            gain_over_ordinary_t5_pp=r['las_after']-final['test']['runs'][name]['las_after'])
    per_language={}
    test_data=None
    for corpus,chosen in language_selections.items():
        penalty=chosen['penalty']
        if penalty==selected['penalty']:
            runs={k:v for k,v in test['runs'].items() if k.startswith(corpus+'/')}
        elif penalty==0:
            runs={k:v for k,v in final['test']['runs'].items() if k.startswith(corpus+'/')}
        else:
            if test_data is None:
                test_data=dataset(args.editor,'test');encode_rows(tokenizer,test_data)
            group_data=dict(test_data,groups={k:v for k,v in test_data['groups'].items() if k.startswith(corpus+'/')})
            decoder=SourceDecoder() if penalty=='source' else PenaltyDecoder(model,penalty)
            scored=score(decoder,group_data,args.output/'per_language_test'/corpus,args.batch_size,
                         args.output,'test_language_selected_penalty',penalty)
            runs=scored['runs']
        per_language[corpus]=dict(selection=chosen,test={name:dict(r,
            ordinary_t5_las=final['test']['runs'][name]['las_after'],
            gain_over_ordinary_t5_pp=r['las_after']-final['test']['runs'][name]['las_after']) for name,r in runs.items()})
    write_json(args.output/'PER_LANGUAGE_COMPLETE.json',per_language)
    result = dict(format=FORMAT, status='complete', configuration=configuration,
                  selection=selection, per_language=per_language, test=dict(test, comparison=comparison),
                  ordinary_t5=final, smoke=read_json(args.output/'SMOKE.json'))
    write_json(args.output / 'COMPLETE.json', result)
    write_status(args.output, stage='complete', penalty=selected['penalty'],
                 dev_delta=selection['delta_dev_las_pp'],
                 test_delta=test['mean_las']-test['mean_baseline_las'])


if __name__ == '__main__':
    main()
