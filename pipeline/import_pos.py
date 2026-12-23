"""Reuse a frozen POS checkpoint after checking every word and gold POS label."""
import argparse
import json
from pathlib import Path
from .common import read_json, sha256, write_json
from .inputs import load_pos_inputs, SPLITS
from .lexical import encode_pos, normalized_word
from .shared_data import copy_file, read_jsonl


def gold_sentences(path):
    rows, sentence = [], []
    for line in path.read_text().splitlines() + ['']:
        if not line.strip():
            if sentence:
                rows.append(sentence)
                sentence = []
        elif not line.startswith('#'):
            fields = line.split('\t')
            if len(fields) != 10 or not fields[0].isdigit():
                raise ValueError('POS gold cache requires ten-column basic token rows')
            sentence.append((fields[1], fields[4]))
    return rows


def import_cache(spec, source, output, label_format='auto'):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('Choose a separate destination for imported POS artifacts')
    ready = read_json(source / 'ready.json')
    if ready['status'] != 'complete' or ready.get('smoke') or ready['seed'] != 1111:
        raise ValueError('Expected a completed seed-1111 POS tagger')
    for name, expected in ready['artifacts'].items():
        if sha256(source / name) != expected:
            raise ValueError('Shared POS artifact changed: ' + name)
    targets = {s: load_pos_inputs(spec, s) for s in SPLITS}
    gold = {s: gold_sentences(source / (s + '.gold.conllu')) for s in SPLITS}
    candidates = {'raw', 'encoded'}
    for split in SPLITS:
        if len(targets[split]) != len(gold[split]):
            raise ValueError('POS gold split sizes differ: ' + split)
        for target, original in zip(targets[split], gold[split], strict=True):
            if [w for w, _ in target['tokens']] != [normalized_word(w) for w, _ in original]:
                raise ValueError('POS gold word order differs: ' + split)
            expected = [t for _, t in target['tokens']]
            if expected != [t for _, t in original]: candidates.discard('encoded')
            if expected != [encode_pos(t) for _, t in original]: candidates.discard('raw')
    if label_format == 'auto':
        label_format = ('encoded' if ready.get('label_format') == 'protected-xpos-v1' or
                        candidates == {'encoded'} else 'raw')
    if label_format not in candidates:
        raise ValueError('Shared POS gold labels differ from the supplied splits')
    fingerprint = sha256(source / 'ready.json')
    if (output / 'ready.json').exists():
        saved = read_json(output / 'ready.json')
        if saved.get('reused_from', {}).get('ready_sha256') != fingerprint:
            raise ValueError('The imported POS checkpoint changed')
        for name, expected in saved['artifacts'].items():
            if sha256(output / name) != expected: raise ValueError('Imported POS artifact changed: ' + name)
        return saved
    pending, reports = {}, {}
    for split in SPLITS:
        predictions = read_jsonl(source / (split + '.predicted.jsonl'))
        if len(predictions) != len(targets[split]):
            raise ValueError('POS prediction split sizes differ: ' + split)
        rows, matched, total = [], 0, 0
        for target, prediction in zip(targets[split], predictions, strict=True):
            actual = prediction['tokens']
            if [w for w, _ in target['tokens']] != [normalized_word(w) for w, _ in actual]:
                raise ValueError('POS prediction word order differs: ' + split)
            tags = [t if label_format == 'encoded' else encode_pos(t) for _, t in actual]
            matched += sum(t == expected for t, (_, expected) in zip(tags, target['tokens'], strict=True))
            total += len(tags)
            rows.append(dict(id=target['id'], tokens=[[w, t] for (w, _), t in zip(target['tokens'], tags, strict=True)]))
        pending[split] = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
        reports[split] = dict(sentences=len(rows), tokens=total, matched=matched, accuracy=100 * matched / total)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for split, content in pending.items():
        path = output / (split + '.predicted.jsonl'); path.write_text(content)
        artifacts[path.name] = sha256(path)
        # Store the same protected gold-cache format as a freshly trained POS
        # stage, so this imported cache can itself be reused in another project.
        with (output / (split + '.gold.conllu')).open('w') as stream:
            for row in targets[split]:
                for i, (word, tag) in enumerate(row['tokens'], 1):
                    stream.write('\t'.join([str(i), word, '_', '_', tag, '_', '_', '_', '_', '_']) + '\n')
                stream.write('\n')
    copy_file(source / 'best.pt', output / 'best.pt')
    artifacts['best.pt'] = sha256(output / 'best.pt')
    record = dict(status='complete', corpus=spec['dataset'], seed=1111, smoke=False, splits=reports,
                  artifacts=artifacts, label_format='protected-xpos-v1', sources=spec['input_sha256'],
                  condition='shared_stanza_predicted_xpos_train_dev_test', training_retagging='in-sample',
                  reused_from=dict(cache=str(source), ready_sha256=fingerprint, source_label_format=label_format))
    record.update({k: ready[k] for k in ('steps_run', 'epochs_started', 'best_step', 'best_epoch', 'stopping_reason') if k in ready})
    write_json(output / 'ready.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--label-format', choices=('auto', 'raw', 'encoded'), default='auto')
    args = parser.parse_args(); spec = read_json(args.spec)
    import_cache(spec, args.source, args.output or Path(spec['out']) / 'pos', args.label_format)


if __name__ == '__main__':
    main()
