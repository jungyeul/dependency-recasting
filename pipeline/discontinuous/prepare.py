"""Build parser oracle caches from a shared dependency/POS bundle."""
import argparse
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
from pipeline.common import sha256, write_json
from pipeline.dependency import parse_conllu, is_projective
from pipeline.shared_data import bundle_record, aligned_rows, read_jsonl
from pipeline.dependency import conllu_blocks
from . import BACKEND_REVISION, METHODS
from .data import project, recover, DirectHeadRules, discontinuous

from .records import Row


def backend(path):
    path = Path(path).resolve()
    # Content pinning works for an anonymous source export without Git metadata.
    import hashlib
    manifest = json.loads((path / 'SNAPSHOT.json').read_text())
    files = manifest['files']
    version = 'source-sha256:' + hashlib.sha256(json.dumps(
        files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if manifest.get('version') != BACKEND_REVISION or version != BACKEND_REVISION:
        raise ValueError('Use the bundled parser backend source snapshot')
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid backend source path')
        if sha256(path / relative) != expected:
            raise ValueError('Parser backend source differs: ' + name)
    sys.path.insert(0, str(path / 'baseline'))
    import prepare
    from .swap import Backend
    return Backend(prepare)


def prepare(bundle, corpus, discontinuous_repo, output, methods=METHODS):
    b = backend(discontinuous_repo)
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    metadata = bundle_record(bundle, corpus)
    resource = dict(transformer=str(bundle / metadata['transformer']), resources={
        k: str(bundle / v) if v else None for k, v in metadata['resources'].items()})
    write_json(output / 'resources.json', resource)
    for method in methods:
        target = output / method
        if (target / 'READY.json').exists():
            ready = json.loads((target / 'READY.json').read_text())
            for split, info in ready['splits'].items():
                if sha256(bundle / metadata['gold'][split]) != info['gold_sha256'] or sha256(bundle / metadata['predictions'][split]) != info['pos_sha256']:
                    raise ValueError('Shared source changed after cache preparation')
                if sha256(target / (split + '.pkl')) != info['cache_sha256']:
                    raise ValueError('Prepared cache was modified')
            continue
        target.mkdir(parents=True, exist_ok=True)
        core = b.core_for(method)
        manifest = dict(corpus=corpus, method=method, backend=BACKEND_REVISION,
                        conversion='direct dependency projections; no projectivization',
                        pos='shared frozen predicted XPOS; in-sample training retagging', splits={})
        for split in ('train', 'dev', 'test'):
            source, pos = bundle / metadata['gold'][split], bundle / metadata['predictions'][split]
            sentences = parse_conllu(source.read_text())
            blocks = list(conllu_blocks(source))
            tags = [t for _, t in aligned_rows(blocks, read_jsonl(pos))]
            rows, nonprojective, gapped, maximum = [], 0, 0, 0
            for i, (sentence, predicted) in enumerate(zip(sentences, tags, strict=True)):
                gold = project(sentence, predicted, core.Node)
                actual = recover(gold, sentence, predicted)
                expected = [(t.head, t.deprel) for t in sentence.tokens]
                if [(t.head, t.deprel) for t in actual.tokens] != expected:
                    raise ValueError('Direct conversion round trip changed an arc')
                # Validate complete oracle replay on every split, without extending
                # the learned inventory using development/test actions.
                if method in ('swap', 'compound-swap'):
                    from .swap import round_trip
                    rebuilt, actions, _ = round_trip(core, gold, compound=method == 'compound-swap')
                else:
                    rebuilt, actions, _ = (core.round_trip(gold, rules=DirectHeadRules())
                                           if method == 'sr-gap' else core.round_trip(gold))
                actual = recover(rebuilt, sentence, predicted)
                if [(t.head, t.deprel) for t in actual.tokens] != expected:
                    raise ValueError('Oracle replay changed an arc')
                rows.append(Row(gold, actions if split == 'train' else (),
                                sentence.metadata.get('sent_id', str(i + 1))))
                nonprojective += not is_projective(sentence)
                gapped += discontinuous(gold)
                maximum = max(maximum, sentence.n)
                if (i + 1) % 5000 == 0:
                    print(json.dumps(dict(corpus=corpus, method=method, split=split, checked=i + 1)), flush=True)
            cache = target / (split + '.pkl')
            with cache.with_suffix('.tmp').open('wb') as f:
                pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
            cache.with_suffix('.tmp').replace(cache)
            manifest['splits'][split] = dict(sentences=len(rows), tokens=sum(s.n for s in sentences),
                nonprojective=nonprojective, discontinuous=gapped, maximum_tokens=maximum,
                conversion_failures=0, oracle_failures=0, exclusions=0,
                gold_sha256=sha256(source), pos_sha256=sha256(pos), cache_sha256=sha256(cache),
                gold_source=str(source), pos_source=str(pos))
            if split == 'train':
                inventory = b.training_inventory(method, core, rows, diagnostic=True)
                # Training-only root closure makes singleton input structurally
                # decodable even when that dataset's training split has none.
                if method == 'sr-gap':
                    inventory['actions'] = sorted(set(inventory['actions']) |
                        {core.Action('UNARY', label) for label in inventory['roots']},
                        key=b.action_key)
                with (target / 'inventory.pkl').open('wb') as f:
                    pickle.dump(inventory, f, protocol=pickle.HIGHEST_PROTOCOL)
                manifest['action_classes'] = len(inventory['actions'])
        write_json(target / 'READY.json', manifest)
        print(json.dumps(dict(corpus=corpus, method=method, status='ready', splits=manifest['splits'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--discontinuous-repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    prepare(args.bundle, args.corpus, args.discontinuous_repo, args.output, args.methods)

if __name__ == '__main__':
    main()
