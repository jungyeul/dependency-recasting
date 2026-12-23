"""Create portable shared dependency/POS bundles or reuse existing ones."""
import argparse
import json
from pathlib import Path
import shutil
from urllib.parse import unquote
from .common import read_json, write_json, sha256
from .dependency import conllu_blocks
from .lexical import normalized_word

SPLITS = ('train', 'dev', 'test')


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def copy_file(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        if sha256(source) != sha256(target):
            raise ValueError('Existing shared file differs: ' + str(target))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target, follow_symlinks=True)
    if sha256(source) != sha256(target):
        raise ValueError('Copy verification failed: ' + str(target))


def copy_encoder(source, target):
    source = Path(source)
    if not source.is_dir():
        raise ValueError('Supply a downloaded encoder snapshot: ' + str(source))
    for p in sorted(source.rglob('*')):
        if p.is_file() and not any(s.startswith('.') for s in p.relative_to(source).parts):
            copy_file(p, target / p.relative_to(source))


def aligned_rows(blocks, records):
    if len(blocks) != len(records):
        raise ValueError('Gold/POS sentence counts differ')
    for number, (block, record) in enumerate(zip(blocks, records, strict=True), 1):
        rows = [line.split('\t') for line in block
                if not line.startswith('#') and line.split('\t', 1)[0].isdigit()]
        if len(rows) != len(record['tokens']):
            raise ValueError(f'Gold/POS token counts differ at sentence {number}')
        if [normalized_word(r[1]) for r in rows] != [w for w, _ in record['tokens']]:
            raise ValueError(f'Gold/POS word order differs at sentence {number}')
        tags = [unquote(t) for _, t in record['tokens']]
        if any(t in ('', '_', '<PAD>', '<UNK>', '<EMPTY>', '<ROOT>') for t in tags):
            raise ValueError('Invalid predicted XPOS label')
        yield rows, tags


def rewrite(block, tags, dependencies=False):
    result, index = [], 0
    for line in block:
        if line.startswith('#'):
            result.append(line)
            continue
        fields = line.split('\t')
        if len(fields) != 10:
            raise ValueError('Expected ten CoNLL-U columns')
        fields[2:6] = ['_'] * 4
        if fields[0].isdigit():
            fields[4] = tags[index]
            index += 1
        if not dependencies:
            fields[6:9] = ['_'] * 3
        result.append('\t'.join(fields))
    if index != len(tags):
        raise ValueError('XPOS/token alignment failed')
    return '\n'.join(result)


def bundle_record(bundle, corpus):
    """Accept new exports and UD/Penn shared bundle layouts."""
    bundle = Path(bundle).resolve()
    metadata = bundle / 'metadata/shared_data' / (corpus + '.json')
    if metadata.exists():
        return read_json(metadata)
    if corpus == 'en_penn':
        return dict(dataset=corpus, lang='en',
            gold={s:f'data/dependency/en/{s}.conllu' for s in SPLITS},
            predictions={s:f'inputs/recasting/en/{s}.predicted.jsonl' for s in SPLITS},
            pos_model='models/pos/en/1111/best.pt', pos_ready='models/pos/en/1111/ready.json',
            transformer='assets/transformers/bert-large-cased',
            resources=dict(pretrain='assets/stanza/en/pretrain/conll17.pt',
                forward_charlm='assets/stanza/en/forward_charlm/1billion.pt',
                backward_charlm='assets/stanza/en/backward_charlm/1billion.pt'))
    info = read_json(bundle/'MANIFEST.json')['corpora'][corpus]
    pos_model = info['pos_model']
    overrides = read_json(bundle/Path(pos_model).parent/'inference.json')['overrides']
    return dict(dataset=corpus, lang=info['language'], pos_model=pos_model,
        pos_ready=str(Path(pos_model).parent/'original_ready.json'),
        predictions={s:f'datasets/{corpus}/encoded_wordpos/{s}.jsonl' for s in SPLITS},
        gold={s:info['splits'][s]['gold'] for s in SPLITS}, splits=info['splits'],
        transformer='models/xlm-roberta-base', resources={
            name:overrides.get(flag) for name,flag in [
                ('pretrain','wordvec_pretrain_file'),('forward_charlm','charlm_forward_file'),
                ('backward_charlm','charlm_backward_file')]})


def export(spec_file, bundle, resources, pos_encoder=None):
    """Package completed preprocessing, without training or downloading anything."""
    spec = read_json(spec_file)
    bundle, resources = Path(bundle).resolve(), Path(resources).resolve()
    corpus, lang = spec['dataset'], spec['lang']
    if Path(corpus).name != corpus:
        raise ValueError('Dataset IDs must be single directory names')
    penn = corpus == 'en_penn'
    metadata = bundle/'metadata/shared_data'/f'{corpus}.json'
    gold_root=bundle/('data/dependency/en' if penn else f'datasets/{corpus}')
    if metadata.exists() or gold_root.exists():
        raise FileExistsError('This dataset is already present; attach it or use a fresh bundle')
    pos = Path(spec['out'])/'pos'
    ready = read_json(pos/'ready.json')
    if ready['status'] != 'complete' or ready.get('smoke') or ready['seed'] != 1111:
        raise ValueError('Expected a completed seed-1111 full-data POS tagger')
    for name, expected in ready['artifacts'].items():
        if sha256(pos/name) != expected:
            raise ValueError('Completed POS artifact changed: '+name)
    cached = {}
    for split in SPLITS:
        blocks = list(conllu_blocks(Path(spec['sources'][split])))
        records = read_jsonl(pos/f'{split}.predicted.jsonl')
        cached[split] = blocks, records, list(aligned_rows(blocks, records))
    pos_encoder = pos_encoder or spec.get('pos_transformer')
    if penn and not pos_encoder:
        raise ValueError('PTB requires --pos-encoder independently of its parser BERT')
    prefix = Path('assets/stanza') if penn else Path('models/stanza_resources')
    model = Path('models/pos/en/1111') if penn else Path('models/pos')/corpus/'seed_1111'
    encoder = Path('assets/transformers/bert-large-cased') if penn else Path('models/xlm-roberta-base')
    copy_encoder(spec['transformer'], bundle/encoder)
    pos_encoder = Path(pos_encoder or spec['transformer']).resolve()
    pos_relative = encoder if pos_encoder == Path(spec['transformer']).resolve() else Path('assets/transformers/pos-encoder')
    copy_encoder(pos_encoder, bundle/pos_relative)
    copy_file(pos/'best.pt',bundle/model/'best.pt')
    copy_file(pos/'ready.json',bundle/model/'original_ready.json')
    if (pos/'config.json').exists():
        copy_file(pos/'config.json',bundle/model/'training_config.json')
    res = {}
    for name, source in spec['resources'].items():
        res[name] = str(prefix/lang/name/Path(source).name) if source else None
        if source: copy_file(source,bundle/res[name])
    meta = read_json(resources/'resources.json')
    packages = meta[lang]['packages']['default']
    pending = [(p,packages[p]) for p in ('tokenize','mwt') if packages.get(p)]
    copied = set()
    while pending:
        processor, package = pending.pop()
        if (processor,package) in copied: continue
        copied.add((processor,package))
        copy_file(resources/lang/processor/f'{package}.pt',bundle/prefix/lang/processor/f'{package}.pt')
        pending.extend((d['model'],d['package']) for d in meta[lang][processor][package].get('dependencies',[]))
    copy_file(resources/'resources.json',bundle/prefix/'resources.json')
    record = dict(dataset=corpus,lang=lang,pos_model=str(model/'best.pt'),
        pos_ready=str(model/'original_ready.json'),pos_encoder=str(pos_relative),
        transformer=str(encoder),resources=res,gold={},predictions={},splits={},
        seed=1111,parser_POS='predicted XPOS',training_retagging='in-sample',
        tokenizer=dict(package=packages['tokenize'],mwt_package=packages.get('mwt'),resources=str(prefix)),
        dataset_release='Original supplied splits; identify the exact snapshot by recorded SHA256.')
    for split,(blocks,records,decoded) in cached.items():
        gold = Path('data/dependency/en')/f'{split}.conllu' if penn else Path('datasets')/corpus/'gold'/f'{split}.conllu'
        cache = Path('inputs/recasting/en')/f'{split}.predicted.jsonl' if penn else Path('datasets')/corpus/'encoded_wordpos'/f'{split}.jsonl'
        copy_file(spec['sources'][split],bundle/gold)
        copy_file(pos/f'{split}.predicted.jsonl',bundle/cache)
        record['gold'][split],record['predictions'][split]=str(gold),str(cache)
        parent = bundle/('inputs/gold-boundaries/en' if penn else f'datasets/{corpus}')
        pairs=[]
        for block,row,(words,tags) in zip(blocks,records,decoded,strict=True):
            sid=next((l[12:] for l in block if l.startswith('# sent_id = ')),str(row['id']))
            pairs.append(dict(id=sid,tokens=[[w[1],t] for w,t in zip(words,tags,strict=True)]))
        for keep in (False,True):
            if penn: p=parent/(f'{split}.dependency.conllu' if keep else f'{split}.conllu')
            else: p=parent/('tagged' if keep else 'inputs')/f'{split}.conllu'
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text('\n\n'.join(rewrite(b,t,keep) for b,(_,t) in zip(blocks,decoded,strict=True))+'\n\n')
        p=parent/f'{split}.predicted.jsonl' if penn else parent/'wordpos'/f'{split}.jsonl'
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in pairs))
        record['splits'][split]=dict(sentences=len(blocks),tokens=sum(len(x[0]) for x in decoded),
            gold_sha256=sha256(bundle/gold),predictions_sha256=sha256(bundle/cache))
    record['pos_model_sha256']=sha256(bundle/model/'best.pt')
    overrides=dict(bert_model=str(pos_relative),pretrain=bool(res.get('pretrain')),bert_finetune=False,
        wordvec_pretrain_file=res.get('pretrain'),charlm_forward_file=res.get('forward_charlm'),
        charlm_backward_file=res.get('backward_charlm'))
    write_json(bundle/model/'inference.json',dict(corpus=corpus,checkpoint='best.pt',pos='XPOS',overrides=overrides))
    write_json(metadata,record)
    index=bundle/'SHARED_DATA.json'
    data=read_json(index) if index.exists() else dict(format=1,corpora={})
    data['corpora'][corpus]=str(metadata.relative_to(bundle));write_json(index,data)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    export_parser = sub.add_parser('export', help='Package a completed POS stage for reuse')
    export_parser.add_argument('--spec', type=Path, required=True)
    export_parser.add_argument('--bundle', type=Path, required=True)
    export_parser.add_argument('--resources', type=Path, required=True)
    export_parser.add_argument('--pos-encoder', type=Path)
    args = parser.parse_args()
    record = export(args.spec, args.bundle, args.resources, args.pos_encoder)
    print(json.dumps(dict(status='ready', corpus=record['dataset'], bundle=str(args.bundle))))


if __name__ == '__main__':
    main()
