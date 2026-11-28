"""Export private shared datasets and reuse their frozen POS inputs."""
import argparse
import json
from pathlib import Path
import shutil
from urllib.parse import unquote
from .common import read_json, write_json, sha256
from .path import conllu_blocks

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


def normalized_word(word):
    word = {'-LRB-': '(', '-RRB-': ')'}.get(word, word)
    if word in ('*E*', '*T*', '*O*'):
        word = word.replace('*', '%2A')
    return ''.join('%%%04X' % ord(c) if c.isspace() else c for c in word)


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
    overrides=dict(bert_model=str(pos_relative),pretrain=True,bert_finetune=False,
        wordvec_pretrain_file=res.get('pretrain'),charlm_forward_file=res.get('forward_charlm'),
        charlm_backward_file=res.get('backward_charlm'))
    write_json(bundle/model/'inference.json',dict(corpus=corpus,checkpoint='best.pt',pos='XPOS',overrides=overrides))
    write_json(metadata,record)
    index=bundle/'SHARED_DATA.json'
    data=read_json(index) if index.exists() else dict(format=1,corpora={})
    data['corpora'][corpus]=str(metadata.relative_to(bundle));write_json(index,data)
    return record


def attach(bundle, corpus, spec_file, output):
    """Prepare a parser workspace without retraining or retagging upstream POS."""
    from . import __main__ as runner
    from .wordpos import ensure_tagged
    bundle, output, spec_file = Path(bundle).resolve(), Path(output).resolve(), Path(spec_file).resolve()
    if output == bundle or bundle in output.parents or spec_file == bundle or bundle in spec_file.parents:
        raise ValueError('Keep the shared bundle frozen; choose external run/spec paths')
    if output.exists() or spec_file.exists():
        raise FileExistsError('Choose a fresh parser workspace and specification')
    r = bundle_record(bundle,corpus)
    sources={s:bundle/r['gold'][s] for s in SPLITS}
    records={s:read_jsonl(bundle/r['predictions'][s]) for s in SPLITS}
    for s in SPLITS:
        list(aligned_rows(list(conllu_blocks(sources[s])),records[s]))
        saved=r.get('splits',{}).get(s,{})
        if saved.get('gold_sha256',sha256(sources[s])) != sha256(sources[s]):
            raise ValueError('Shared gold data changed: '+s)
        path=bundle/r['predictions'][s]
        expected=saved.get('predictions_sha256',saved.get('exact_original_POS_cache_sha256'))
        if expected and sha256(path)!=expected:raise ValueError('Shared POS cache changed: '+s)
    model=bundle/r['pos_model'];original=read_json(bundle/r['pos_ready'])
    if sha256(model)!=r.get('pos_model_sha256',original['artifacts']['best.pt']):
        raise ValueError('Shared POS model changed')
    runner.prepare(sources,output/'gold_data','xpos')
    pos=output/'pos';artifacts={}
    for s in SPLITS:
        target=pos/f'{s}.predicted.jsonl';copy_file(bundle/r['predictions'][s],target)
        artifacts[target.name]=sha256(target)
    copy_file(model,pos/'best.pt');artifacts['best.pt']=sha256(pos/'best.pt')
    write_json(pos/'ready.json',dict(original,artifacts=artifacts,reused_shared_bundle=str(bundle)))
    spec=dict(dataset=corpus,lang=r['lang'],sources={s:str(p) for s,p in sources.items()},
        prepared={s:str(output/'gold_data'/f'{s}.mrg') for s in SPLITS},out=str(output),
        transformer=str(bundle/r['transformer']),
        resources={k:str(bundle/v) if v else None for k,v in r['resources'].items()},
        parser=dict(seed=1111,epochs=10,epoch_size=0,batch_size=4,eval_batch_size=16,hidden_size=256,
            learning_rate=.001,transformer_learning_rate=.00002,full_transformer_finetuning=True),
        pos=dict(seed=1111,max_steps=50000,eval_interval=100,patience=3000,transformer_finetuning=False),
        shared_bundle=str(bundle),shared_POS_model_sha256=artifacts['best.pt'])
    ensure_tagged(spec)
    write_json(spec_file,spec)
    return spec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('export',help='Export completed preprocessing into a private shared bundle')
    e.add_argument('--spec',type=Path,required=True);e.add_argument('--bundle',type=Path,required=True)
    e.add_argument('--resources',type=Path,required=True);e.add_argument('--pos-encoder',type=Path)
    a=sub.add_parser('attach',help='Prepare a new parser run from a frozen shared bundle')
    a.add_argument('--bundle',type=Path,required=True);a.add_argument('--corpus',required=True)
    a.add_argument('--spec',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=export(args.spec,args.bundle,args.resources,args.pos_encoder) if args.command=='export' else attach(args.bundle,args.corpus,args.spec,args.out)
    print(json.dumps(dict(status='ready',dataset=result['dataset'],bundle=str(args.bundle))))


if __name__=='__main__':main()
