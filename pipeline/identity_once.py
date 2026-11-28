"""Keep each exact identity pair once; retain every nonidentity occurrence."""
from pathlib import Path
from collections import Counter
import copy
import hashlib
import json
import math

import argparse
from .common import read_json


def read(p):return json.loads(p.read_text())
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def prepare(name,source_editor,output,generic=False):
    if output.exists():raise FileExistsError('Choose a fresh identity-once output directory')
    output.mkdir(parents=True)
    source_file=source_editor/'train.jsonl'
    source_rows=[]
    before_changes=Counter()
    identities={}
    kept=[]
    seen_ids=set()
    before_id=0
    with source_file.open() as source_stream:
        for raw in source_stream:
            r=json.loads(raw)
            for field in ('source','target'):
                if r[field]!=' '.join(r[field].split()):
                    raise ValueError('Expected the existing canonical linearization strings')
            corpus=r['group'].split('/')[0] if generic else name
            uid=(r['group'],r['sentence'])
            if uid in seen_ids:raise ValueError('A source occurrence ID is duplicated')
            seen_ids.add(uid)
            item=dict(r,source_corpus=corpus,source_occurrence=f"{r['group']}/{r['sentence']}")
            source_rows.append(item)
            if r['source']==r['target']:
                before_id+=1
                if r['source'] not in identities:
                    item['origin_counts']={corpus:1}
                    item['origin_groups']={r['group']:1}
                    identities[r['source']]=item
                    kept.append(item)
                else:
                    identity=identities[r['source']]
                    identity['origin_counts'][corpus]=identity['origin_counts'].get(corpus,0)+1
                    identity['origin_groups'][r['group']]=identity['origin_groups'].get(r['group'],0)+1
            else:
                before_changes[(r['source'],r['target'])]+=1
                item['origin_counts']={corpus:1}
                item['origin_groups']={r['group']:1}
                kept.append(item)
    languages=sorted(r['source_corpus'] for r in source_rows)
    languages=sorted(set(languages))
    effective=Counter()
    for r in kept:
        origins=sorted(r['origin_counts'])
        for language in origins:effective[language]+=1/len(origins)
    contributions=Counter()
    for r in kept:
        origins=sorted(r['origin_counts'])
        shares={lang:1/len(origins) for lang in origins}
        weight=(len(kept)/len(languages)*sum(shares[lang]/effective[lang] for lang in origins)) if generic else 1.
        r['training_weight']=weight
        r['origin_language_shares']=shares
        for lang,share in shares.items():
            contributions[lang]+=(len(kept)/len(languages)*share/effective[lang]) if generic else share
    after_changes=Counter((r['source'],r['target']) for r in kept if r['source']!=r['target'])
    assert before_changes==after_changes,'A correction occurrence was removed or duplicated'
    unique_id=[r['source'] for r in kept if r['source']==r['target']]
    assert len(unique_id)==len(set(unique_id))==len(identities)
    assert len(kept)==sum(before_changes.values())+len(identities)
    assert abs(sum(r['training_weight'] for r in kept)-len(kept))<1e-5
    if generic:
        assert len(languages)==9
        assert max(contributions.values())-min(contributions.values())<1e-5
    training_file=output/'train.jsonl'
    temp=training_file.with_suffix('.tmp')
    with temp.open('w') as stream:
        for r in kept:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    temp.replace(training_file)
    for split in ('dev','test'):
        target=output/(split+'.jsonl')
        if not target.exists():__import__('shutil').copy2(source_editor/(split+'.jsonl'),target)
    if (source_editor/'upos').exists():__import__('shutil').copytree(source_editor/'upos',output/'upos')
    summary=dict(dataset=name,source_editor=str(source_editor),source_train_sha256=digest(source_file),
        train_sha256=digest(training_file),before_pairs=len(source_rows),before_identical=before_id,
        retained_identical=len(identities),removed_identity_duplicates=before_id-len(identities),
        nonidentical_occurrences=sum(before_changes.values()),unique_nonidentical_pairs=len(before_changes),
        retained_nonidentical_duplicates=sum(before_changes.values())-len(before_changes),
        after_pairs=len(kept),identical_percent_after=100*len(identities)/len(kept),
        checks=dict(identity_pairs_unique=True,nonidentity_multiset_unchanged=True,dev_test_unchanged=True),
        scope='whole nine-language pool' if generic else 'whole language-specific TD/BU training pool',
        loss_weighting='equal language, retaining occurrence multiplicity within language; shared identities split equally across origin languages' if generic else 'equal retained-pair weight',
        effective_examples_per_language=dict(effective),weighted_language_contributions=dict(contributions),
        origin_counts_used_for_sampling=False,format='deprel-only-pos-copy-v2')
    write(output/'DATASET.json',summary)
    prepared=copy.deepcopy(read(source_editor/'PREPARED.json'))
    prepared['counts']['train']=dict(Counter(r['group'] for r in kept))
    prepared['coverage']['train'].update(prepared_pairs=len(kept),deduplicated_identity_pairs=before_id-len(identities))
    prepared['identity_once']=summary
    write(output/'PREPARED.json',prepared)
    config=copy.deepcopy(read(source_editor/'tree-config.json'))
    config.update(output=str(output),source_editor=str(source_editor),dataset_mode='identity_once',
        train_pairs_file=str(training_file),train_pairs_sha256=summary['train_sha256'],
        initialization='same original T5-base checkpoint; not fine-tuned from an old editor')
    write(output/'tree-config.json',config)
    print(json.dumps(summary),flush=True)
    return dict(name=name,source_editor=str(source_editor),editor=str(output),generic=generic,summary=summary)



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--editor',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--corpus',help='Dataset ID for a language-specific editor')
    p.add_argument('--model',help='The same original T5-base snapshot, not an edited checkpoint')
    p.add_argument('--device',default='cuda:0')
    stage=p.add_mutually_exclusive_group()
    stage.add_argument('--prepare-only',action='store_true')
    stage.add_argument('--train-only',action='store_true')
    args=p.parse_args()
    if args.train_only:
        train(args.output,args.model,args.device);return
    source=args.editor.resolve();config=read(source/'tree-config.json')
    generic=bool(config.get('datasets'))
    if not generic and not args.corpus:p.error('Specify --corpus for a language-specific editor')
    prepare(args.corpus or 'generic_upos',source,args.output,generic)
    if args.prepare_only:return
    train(args.output,args.model,args.device)


def train(output,model=None,device='cuda:0'):
    from types import SimpleNamespace
    from .identity_once_training import train_editor
    from .retained_pairs import filter_training
    c=read(output/'tree-config.json')
    if c.get('datasets'):
        from .generic_alternative_data import generic_data
        from .generic_tree_editor import summarize
        data={s:generic_data(output,s) for s in ('train','dev','test')}
        summary=lambda reports:summarize(reports,c['corpora'],c['systems'],c['seeds'])
    else:
        from .penn_adapters import load_data
        data={s:load_data(output,s) for s in ('train','dev','test')}
        data['train'],_=filter_training(data['train'],output/'train.jsonl')
        summary=None
    prepared=read(output/'PREPARED.json')
    args=SimpleNamespace(output=output,model=model or c.get('model','t5-base'),device=device,
        pos=c['pos'],systems=c['systems'],seeds=c['seeds'],seed=c.get('seed',1111),
        epochs=c.get('epochs',20),patience=c.get('patience',3),batch_size=c.get('batch_size',2),
        grad_accum=c.get('grad_accum',8),learning_rate=c.get('learning_rate',5e-5))
    train_editor(args,c,data,prepared['relations'],prepared['pos_tags'],summary=summary)


if __name__=='__main__':main()
