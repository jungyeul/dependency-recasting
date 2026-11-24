"""Shared Stanza POS tagging followed by tagged-Shift constrained TD/BU parsing."""
import argparse,fcntl,json,os,sys
from pathlib import Path
from .common import ROOT,read_json,write_json,sha256,check_config
from . import __main__ as runner
from .constraints import write_spec


def ensure_tagged(spec):
    from stanza.models.constituency import tree_reader
    out=Path(spec['out']);pos=out/'pos';data=out/'data';data.mkdir(exist_ok=True)
    with (data/'.tagging.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ready=read_json(pos/'ready.json')
        if ready.get('smoke') or ready['status']!='complete':raise ValueError('A full trained POS tagger is required')
        inputs=dict(pos_ready_sha256=sha256(pos/'ready.json'),source={s:sha256(Path(p)) for s,p in spec['prepared'].items()})
        marker=data/'POS_INPUT.json'
        if marker.exists():
            previous=read_json(marker)
            if previous['inputs']!=inputs:raise ValueError('The shared tagging condition changed')
            for name,digest in previous['artifacts'].items():
                if sha256(data/name)!=digest:raise ValueError('A cached tagged treebank changed')
            return data
        for split,path in spec['prepared'].items():
            cached=pos/(split+'.predicted.jsonl')
            if sha256(cached)!=ready['artifacts'][cached.name]:raise ValueError('The shared POS predictions changed')
            with cached.open() as stream:predictions=[json.loads(line) for line in stream]
            trees=tree_reader.read_treebank(path)
            if len(trees)!=len(predictions):raise ValueError('POS/tree sentence alignment changed')
            for tree,row in zip(trees,predictions,strict=True):
                points=list(tree.yield_preterminals());tokens=row['tokens']
                if [p.children[0].label for p in points]!=[x[0] for x in tokens]:raise ValueError('POS/tree word alignment changed')
                for point,(_,tag) in zip(points,tokens,strict=True):point.label=tag
            (data/(split+'.mrg')).write_text(''.join(format(tree,'O')+'\n' for tree in trees))
        write_spec(data/'train.mrg',data/'dependency_constraints.json')
        write_json(data/'preparation.json',dict(inputs=inputs,training_retagging='in-sample',pos_prediction_actions=False))
        artifacts={p.name:sha256(p) for p in data.iterdir() if p.name.endswith(('.mrg','.json'))}
        write_json(marker,dict(inputs=inputs,artifacts=artifacts,pos='shared predicted XPOS; POS actions absent',training_retagging='in-sample'))
        return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--stage',choices=['prepare','pos','bu','td','all'],default='all')
    p.add_argument('--dataset');p.add_argument('--lang')
    p.add_argument('--shared-pos-cache',type=Path)
    for split in ['train','dev','test']:p.add_argument('--'+split,type=Path)
    p.add_argument('--out',type=Path);p.add_argument('--bert-model')
    p.add_argument('--pretrain',type=Path);p.add_argument('--charlm-forward',type=Path);p.add_argument('--charlm-backward',type=Path)
    p.add_argument('--stanza',type=Path,default=ROOT.parent/'stanza')
    p.add_argument('--device',default='cuda:0');p.add_argument('--memory-gib',type=float)
    a=p.parse_args()
    sys.path.insert(0,str(a.stanza.resolve()))
    if a.stage=='prepare':
        if not all(getattr(a,k) for k in ['dataset','lang','train','dev','test','out','bert_model','pretrain']):
            p.error('prepare requires dataset, lang, train/dev/test, out, bert-model and pretrain')
        out=a.out.resolve();sources={split:getattr(a,split).resolve() for split in ['train','dev','test']}
        runner.prepare(sources,out/'gold_data','xpos')
        spec=dict(dataset=a.dataset,lang=a.lang,out=str(out),sources={k:str(v) for k,v in sources.items()},
            prepared={split:str(out/'gold_data'/(split+'.mrg')) for split in sources},transformer=a.bert_model,
            resources=dict(pretrain=str(a.pretrain.resolve()),forward_charlm=str(a.charlm_forward.resolve()) if a.charlm_forward else None,
                backward_charlm=str(a.charlm_backward.resolve()) if a.charlm_backward else None),
            parser=dict(seed=1111,epochs=10,epoch_size=0,batch_size=4,eval_batch_size=16,hidden_size=256,
                learning_rate=.001,transformer_learning_rate=.00002,full_transformer_finetuning=True),
            pos=dict(seed=1111,max_steps=50000,eval_interval=100,patience=3000,transformer_finetuning=False))
        if a.shared_pos_cache:spec['shared_pos_cache']=str(a.shared_pos_cache.resolve())
        check_config(a.spec,spec);return
    spec=read_json(a.spec);out=Path(spec['out']);out.mkdir(parents=True,exist_ok=True)

    if a.stage in ['pos','all']:
        if spec.get('shared_pos_cache'):
            command=['-m','pipeline.import_pos','--spec',a.spec,'--source',spec['shared_pos_cache'],'--output',out/'pos']
        else:
            command=['-m','pipeline.shared_pos','--spec',a.spec,'--output',out/'pos','--device',a.device]
            if a.memory_gib:command+=['--memory-gib',a.memory_gib]
        runner.stage(command,out/'pos-training.log',argparse.Namespace(stanza=a.stanza))
        if a.stage=='pos':return
    ensure_tagged(spec)
    cfg=spec['parser']
    if cfg['seed']!=1111 or cfg['epochs']!=10 or cfg['epoch_size']!=0:raise ValueError('Expected the authorized seed-1111 ten-complete-pass run')
    args=argparse.Namespace(stanza=a.stanza,lang=spec['lang'],device=a.device,bert_model=spec['transformer'],
        bert_finetune=True,bert_learning_rate=cfg['transformer_learning_rate'],epochs=10,epoch_size=0,
        batch_size=cfg['batch_size'],eval_batch_size=cfg['eval_batch_size'],hidden_size=cfg['hidden_size'],learning_rate=cfg['learning_rate'])
    resources=['--no_retag']
    for key,flag in [('pretrain','--wordvec_pretrain_file'),('forward_charlm','--charlm_forward_file'),('backward_charlm','--charlm_backward_file')]:
        if spec['resources'].get(key):resources+=[flag,spec['resources'][key]]
    original=runner.stage
    def bounded(command,log,args):
        if command[:2]!=['-m','stanza.models.constituency.dependency_constrained_parser']:raise ValueError('Unexpected parser command')
        new=['-m','pipeline.parser_entry']
        if a.memory_gib:new+=['--memory-gib',a.memory_gib]
        original(new+['--']+command[2:],log,args)
    runner.stage=bounded
    for system in (['bu','td'] if a.stage=='all' else [a.stage]):
        leaf,common,scores=runner.train_parser(args,out,{s:Path(x) for s,x in spec['sources'].items()},'constrained',system,1111,resources,True)
        gradient=read_json(leaf/'models/BERT_GRADIENT.json')
        if not gradient.get('finite') or not gradient.get('nonzero'):raise ValueError('A nonzero finite transformer gradient was not recorded')
        write_json(leaf/'COMPLETE.json',dict(status='complete',dataset=spec['dataset'],system=system,seed=1111,epochs=10,
            pos_ready_sha256=sha256(out/'pos/ready.json'),tagged_inputs_sha256=sha256(out/'data/POS_INPUT.json'),
            input='word and shared predicted POS',pos_prediction_actions=False,full_transformer_finetuning=True,scores=scores))

if __name__=='__main__':main()
