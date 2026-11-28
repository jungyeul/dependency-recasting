"""Train one language's KEEP/REPLACE selector from frozen generic-T5 features."""
from pathlib import Path
import argparse,gc,json,math,statistics,time
import torch
from . import generic_keep_replace_selector as core
from .common import read_json,write_json,check_config,sha256
from .generic_selector_dependencies import model_fingerprint
from .generic_alternative_data import generic_data


def cached_groups(cache,data,editor,split):
    offset=data['cache_index_offset'];groups={}
    final=read_json(editor/'COMPLETE.json')
    for name,(rows,baseline) in data['groups'].items():
        folder=cache/'features'/split/name
        ready=read_json(folder/'READY.json')
        by_index={r['index']:r for r in rows};records=[]
        for p in sorted(folder.glob('chunk_*.pt')):
            for r in torch.load(p,map_location='cpu',weights_only=True):
                local=r['index']-offset
                if local not in by_index:raise ValueError('Feature occurrence absent from retained training data')
                row=by_index[local]
                if r['source']!=row['source']:raise ValueError('Shared-cache source differs from the language dataset')
                if len(r['source'])!=len(r['proposal']) or core.skeleton(r['source'])!=core.skeleton(r['proposal']):
                    raise ValueError('Cached generic proposal changed structure')
                records.append(dict(r,index=local))
        if len(records)!=len(rows) or len(records)!=ready['pairs'] or len({r['index'] for r in records})!=len(rows):
            raise ValueError('Shared feature coverage changed')
        total=data['group_totals'][name]
        before=100*sum(int(r['old_correct'].sum()) for r in records)/total
        if abs(before-baseline['las'])>1e-6:raise ValueError('Cached source LAS differs after local-index conversion')
        if split!='train':
            after=100*sum(int(r['new_correct'].sum()) for r in records)/total
            if abs(after-final[split]['runs'][name]['las_after'])>1e-6:
                raise ValueError('Shared features differ from the selected generic T5 predictions')
        groups[name]=sorted(records,key=lambda r:r['index'])
    return groups


def wait_features(cache,corpus,split,output):
    missing=[str(cache/'features'/split/corpus/system/'seed_1111/READY.json')
             for system in ['td','bu']
             if not (cache/'features'/split/corpus/system/'seed_1111/READY.json').exists()]
    if missing:raise FileNotFoundError('Complete generic-selector feature preparation first: '+', '.join(missing))


def smoke_cached(groups,data,output,relations,hidden_size):
    examples=[]
    for name,records in groups.items():
        for r in records[:2]:
            row=next(x for x in data['groups'][name][0] if x['index']==r['index'])
            keep=core.apply_edits(r['source'],r['proposal'],[False]*len(r['mask']))
            change=core.apply_edits(r['source'],r['proposal'],r['mask'].tolist())
            assert keep==r['source'] and change==r['proposal']
            for tokens in [keep,change]:
                tree=core.restore(tokens,core.read_tree(row['predicted_tree']))
                recovered,*_=core.recover_without_fixing(tree,data['templates'][row['index']-1])
                assert recovered.heads==row['heads']
            examples.append((r,1.))
    b=core.collate(examples);model=core.Selector(relations,hidden_size)
    logits=model(b['hidden'],b['cats'],b['numeric'],b['lengths'])
    objective=torch.nn.functional.cross_entropy(logits.transpose(1,2),b['target'],reduction='none')
    loss=(objective*b['mask']).sum()/b['mask'].sum().clamp_min(1) if b['mask'].any() else logits.sum()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.parameters())
    write_json(output/'SMOKE.json',dict(status='passed',source_and_proposal_roundtrip=True,
        heads_brackets_POS_fixed=True,finite_selector_gradients=True,shared_cache_index_alignment=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--editor',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--corpus',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--patience',type=int,default=10)
    p.add_argument('--seed',type=int,default=1111)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    source=read_json(args.editor/'COMPLETE.json');cache_config=read_json(args.cache/'CONFIG.json')
    assert cache_config['editor']==str(args.editor)
    assert cache_config['source_config_sha256']==sha256(args.editor/'tree-config.json')
    assert cache_config['source_checkpoint_sha256']==model_fingerprint(args.editor)
    relations=len(read_json(args.editor/'best_model/copy.json')['relations'])
    hidden_size=read_json(args.editor/'best_model/t5/config.json')['d_model']
    config=dict(method='language-specific KEEP/REPLACE on generic T5 proposals',editor=str(args.editor),
        corpus=args.corpus,shared_feature_cache=str(args.cache),seed=args.seed,epochs=args.epochs,patience=args.patience,
        source_checkpoint_sha256=model_fingerprint(args.editor),source_config_sha256=sha256(args.editor/'tree-config.json'),
        module_sha256=sha256(Path(__file__)),training_proposals='in-sample frozen generic T5; same retained training occurrences',
        supervision='REPLACE only for beneficial label changes on correct-head edges',
        selection='mean TD/BU development LAS for this language only',training_device='CPU',test_used_for_selection=False)
    check_config(args.output/'CONFIG.json',config)
    if (args.output/'COMPLETE.json').exists():return
    core.status(args.output,stage='load_cached_train_dev',corpus=args.corpus)
    train=generic_data(args.editor,'train',args.corpus);dev=generic_data(args.editor,'dev',args.corpus)
    write_json(args.output/'RETAINED_PAIR_AUDIT.json',train['retained_pair_audit'])
    groups=cached_groups(args.cache,train,args.editor,'train');dev_groups=cached_groups(args.cache,dev,args.editor,'dev')
    smoke_cached(groups,train,args.output,relations,hidden_size)
    core.status(args.output,stage='begin_selector_training',corpus=args.corpus)
    model,selection,history=core.train_selector(groups,dev_groups,dev,args.output,relations,hidden_size,args.epochs,args.patience,args.seed)
    dev_scores=core.export_selected(model,dev_groups,dev,selection,args.output,'dev')
    del groups,dev_groups,train,dev;gc.collect()
    wait_features(args.cache,args.corpus,'test',args.output)
    test=generic_data(args.editor,'test',args.corpus);test_groups=cached_groups(args.cache,test,args.editor,'test')
    test_scores=core.export_selected(model,test_groups,test,selection,args.output,'test')
    comparison={name:dict(r,ordinary_t5_las=source['test']['runs'][name]['las_after'],
        gain_over_ordinary_t5_pp=r['las_after']-source['test']['runs'][name]['las_after']) for name,r in test_scores.items()}
    write_json(args.output/'COMPLETE.json',dict(status='complete',configuration=config,selection=selection,
        epochs_completed=len(history),training=read_json(args.output/'TRAINING_DATA.json'),
        dev=dev_scores,test=comparison,smoke=read_json(args.output/'SMOKE.json')))
    core.status(args.output,stage='complete',corpus=args.corpus,
        mean_test_las=statistics.mean(r['las_after'] for r in comparison.values()))


if __name__=='__main__':main()
