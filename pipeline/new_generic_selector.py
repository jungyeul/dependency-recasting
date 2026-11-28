"""KEEP/REPLACE sequence selectors over a frozen, saved T5 proposer."""
from __future__ import annotations

DEVICE = 'cuda:0'
import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .common import configure_device, read_json, write_json, sha256, check_config
from .inference_penalty import PenaltyDecoder, SourceDecoder
from .pos_copy_t5 import POSCopyT5
from .pos_tags import UPOS
from .generic_selector_dependencies import model_metadata, model_fingerprint, wait_archives, wait_final
from .tree_linearization import FORMAT, relation_parts, skeleton, pos_yield, restore
from .data import read_tree
from .constraints import recover_without_fixing
from .ud_tree_editor import load_split, encode_rows, evaluate


def status(output, **record):
    record.update(pid=os.getpid(), updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json(output/'PROGRESS.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


def slots(tokens):
    stack, nodes, own = [], {}, 0
    for position, token in enumerate(tokens):
        if token.startswith('('):
            stack.append(dict(open=position,label=token[1:],depth=len(stack)))
        elif token.startswith(')'):
            node=stack.pop()
            if node['label']!=token[1:] or 'id' not in node:
                raise ValueError('Invalid paired label or projection without POS')
            node['close']=position
        else:
            own+=1
            if not stack or 'id' in stack[-1]:
                raise ValueError('A projection must have exactly one POS')
            node=stack[-1]
            node.update(id=own,pos=token)
            nodes[own]=node
    if stack or len(nodes)!=own:
        raise ValueError('Incomplete projection sequence')
    return [nodes[i] for i in range(1,own+1)]


def apply_edits(source,proposal,accepted):
    if skeleton(source)!=skeleton(proposal):
        raise ValueError('A proposer changed bracketing or POS')
    old,new=slots(source),slots(proposal)
    if len(old)!=len(accepted):
        raise ValueError('Expected one decision per word')
    result=list(source)
    for a,b,accept in zip(old,new,accepted,strict=True):
        if (a['open'],a['close'])!=(b['open'],b['close']):
            raise ValueError('Projection alignment changed')
        if relation_parts(a['label'])[1]!=relation_parts(b['label'])[1]:
            raise ValueError('A proposal changed PATH markers')
        if a['label']=='root':
            if b['label']!='root' or accept:
                raise ValueError('Root must be KEEP')
            continue
        if accept:
            result[a['open']]='('+b['label']
            result[a['close']]=')'+b['label']
    if skeleton(result)!=skeleton(source) or pos_yield(result)!=pos_yield(source):
        raise ValueError('A selector changed the source structure')
    return result


def load_data(editor,split):
    from .generic_alternative_data import generic_data
    return generic_data(editor,split)


@torch.inference_mode()
def features(model, rows, proposals, templates):
    if any(skeleton(r['source'])!=skeleton(p) for r,p in zip(rows,proposals)):
        raise ValueError('The frozen proposer changed source structure')
    tokenizer=model.tokenizer
    inputs=tokenizer.pad({'input_ids':[r['input_ids'] for r in rows]},padding=True,return_tensors='pt').to(DEVICE)
    n=max(len(p) for p in proposals)
    decoder=torch.full((len(rows),n),tokenizer.pad_token_id,dtype=torch.long,device=DEVICE)
    decoder_mask=torch.zeros_like(decoder)
    copied=torch.zeros_like(decoder)
    positions=torch.zeros((len(rows),max(len(r['pos']) for r in rows)),dtype=torch.long,device=DEVICE)
    lengths=torch.tensor([len(r['pos']) for r in rows],device=DEVICE)
    for i,(row,prop) in enumerate(zip(rows,proposals)):
        ids=tokenizer.convert_tokens_to_ids(prop)
        if tokenizer.unk_token_id in ids:
            raise ValueError('Unknown proposal token')
        if len(ids)>1:decoder[i,1:len(ids)]=torch.tensor(ids[:-1],device=DEVICE)
        decoder_mask[i,:len(ids)]=1
        count=0
        for t,token in enumerate(prop):
            copied[i,t]=count
            if not token.startswith(('(',')')):count+=1
        copied[i,len(ids):]=count
        positions[i,:len(row['copy_positions'])]=torch.tensor(row['copy_positions'],device=DEVICE)
    enc=model.backbone.encoder(**inputs,return_dict=True).last_hidden_state
    hidden=model.backbone.decoder(input_ids=decoder,attention_mask=decoder_mask,
        encoder_hidden_states=enc,encoder_attention_mask=inputs['attention_mask'],
        use_cache=False,return_dict=True).last_hidden_state
    logits=model.scores(hidden,enc,positions,copied,lengths).float().cpu()
    hidden=hidden.cpu().half()
    labels={label:i for i,label in enumerate(model.relations)}
    pos_ids={tag:i+1 for i,tag in enumerate(sorted(UPOS))}
    allowed={}
    for label in model.relations:
        base,mark=relation_parts(label)
        if base!='root':allowed.setdefault(mark,[]).append(model.action_index['('+label])
    records=[]
    for i,(row,prop) in enumerate(zip(rows,proposals)):
        old,new=slots(row['source']),slots(prop)
        template=templates[row['index']-1]
        proposal_tree=restore(prop,read_tree(row['predicted_tree']))
        converted,*_=recover_without_fixing(proposal_tree,template)
        if converted.heads!=row['heads']:
            raise ValueError('Frozen T5 changed dependency heads')
        gold={t.idx:t for t in template.tokens}
        categorical, numerical, mask, targets, delta, old_correct, new_correct=[],[],[],[],[],[],[]
        for a,b in zip(old,new,strict=True):
            word=a['id'];head=row['heads'][word]
            if relation_parts(a['label'])[0]!=row['relations'][word]:
                raise ValueError('Projection-to-word relation mapping differs from dependency recovery')
            is_edit=a['label']!=b['label'] and a['label']!='root'
            oc=(head==gold[word].head and row['relations'][word].split(':')[0]==gold[word].deprel.split(':')[0])
            nc=(head==gold[word].head and converted.deprels[word].split(':')[0]==gold[word].deprel.split(':')[0])
            if a['label']=='root':
                confidence=[0.,0.,0.,0.]
            else:
                candidates=torch.tensor(allowed[relation_parts(a['label'])[1]])
                scores=logits[i,a['open']].index_select(0,candidates)
                logp=scores.log_softmax(0)
                oi=(candidates==model.action_index['('+a['label']]).nonzero()[0,0]
                ni=(candidates==model.action_index['('+b['label']]).nonzero()[0,0]
                confidence=[float((scores[ni]-scores[oi]).clamp(-20,20)/10),
                            float(logp[ni].clamp_min(-20)/10),float(logp[oi].clamp_min(-20)/10),
                            float(-(logp.exp()*logp).sum()/max(1.,math.log(len(scores))))]
            head_pos=0 if head==0 else pos_ids[row['pos'][head-1]]
            head_label=labels[a['label']] if head==0 else labels[old[head-1]['label']]
            categorical.append([labels[a['label']],labels[b['label']],pos_ids[a['pos']],head_pos,head_label])
            numerical.append(confidence+[word/len(old),math.log1p(len(old))/6,a['depth']/10,(head-word)/len(old)])
            mask.append(is_edit);targets.append(int(is_edit and nc and not oc))
            delta.append(int(nc)-int(oc));old_correct.append(oc);new_correct.append(nc)
        opening=torch.tensor([a['open'] for a in old])
        records.append(dict(index=row['index'],source=row['source'],proposal=prop,
            hidden=hidden[i].index_select(0,opening).cpu().half(),
            cats=torch.tensor(categorical,dtype=torch.long),numeric=torch.tensor(numerical,dtype=torch.float32),
            mask=torch.tensor(mask,dtype=torch.bool),target=torch.tensor(targets,dtype=torch.long),
            delta=torch.tensor(delta,dtype=torch.int8),old_correct=torch.tensor(old_correct,dtype=torch.bool),
            new_correct=torch.tensor(new_correct,dtype=torch.bool)))
    return records


def prepare_cache(model,data,editor,output,split,batch_size):
    groups={}
    encode_rows(model.tokenizer,data)
    for name,(rows,baseline) in data['groups'].items():
        ordered=sorted(rows,key=lambda r:len(r['source']))
        directory=output/'features'/split/name
        directory.mkdir(parents=True,exist_ok=True)
        archive=None
        if split!='train':
            archive={r['sentence']:r['linearized'].split() for r in
                (json.loads(line) for line in (editor/'final'/split/name/'edited.jsonl').open())}
        result=[]
        size=batch_size
        for start in range(0,len(ordered),64):
            path=directory/f'chunk_{start:06d}.pt'
            if path.exists():
                chunk=torch.load(path,map_location='cpu',weights_only=True)
                if [x['index'] for x in chunk]!=[r['index'] for r in ordered[start:start+64]]:
                    raise ValueError('Feature cache row alignment changed')
                result.extend(chunk);continue
            block=ordered[start:start+64]
            chunk=[];offset=0
            while offset<len(block):
                batch=block[offset:offset+size]
                status(output,stage='prepare_'+split,group=name,completed=start+offset,total=len(ordered),batch_size=size)
                try:
                    props=([archive[r.get('local_index',r['index'])] for r in batch] if archive is not None
                           else PenaltyDecoder(model,0).generate_trees(batch,DEVICE,size))
                    chunk.extend(features(model,batch,props,data['templates']))
                    offset+=len(batch)
                except torch.cuda.OutOfMemoryError:
                    gc.collect();torch.cuda.empty_cache()
                    if size==1:raise
                    size=max(1,size//2)
                    status(output,stage='reduce_batch_size',split=split,group=name,batch_size=size)
            temporary=path.with_suffix('.tmp')
            torch.save(chunk,temporary);temporary.replace(path)
            result.extend(chunk)
        result.sort(key=lambda r:r['index'])
        if len(result)!=len(rows):
            raise ValueError('Feature coverage differs from frozen-proposer inputs')
        groups[name]=result
        total=data.get('group_totals',{}).get(name,data['total'])
        starting=100*sum(int(r['old_correct'].sum()) for r in result)/total
        if abs(starting-baseline['las'])>1e-6:
            raise ValueError(f'Selector counting differs from starting LAS: {starting} vs {baseline["las"]}')
        write_json(directory/'READY.json',dict(pairs=len(result),
            active_pairs=sum(bool(r['mask'].any()) for r in result),
            proposed_edits=sum(int(r['mask'].sum()) for r in result),
            beneficial_edits=sum(int(r['target'].sum()) for r in result),
            harmful_edits=sum(int(((r['delta']<0)&r['mask']).sum()) for r in result),
            initial_las=starting))
    return groups


class Selector(nn.Module):
    def __init__(self,relations,hidden_size):
        super().__init__()
        self.rel=nn.Embedding(relations,32)
        self.pos=nn.Embedding(len(UPOS)+1,16)
        self.project=nn.Sequential(nn.Linear(hidden_size+32*3+16*2+8,128),
                                   nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2))
        self.context=nn.LSTM(128,64,batch_first=True,bidirectional=True)
        self.classifier=nn.Linear(128,2)
    def forward(self,hidden,cats,numeric,lengths):
        inputs=torch.cat((hidden.float(),self.rel(cats[:,:,0]),self.rel(cats[:,:,1]),
                          self.pos(cats[:,:,2]),self.pos(cats[:,:,3]),self.rel(cats[:,:,4]),numeric),-1)
        packed=pack_padded_sequence(self.project(inputs),lengths.cpu(),batch_first=True,enforce_sorted=False)
        encoded,_=self.context(packed)
        padded,_=pad_packed_sequence(encoded,batch_first=True,total_length=hidden.shape[1])
        return self.classifier(padded)


def collate(examples):
    records=[r for r,w in examples]
    n=max(len(r['mask']) for r in records)
    d=records[0]['hidden'].shape[1]
    batch=dict(hidden=torch.zeros(len(records),n,d),cats=torch.zeros(len(records),n,5,dtype=torch.long),
        numeric=torch.zeros(len(records),n,8),mask=torch.zeros(len(records),n,dtype=torch.bool),
        target=torch.zeros(len(records),n,dtype=torch.long),
        lengths=torch.tensor([len(r['mask']) for r in records],dtype=torch.long),
        weight=torch.tensor([w for r,w in examples]))
    for i,r in enumerate(records):
        size=len(r['mask'])
        for key in ('hidden','cats','numeric','mask','target'):batch[key][i,:size]=r[key]
    return batch


@torch.inference_mode()
def probabilities(model,groups):
    model.eval()
    results={}
    for name,records in groups.items():
        by_index={}
        for start in range(0,len(records),32):
            batch_records=records[start:start+32]
            b=collate([(r,1.) for r in batch_records])
            p=model(b['hidden'],b['cats'],b['numeric'],b['lengths']).softmax(-1)[:,:,1]
            for row,values in zip(batch_records,p):
                by_index[row['index']]=values[:len(row['mask'])].clone()
        results[name]=by_index
    return results


def development_curve(groups,probs,data,thresholds):
    curve=[]
    for threshold in thresholds:
        scores={};edits=0
        for name,records in groups.items():
            baseline=data['groups'][name][1]['las']
            total=data.get('group_totals',{}).get(name,data['total'])
            change=0
            for r in records:
                accept=r['mask']&(probs[name][r['index']]>=threshold)
                change+=int(r['delta'][accept].sum())
                edits+=int(accept.sum())
            scores[name]=baseline+100*change/total
        curve.append(dict(threshold=None if math.isinf(threshold) else threshold,
            mean_dev_las=statistics.mean(scores.values()),relation_changes=edits,runs=scores))
    return max(curve,key=lambda r:(round(r['mean_dev_las'],10),-r['relation_changes'],
                                   math.inf if r['threshold'] is None else r['threshold'])),curve


def train_selector(groups,dev_groups,data,output,relations,hidden_size,epochs,patience,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=Selector(relations,hidden_size)
    active={name:[r for r in records if r['mask'].any()] for name,records in groups.items()}
    active={name:records for name,records in active.items() if records}
    count=sum(len(records) for records in active.values())
    if not count:
        selection=dict(threshold=None,mean_dev_las=statistics.mean(v[1]['las'] for v in data['groups'].values()),
                       relation_changes=0,epoch=0,selection_split='dev',test_used_for_selection=False,
                       reason='No training proposals differed from the source; KEEP is the only observed action')
        write_json(output/'TRAINING_DATA.json',dict(all_pairs={k:len(v) for k,v in groups.items()},
            active_pairs={},KEEP=0,REPLACE=0,reason=selection['reason'],t5_training_proposals='in-sample, not cross-fitted'))
        torch.save(dict(state=model.state_dict(),relations=relations,hidden_size=hidden_size,seed=seed),output/'best_selector.pt')
        write_json(output/'SELECTION.json',selection)
        write_json(output/'history.json',[])
        return model,selection,[]
    languages=sorted({name.split('/')[0] for name in groups})
    active_groups=Counter(name.split('/')[0] for name in active)
    examples=[(r,count/(len(languages)*active_groups[name.split('/')[0]]*len(records)))
              for name,records in active.items() for r in records]
    write_json(output/'LANGUAGE_WEIGHTING.json',dict(weighting='equal language; equal active TD/BU groups within language',
        languages=languages,active_groups=dict(active_groups),
        pairs_per_language={lang:sum(len(rows) for name,rows in groups.items() if name.split('/')[0]==lang) for lang in languages},
        active_pairs_per_language={lang:sum(len(rows) for name,rows in active.items() if name.split('/')[0]==lang) for lang in languages}))

    pos=sum(int(r['target'][r['mask']].sum()) for r,w in examples)
    total=sum(int(r['mask'].sum()) for r,w in examples)
    neg=total-pos
    weights=torch.tensor([total/(2*max(1,neg)),total/(2*max(1,pos))])
    write_json(output/'TRAINING_DATA.json',dict(all_pairs={k:len(v) for k,v in groups.items()},
        active_pairs={k:len(v) for k,v in active.items()},KEEP=neg,REPLACE=pos,
        supervision='REPLACE only if the proposal fixes LAS on a correct-head edge; otherwise KEEP',
        t5_training_proposals='in-sample generic-T5 predictions on its retained identity-once training pairs; not cross-fitted',
        selector_inputs='frozen T5 decoder states, original/proposed labels, predicted UPOS and head UPOS, confidence and source structural features',
        class_weights=weights.tolist(),test_used_for_training=False,development_used_for_training=False))
    loader=DataLoader(examples,batch_size=16,shuffle=True,collate_fn=collate,num_workers=0)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    thresholds=[i/20 for i in range(21)]+[math.inf]
    best_rank=None;best_epoch=0;history=[]
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0.
        for b in loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(b['hidden'],b['cats'],b['numeric'],b['lengths'])
            loss=nn.functional.cross_entropy(logits.transpose(1,2),b['target'],weight=weights,reduction='none')
            per=(loss*b['mask']).sum(1)/b['mask'].sum(1).clamp_min(1)
            objective=(per*b['weight']).mean()
            if not torch.isfinite(objective):raise FloatingPointError('Nonfinite selector loss')
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();loss_sum+=float(objective)
        probs=probabilities(model,dev_groups)
        selected,curve=development_curve(dev_groups,probs,data,thresholds)
        rank=(round(selected['mean_dev_las'],10),-selected['relation_changes'],
              math.inf if selected['threshold'] is None else selected['threshold'])
        if best_rank is None or rank>best_rank:
            best_rank=rank;best_epoch=epoch
            torch.save(dict(state=model.state_dict(),relations=relations,hidden_size=hidden_size,seed=seed),
                       output/'best_selector.pt')
            write_json(output/'SELECTION.json',dict(selected,epoch=epoch,selection_split='dev',
                test_used_for_selection=False,meaning='threshold null means keep all source labels'))
        record=dict(epoch=epoch,loss=loss_sum/len(loader),best_epoch=best_epoch,**selected)
        history.append(record);write_json(output/'history.json',history)
        write_json(output/'latest_dev_curve.json',curve)
        status(output,stage='train_selector',**record)
        if epoch-best_epoch>=patience:break
    saved=torch.load(output/'best_selector.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['state']);model.eval()
    return model,read_json(output/'SELECTION.json'),history


class DecisionsDecoder:
    def __init__(self,records,probs,threshold):
        self.tokens={}
        for r in records:
            accept=r['mask']&(probs[r['index']]>=threshold)
            self.tokens[r['index']]=apply_edits(r['source'],r['proposal'],accept.tolist())
    def generate_trees(self,rows,device,batch_size):
        return [self.tokens[r['index']] for r in rows]


def export_selected(model,groups,data,selection,output,split):
    probs=probabilities(model,groups)
    threshold=math.inf if selection['threshold'] is None else selection['threshold']
    reports={}
    for name,records in groups.items():
        decoder=DecisionsDecoder(records,probs[name],threshold)
        reports.update(evaluate(decoder,dict(data,groups={name:data['groups'][name]}),
                                'cpu',32,output/'final'/split))
        decisions=[]
        for r in records:
            accepted=r['mask']&(probs[name][r['index']]>=threshold)
            decisions.append(dict(sentence=r['index'],decisions=['REPLACE' if v else 'KEEP' for v in accepted.tolist()],
                p_replace=probs[name][r['index']].tolist()))
        folder=output/'final'/split/name
        (folder/'decisions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in decisions))
    expected,_=development_curve(groups,probs,data,[threshold])
    actual=statistics.mean(r['las_after'] for r in reports.values())
    if abs(actual-expected['mean_dev_las'])>1e-6:
        raise ValueError('Fast selector counts differ from actual dependency evaluation')
    return reports


def load_proposer(editor):
    tokenizer=AutoTokenizer.from_pretrained(editor/'tokenizer',local_files_only=True)
    model=POSCopyT5.load(editor/'best_model',tokenizer).to(DEVICE).eval()
    model.requires_grad_(False)
    return model


def smoke(model,data,output,batch_size):
    name=next(iter(data['groups']));rows=data['groups'][name][0][:4]
    encode_rows(model.tokenizer,dict(data,groups={name:(rows,data['groups'][name][1])}))
    props=PenaltyDecoder(model,0).generate_trees(rows,DEVICE,min(batch_size,len(rows)))
    records=features(model,rows,props,data['templates'])
    for record,row in zip(records,rows):
        keep=apply_edits(record['source'],record['proposal'],[False]*len(record['mask']))
        replace=apply_edits(record['source'],record['proposal'],record['mask'].tolist())
        if keep!=record['source'] or replace!=record['proposal']:
            raise ValueError('KEEP/REPLACE did not reproduce its specified choice')
        for tokens in (keep,replace):
            recovered,*_=recover_without_fixing(restore(tokens,read_tree(row['predicted_tree'])),
                                                data['templates'][row['index']-1])
            if recovered.heads!=row['heads']:raise ValueError('A selector smoke changed heads')
    probe=Selector(len(model.relations),model.backbone.config.d_model)
    examples=[(r,1.) for r in records]
    b=collate(examples)
    logits=probe(b['hidden'],b['cats'],b['numeric'],b['lengths'])
    valid=b['mask']
    loss=nn.functional.cross_entropy(logits.transpose(1,2),b['target'],reduction='none')
    objective=(loss*valid).sum()/valid.sum().clamp_min(1) if valid.any() else logits.sum()
    objective.backward()
    if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in probe.parameters()):
        raise ValueError('The selector did not receive finite training gradients')
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('Selector training propagated gradients into the frozen proposer')
    write_json(output/'SMOKE.json',dict(status='passed',sampled=len(rows),keep_copies_source=True,
        replace_copies_proposal=True,structure_and_heads_fixed=True,frozen_t5_has_no_gradients=True))
    status(output,stage='smoke_passed',sampled=len(rows))


def main():
    global DEVICE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--editor',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu-batch-size',type=int,default=4)
    parser.add_argument('--memory-gib',type=float, default=None)
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--seed',type=int,default=1111)
    parser.add_argument('--smoke-only',action='store_true')
    parser.add_argument('--device', default='cuda:0')
    args=parser.parse_args()
    DEVICE=configure_device(args.device,args.memory_gib)
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    original=model_metadata(args.editor)
    config=dict(format=FORMAT,method='frozen-T5 KEEP/REPLACE sequence selector',
        editor=str(args.editor),seed=args.seed,epochs=args.epochs,patience=args.patience,
        initialization='existing generic best T5; frozen proposer, one new pooled BiLSTM selector',
        selector_training_device='CPU',proposer_device=DEVICE,proposer_weights_trained=False,
        supervision='accept only beneficial coarse-LAS label changes; wrong-head edges KEEP',
        training_proposals='generic T5 only; in-sample, not cross-fitted',training_language_weighting='equal',threshold_selection='equal-language macro development LAS across TD/BU',
        retained_pairs_sha256=sha256(args.editor/'train.jsonl'),
        data_adapter_sha256=sha256(Path(__file__).with_name('generic_alternative_data.py')),
        source_config_sha256=sha256(args.editor/'tree-config.json'),
        source_checkpoint_sha256=model_fingerprint(args.editor),module_sha256=sha256(Path(__file__)))
    check_config(args.output/'CONFIG.json',config)
    if (args.output/'COMPLETE.json').exists():return
    status(args.output,stage='load_frozen_proposer')
    model=load_proposer(args.editor)
    write_json(args.output/'FEATURE_SPACE.json',dict(relations=list(model.relations),
        hidden_size=model.backbone.config.d_model,source_config_sha256=sha256(args.editor/'tree-config.json'),
        source_checkpoint_sha256=model_fingerprint(args.editor)))
    data=load_data(args.editor,'train')
    write_json(args.output/'RETAINED_PAIR_AUDIT.json',data['retained_pair_audit'])
    if not (args.output/'SMOKE.json').exists():
        smoke(model,data,args.output,args.gpu_batch_size)
    if args.smoke_only:return
    dev=load_data(args.editor,'dev')
    wait_archives(args.editor,'dev',dev['groups'])
    train_groups={};dev_groups={}
    cfg=read_json(args.editor/'tree-config.json')
    for corpus in cfg['corpora']:
        def only_language(split):
            return dict(split,groups={k:v for k,v in split['groups'].items() if k.startswith(corpus+'/')})
        train_groups.update(prepare_cache(model,only_language(data),args.editor,args.output,'train',args.gpu_batch_size))
        dev_groups.update(prepare_cache(model,only_language(dev),args.editor,args.output,'dev',args.gpu_batch_size))
    for name,records in dev_groups.items():
        actual=100*sum(int(r['new_correct'].sum()) for r in records)/dev.get('group_totals',{}).get(name,dev['total'])
        if abs(actual-original['dev']['runs'][name]['las_after'])>1e-6:
            raise ValueError('The reused development proposals differ from the saved T5 results')
    relations=len(model.relations);hidden_size=model.backbone.config.d_model
    del model,data
    gc.collect();torch.cuda.empty_cache()
    status(args.output,stage='begin_selector_training')
    selector,selection,history=train_selector(train_groups,dev_groups,dev,args.output,relations,hidden_size,
                                             args.epochs,args.patience,args.seed)
    dev_scores=export_selected(selector,dev_groups,dev,selection,args.output,'dev')
    if abs(statistics.mean(r['las_after'] for r in dev_scores.values())-selection['mean_dev_las'])>1e-6:
        raise ValueError('Selected development score changed during export')
    del train_groups,dev_groups,dev
    gc.collect()
    status(args.output,stage='prepare_selected_test',threshold=selection['threshold'])
    original=wait_final(args.editor)
    model=load_proposer(args.editor)
    test=load_data(args.editor,'test')
    wait_archives(args.editor,'test',test['groups'])
    test_groups=prepare_cache(model,test,args.editor,args.output,'test',args.gpu_batch_size)
    for name,records in test_groups.items():
        actual=100*sum(int(r['new_correct'].sum()) for r in records)/test.get('group_totals',{}).get(name,test['total'])
        if abs(actual-original['test']['runs'][name]['las_after'])>1e-6:
            raise ValueError('Reused test proposals differ from saved T5 results')
    del model
    gc.collect();torch.cuda.empty_cache()
    test_scores=export_selected(selector,test_groups,test,selection,args.output,'test')
    comparison={name:dict(r,ordinary_t5_las=original['test']['runs'][name]['las_after'],
        gain_over_ordinary_t5_pp=r['las_after']-original['test']['runs'][name]['las_after'])
        for name,r in test_scores.items()}
    from .generic_tree_editor import summarize
    import csv,io
    cfg=read_json(args.editor/'tree-config.json')
    summaries=dict(dev=summarize(dev_scores,cfg['corpora'],cfg['systems'],cfg['seeds']),test=summarize(test_scores,cfg['corpora'],cfg['systems'],cfg['seeds']))
    write_json(args.output/'SUMMARY.json',summaries)
    table=[dict(corpus=name.split('/')[0],group='/'.join(name.split('/')[1:]),initial_las=r['las_before'],generic_t5_las=r['ordinary_t5_las'],generic_selector_las=r['las_after'],delta_initial_pp=r['delta_las_pp'],gain_over_generic_t5_pp=r['gain_over_ordinary_t5_pp'],head_changes=r['head_changes']) for name,r in comparison.items()]
    write_json(args.output/'comparison.json',dict(selection=selection,test=table,summary=summaries['test']))
    text=io.StringIO();writer=csv.DictWriter(text,fieldnames=list(table[0]),delimiter='\t');writer.writeheader();writer.writerows(table)
    (args.output/'comparison.tsv').write_text(text.getvalue())
    write_json(args.output/'COMPLETE.json',dict(status='complete',format=FORMAT,configuration=config,
        selection=selection,epochs_completed=len(history),training=read_json(args.output/'TRAINING_DATA.json'),
        dev=dev_scores,test=comparison,smoke=read_json(args.output/'SMOKE.json')))
    status(args.output,stage='complete',threshold=selection['threshold'],
           mean_test_las=statistics.mean(r['las_after'] for r in test_scores.values()))


if __name__=='__main__':
    main()
