"""Train a separate Stanza XPOS tagger and cache word-only predictions for parsing."""
import argparse,json,math,os,random,time
from pathlib import Path
from .common import sha256 as digest,read_json as read,write_json as write,check_config

def now():
    from datetime import datetime,timezone
    return datetime.now(timezone.utc).isoformat()

def document(sentences, labeled):
    from stanza.models.common.doc import Document
    return Document([[dict(id=i, text=word, **({'xpos': tag} if labeled else {}))
                      for i, (word, tag) in enumerate(sentence, 1)] for sentence in sentences])


def predict(trainer, sentences, pretrain=None, batch_size=64, strict=False):
    """Prediction documents contain words only, including when retagging train."""
    import torch
    from stanza.models.pos.data import Dataset
    from stanza.models.common import utils
    data = Dataset(document(sentences, False), trainer.args, pretrain, vocab=trainer.vocab,
                   evaluation=True, sort_during_eval=True)
    predictions, indices = [], []
    with torch.no_grad():
        for batch in data.to_length_limited_loader(batch_size, 5000):
            if any(batch[i] is not None for i in (4, 5, 6)):
                raise ValueError('Gold labels leaked into POS inference')
            predictions.extend(trainer.predict(batch))
            indices.extend(batch[-1])
    predictions = utils.unsort(predictions, indices)
    if len(predictions) != len(sentences):
        raise ValueError('POS prediction sentence count changed')
    tags = []
    for sent, pred in zip(sentences, predictions, strict=True):
        if len(sent) != len(pred):
            raise ValueError('POS prediction token count changed')
        current = [row[1] for row in pred]
        if strict and any(not tag or tag in ('_', '<PAD>', '<UNK>', '<EMPTY>', '<ROOT>') for tag in current):
            raise ValueError(f'POS tagger produced an invalid XPOS tag: {current}')
        tags.append(current)
    return tags


def accuracy(sentences, tags):
    total = sum(map(len, sentences))
    matched = sum(gold == predicted for sent, pred in zip(sentences, tags, strict=True)
                  for (_, gold), predicted in zip(sent, pred, strict=True))
    return dict(tokens=total, matched=matched, accuracy=100 * matched / total)


def rng_state(torch, np):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state, torch, np):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])


def save_torch(value, path, torch):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--max-steps',type=int,default=50000)
    parser.add_argument('--eval-interval',type=int,default=100)
    parser.add_argument('--patience',type=int,default=3000)
    parser.add_argument('--memory-gib',type=float)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    import numpy as np
    import torch
    from stanza.models import tagger
    from stanza.models.common import utils
    from stanza.models.pos.trainer import Trainer
    from stanza.models.constituency import tree_reader
    spec=read(args.spec);args.corpus=spec['dataset'];folder=args.output
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);utils.set_random_seed(1111)
    if args.memory_gib and args.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(args.memory_gib*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    data={};ids={};sources={}
    for split in ('train','dev','test'):
        path=Path(spec['prepared'][split]);sources[split]=digest(path)
        trees=tree_reader.read_treebank(str(path))
        data[split]=[[(p.children[0].label,p.label) for p in tree.yield_preterminals()] for tree in trees]
        ids[split]=[f"{args.corpus}-{split}-{i+1}" for i in range(len(trees))]
    if args.smoke:
        data={split:rows[:12] for split,rows in data.items()};ids={split:rows[:12] for split,rows in ids.items()}
    for split in ('train','dev','test'):
        path=folder/f'{split}.gold.conllu'
        if not path.exists():
            with path.open('w') as out:
                for sid,sentence in zip(ids[split],data[split],strict=True):
                    out.write('# sent_id = '+sid+'\n')
                    for i,(word,tag) in enumerate(sentence,1):
                        if '\t' in word or '\n' in word:raise ValueError('Invalid word boundary in POS data')
                        out.write('\t'.join([str(i),word,'_','_',tag,'_','_','_','_','_'])+'\n')
                    out.write('\n')
    flags=['--lang',spec['lang'],'--shorthand',spec['lang']+'_'+args.corpus,
        '--seed','1111','--device',args.device,'--augment_nopunct','0',
        '--bert_model',spec['transformer'],'--no_bert_finetune',
        '--max_steps',str(args.max_steps),'--max_steps_before_stop',str(args.patience),
        '--fix_eval_interval','--eval_interval',str(args.eval_interval),'--batch_size','64',
        '--save_dir',str(folder),'--save_name','best.pt',
        '--train_file',str(folder/'train.gold.conllu'),'--eval_file',str(folder/'dev.gold.conllu')]
    resources=spec['resources']
    if resources.get('pretrain'):flags+=['--wordvec_pretrain_file',resources['pretrain']]
    else:flags+=['--no_pretrain']
    if resources.get('forward_charlm') and resources.get('backward_charlm'):
        flags+=['--charlm','--charlm_forward_file',resources['forward_charlm'],'--charlm_backward_file',resources['backward_charlm']]
    config=tagger.parse_args(flags);pretrain=tagger.load_pretrain(config)
    config['word_cutoff']=utils.update_word_cutoff(pretrain,config['word_cutoff'])
    settings=dict(corpus=args.corpus,seed=1111,max_steps=args.max_steps,config=config,sources=sources,
        source_spec_sha256=digest(args.spec),worker_sha256=digest(Path(__file__)),train_retagging='in-sample from frozen full-train tagger',
        selection='highest development XPOS accuracy; earliest tie',boundaries='supplied sentences and tokens',
        input='words only at inference; all POS labels masked',smoke=args.smoke)
    check_config(folder/'config.json',settings)
    if (folder/'ready.json').exists():return
    run_path=folder/'run.json';write(run_path,dict(settings=settings,status='running',started_at_utc=now()))
    vocab,datasets,batches=tagger.load_training_data(config,pretrain)
    trainer=Trainer(args=config,vocab=vocab,pretrain=pretrain,device=args.device)
    last=folder/'last.pt'
    first, best_epoch, best_score, step, best_step, anchor, second = 1, 0, -1., 0, 0, 0, False
    def switch_optimizer():
        trainer.optimizers = utils.get_split_optimizer('amsgrad', trainer.model, lr=config['lr'],
            betas=(0.9, config['beta2']), eps=1e-6, weight_decay=config['second_weight_decay'])
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['settings'] != settings:
            raise ValueError('POS checkpoint settings changed')
        trainer.model.load_state_dict(saved['model'])
        second = saved['second_optimizer']
        if second:
            switch_optimizer()
        for name, optimizer in trainer.optimizers.items():
            optimizer.load_state_dict(saved['optimizers'][name])
        first, best_epoch, best_score = saved['epoch'] + 1, saved['best_epoch'], saved['best_score']
        step, best_step, anchor = saved['step'], saved['best_step'], saved['anchor']
        restore_rng(saved['rng'], torch, np)
        del saved
    print(json.dumps(dict(event='pos_start', corpus=args.corpus, first_epoch=first,
                         train_sentences=len(data['train']), max_steps=50000, seed=1111)), flush=True)
    cap, interval = (2, 1) if args.smoke else (args.max_steps, args.eval_interval)
    stopping = None
    epoch = first - 1
    while step < cap and stopping is None:
        epoch += 1
        started, losses, seen = time.monotonic(), [], 0
        for i, batch in enumerate(batches):
            step += 1
            loss = trainer.update(batch)
            if not math.isfinite(loss):
                raise ValueError('Non-finite POS loss')
            losses.append(loss)
            seen += len(batch[-1])
            if i % 100 == 0:
                print(json.dumps(dict(epoch=epoch, batch=i, step=step, loss=loss)), flush=True)
            if step % interval == 0 or step == cap:
                dev = accuracy(data['dev'], predict(trainer, data['dev'], pretrain))
                if dev['accuracy'] > best_score:
                    best_epoch, best_score, best_step, anchor = epoch, dev['accuracy'], step, step
                    selected = folder / f'best-step-{best_step:06d}.pt'
                    temporary = selected.with_suffix('.pt.tmp')
                    trainer.save(str(temporary))
                    if not temporary.is_file():
                        raise RuntimeError('Stanza did not save the POS checkpoint')
                    os.replace(temporary, selected)
                write(folder / 'updates' / f'{step:06d}.json', dict(step=step, epoch=epoch,
                    dev=dev, best_step=best_step, best_epoch=best_epoch, second_optimizer=second))
                print(json.dumps(dict(event='pos_dev', step=step, epoch=epoch, dev=dev,
                    best_step=best_step)), flush=True)
            if step - anchor >= args.patience:
                if not second:
                    switch_optimizer()
                    second, anchor = True, step
                    print('Switching POS optimizer to AMSGrad after 3000 updates without improvement', flush=True)
                else:
                    stopping = '3000_updates_without_improvement_after_optimizer_switch'
                    break
            if step >= cap:
                stopping = 'maximum_updates'
                break
        if seen != len(data['train']) and stopping is None:
            raise ValueError(f'POS epoch is not a complete pass: {seen}')
        record = dict(epoch=epoch, train_sentences=seen, batches=len(losses),
            step=step, loss=sum(losses) / len(losses), best_dev_accuracy=best_score,
            best_epoch=best_epoch, best_step=best_step,
            seconds=time.monotonic() - started)
        write(folder / 'metrics' / f'{epoch:03d}.json', record)
        save_torch(dict(settings=settings, epoch=epoch, best_epoch=best_epoch, best_score=best_score,
            step=step, best_step=best_step, anchor=anchor, second_optimizer=second,
            model=trainer.model.state_dict(), optimizers={name: opt.state_dict() for name, opt in trainer.optimizers.items()},
            rng=rng_state(torch, np)), last, torch)
        print(json.dumps(record), flush=True)
    del trainer
    torch.cuda.empty_cache()
    selected = folder / f'best-step-{best_step:06d}.pt'
    temporary = folder / 'best.pt.link.tmp'
    temporary.unlink(missing_ok=True)
    os.link(selected, temporary)
    os.replace(temporary, folder / 'best.pt')
    trainer = Trainer(model_file=str(folder / 'best.pt'), pretrain=pretrain, device=args.device)
    reports, artifacts = {}, {'best.pt': digest(folder / 'best.pt')}
    for split in ('train', 'dev', 'test'):
        tags = predict(trainer, data[split], pretrain, strict=not args.smoke)
        path = folder / f'{split}.predicted.jsonl'
        temporary = path.with_suffix('.jsonl.tmp')
        with temporary.open('w') as out:
            for sid, sentence, predicted in zip(ids[split], data[split], tags, strict=True):
                out.write(json.dumps(dict(id=sid, tokens=[[word, tag] for (word, _), tag in zip(sentence, predicted, strict=True)]), ensure_ascii=False) + '\n')
        os.replace(temporary, path)
        reports[split] = dict(sentences=len(data[split]), **accuracy(data[split], tags))
        artifacts[path.name] = digest(path)
    write(folder/'ready.json',dict(status='complete',corpus=args.corpus,seed=1111,
        steps_run=step,epochs_started=epoch,best_step=best_step,best_epoch=best_epoch,
        stopping_reason=stopping,completed_at_utc=now(),splits=reports,artifacts=artifacts,sources=sources,
        condition='shared_stanza_predicted_xpos_train_dev_test',training_retagging='in-sample',smoke=args.smoke))
    write(run_path,dict(settings=settings,status='complete',best_epoch=best_epoch,splits=reports))
    print(json.dumps(dict(event='pos_ready',corpus=args.corpus,best_epoch=best_epoch,splits=reports)),flush=True)

if __name__=='__main__':main()
