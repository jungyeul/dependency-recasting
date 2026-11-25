"""UA-only T5 supervision on immutable repaired dependency trees."""
import argparse
import fcntl
from collections import Counter
import json
from pathlib import Path
import statistics

from .common import check_config, read_json, sha256, write_json
from .constraints import recover_without_fixing
from .data import attachment_scores, label_atom, preterminals, read_tree
from .path import conllu_blocks, parse_conllu, rewrite_block
from .pos_tags import PredictedUPOS, replace_pos, UPOS
from .tree_linearization import linearize, pos_yield, projection_nodes, relabel, relation_parts, restore, skeleton
from . import ud_tree_editor as shared


def ua_ids(tree):
    return [i for i, node in projection_nodes(tree).items() if relation_parts(node.label)[0] == 'UA']


def make_row(tree, template, index, tags=None):
    """The source owns every head, word, POS and non-UA label."""
    original = str(tree)
    baseline, *_ = recover_without_fixing(tree, template)
    editable = ua_ids(tree)
    labels = dict(baseline.deprels)
    compatible = True
    for token in template.tokens:
        if token.idx not in editable:
            continue
        if (token.deprel == 'root') != (baseline.heads[token.idx] == 0):
            compatible = False
            continue
        labels[token.idx] = token.deprel
    if tags is not None:
        replace_pos(tree, tags)
    source = linearize(tree)
    target = linearize(relabel(tree, labels))
    if skeleton(source) != skeleton(target):
        raise ValueError('UA target changed source structure or POS')
    for i, (a, b) in enumerate(zip(source, target, strict=True)):
        if a != b and (not a.startswith(('(', ')')) or relation_parts(a[1:])[0] != 'UA'):
            raise ValueError('UA target changed an already assigned relation')
    return dict(index=index, source=source, target=target, pos=pos_yield(source),
                predicted_tree=str(tree), original_tree=original, heads=baseline.heads,
                relations=baseline.deprels, ua_ids=editable, ua_only=True, supervised=compatible)


def assert_ua_only(before, after):
    if skeleton(before) != skeleton(after) or pos_yield(before) != pos_yield(after):
        raise ValueError('UA labeling changed structure or POS')
    for a, b in zip(before, after, strict=True):
        if a.startswith(('(', ')')) and relation_parts(a[1:])[1] != relation_parts(b[1:])[1]:
            raise ValueError('UA labeling changed PATH markers')
        if a != b and (not a.startswith(('(', ')')) or relation_parts(a[1:])[0] != 'UA'):
            raise ValueError('UA labeling changed a non-UA symbol')
    if any(t.startswith('(') and relation_parts(t[1:])[0] in ('UA', 'dummy') for t in after):
        raise ValueError('A UA label remained after decoding')


def load_dataset(manifest, split):
    spec = manifest['splits'][split]
    templates = parse_conllu(Path(spec['gold']).read_text())
    gold = list(conllu_blocks(Path(spec['gold'])))
    sequences = None
    if manifest['pos'] == 'upos':
        cache = Path(manifest['output'])/'upos'/(split+'.json')
        old = Path(spec['upos_cache']) if spec.get('upos_cache') else None
        if old and old.is_file() and read_json(old)['configuration']['tree_sha256'] == sha256(Path(spec['gold_trees'])):
            saved = read_json(old);sequences = saved['tags']
            write_json(cache, saved)
        else:
            tagger = PredictedUPOS(manifest['lang'], manifest['resources'], 'default', 'cpu')
            sequences = tagger.tags(Path(spec['gold_trees']), cache);tagger.close()
        if len(sequences) != len(templates) or any(len(tags) != t.n or not set(tags) <= UPOS for tags,t in zip(sequences,templates,strict=True)):
            raise ValueError('UPOS cache does not align with this split')
    groups = {}
    counts = {}
    for system, directory in spec['runs'].items():
        directory = Path(directory)
        run = read_json(directory/'run.json')
        if run['checkpoint_condition'] != 'unconstrained' or run['beam_width'] != 4:
            raise ValueError('UA training requires the declared unconstrained beam-4 inputs')
        prefix = spec.get('prediction_split', split)
        lines = (directory/(prefix+'.normalized.mrg')).read_text().splitlines()
        if len(lines) != len(templates):raise ValueError('Prediction sentence count changed')
        rows = []
        for index,(line,template) in enumerate(zip(lines,templates,strict=True),1):
            if line.strip():rows.append(make_row(read_tree(line),template,index,None if sequences is None else sequences[index-1]))
        metrics = read_json(directory/(prefix+'.metrics.json'))
        if len(rows) != metrics['completed_sentences']:raise ValueError('Completed source count changed')
        groups[system+'/seed_1111'] = (rows,metrics)
        counts[system] = dict(pairs=len(rows),ua_sentences=sum(bool(r['ua_ids']) for r in rows),
                             ua_slots=sum(len(r['ua_ids']) for r in rows),
                             root_incompatible=sum(not r['supervised'] for r in rows))
    return dict(groups=groups,gold=gold,templates=templates,total=sum(t.n for t in templates),counts=counts)


def evaluate(model,data,device,batch_size,output=None):
    reports = {}
    for name,(rows,baseline) in data['groups'].items():
        generated = model.generate_trees(rows,device,batch_size)
        refs,predictions,trees = [],[],[]
        changes=ua_before=0
        for row,tokens in zip(rows,generated,strict=True):
            assert_ua_only(row['source'],tokens)
            template = data['templates'][row['index']-1]
            tree = restore(tokens,read_tree(row['predicted_tree']))
            recovered,*_ = recover_without_fixing(tree,template)
            if recovered.heads != row['heads']:raise ValueError('UA labeling changed a dependency head')
            for idx,label in row['relations'].items():
                if idx not in row['ua_ids'] and recovered.deprels[idx] != label:
                    raise ValueError('UA labeling changed an existing dependency label')
            original = read_tree(row['original_tree'])
            for point,old in zip(preterminals(tree),preterminals(original),strict=True):
                point.label = old.label
                if point.children != old.children:raise ValueError('Word sequence changed')
            before = linearize(original);after = linearize(tree)
            assert_ua_only(before,after)
            refs.append(data['gold'][row['index']-1])
            predictions.append(rewrite_block(refs[-1],recovered.heads,recovered.deprels))
            trees.append(dict(sentence=row['index'],tree=str(tree),linearized=' '.join(tokens)))
            changes += sum(recovered.deprels[idx] != label for idx,label in row['relations'].items())
            ua_before += len(row['ua_ids'])
        coverage = sum(len(r['pos']) for r in rows)/data['total']
        scores = attachment_scores(refs,predictions) if rows else dict(uas=0.,las=0.)
        report = dict(uas_before=baseline['uas'],las_before=baseline['las'],uas_after=scores['uas']*coverage,
                      las_after=scores['las']*coverage,ua_before=ua_before,ua_after=0,
                      head_changes=0,non_ua_label_changes=0,pos_changes=0,relation_changes=changes,
                      completed=len(rows),sentences=len(data['gold']))
        report.update(delta_uas_pp=report['uas_after']-report['uas_before'],delta_las_pp=report['las_after']-report['las_before'])
        if abs(report['delta_uas_pp'])>1e-6:raise ValueError('UA labeling changed UAS')
        reports[name] = report
        if output is not None:
            folder=output/name;folder.mkdir(parents=True,exist_ok=True)
            (folder/'edited.conllu').write_text(''.join('\n'.join(block)+'\n\n' for block in predictions))
            (folder/'edited.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in trees))
            write_json(folder/'scores.json',report)
    return reports


def prepare(manifest):
    output=Path(manifest['output']);output.mkdir(parents=True,exist_ok=True)
    with (output/'.preparation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare(manifest)


def _prepare(manifest):
    output=Path(manifest['output']);output.mkdir(parents=True,exist_ok=True)
    datasets={split:load_dataset(manifest,split) for split in ['train','dev','test']}
    relations,tags=shared.vocabulary(Path(manifest['train_trees']),list(datasets.values()),manifest['pos'])
    shared.prepare_files(output,datasets,relations,tags,manifest['pos'],'gold at UA slots only')
    metadata=read_json(output/'PREPARED.json');metadata.update(editing='UA only',
        source='same POS-only paired-label tree format; no words or position tokens',
        target='source with gold token relations substituted only at UA nodes',
        wrong_head_policy='gold token DEPREL at UA slots; exclude root-incompatible training rows',
        ua_counts={s:d['counts'] for s,d in datasets.items()})
    write_json(output/'PREPARED.json',metadata)
    with (output/'train.ua.jsonl').open('w') as stream:
        for group,(rows,_) in datasets['train']['groups'].items():
            for row in rows:
                stream.write(json.dumps(dict(group=group,sentence=row['index'],source=' '.join(row['source']),target=' '.join(row['target']),ua_ids=row['ua_ids'],supervised=row['supervised']))+'\n')
    return datasets,relations,tags


def generic_summary(reports):
    corpora=sorted({name.split('/')[0] for name in reports})
    per={c:shared.aggregate({k[len(c)+1:]:v for k,v in reports.items() if k.startswith(c+'/')},['bu','td'],[1111]) for c in corpora}
    keys=('uas_before','uas_after','las_before','las_after','delta_uas_pp','delta_las_pp')
    return dict(per_treebank=per,macro={s:{k:statistics.mean(per[c][s][k]['mean'] for c in corpora) for k in keys} for s in ['bu','td']})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path);p.add_argument('--generic',type=Path,help='Nine prepared UA dataset manifests')
    p.add_argument('--output',type=Path);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--model',default='t5-base');p.add_argument('--device',default='cuda:0')
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--patience',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--grad-accum',type=int,default=8)
    p.add_argument('--learning-rate',type=float,default=5e-5);p.add_argument('--seed',type=int,default=1111)
    a=p.parse_args();a.systems=['bu','td'];a.seeds=[1111]
    if bool(a.manifest)==bool(a.generic):p.error('Select one dataset manifest or the generic manifest list')
    summary=None
    if a.manifest:
        manifest=read_json(a.manifest);a.output=Path(manifest['output']);a.pos=manifest['pos']
        if (a.output/'COMPLETE.json').exists():return
        datasets,relations,tags=prepare(manifest)
        configuration=dict(manifest=manifest,editing='UA only')
    else:
        records=read_json(a.generic);a.pos='upos'
        if a.output is None:p.error('Generic training requires --output')
        if len(records)!=9 or len({read_json(Path(x))['dataset'] for x in records})!=9:p.error('Generic UA training requires nine distinct UD treebanks')
        if (a.output/'COMPLETE.json').exists():return
        a.output.mkdir(parents=True,exist_ok=True);datasets={};relations=set();tags=set()
        for path in records:
            manifest=read_json(Path(path))
            if manifest['pos']!='upos':raise ValueError('Generic UA training accepts UPOS only')
            values,rels,pos=prepare(manifest);relations.update(rels);tags.update(pos)
            for split,data in values.items():
                for name,pair in data['groups'].items():
                    # Each group retains its own gold split for evaluation.
                    datasets.setdefault(split,dict(groups={},parts={}))['groups'][manifest['dataset']+'/'+name]=pair
                    datasets[split]['parts'][manifest['dataset']+'/'+name]=data
        relations,tags=sorted(relations),sorted(tags);configuration=dict(manifests=records,editing='UA only',equal_language_weight=True)
        summary=generic_summary
        write_json(a.output/'PREPARED.json',dict(editing='UA only',pos_type='upos',datasets=records,equal_language_weight=True))
        with (a.output/'train.jsonl').open('w') as stream:
            for group,(rows,_) in datasets['train']['groups'].items():
                for row in rows:
                    stream.write(json.dumps(dict(group=group,sentence=row['index'],source=' '.join(row['source']),target=' '.join(row['target']),ua_ids=row['ua_ids'],supervised=row['supervised']))+'\n')
    a.output.mkdir(parents=True,exist_ok=True)
    configuration.update(model=a.model,epochs=a.epochs,patience=a.patience,batch_size=a.batch_size,grad_accum=a.grad_accum,learning_rate=a.learning_rate,seed=a.seed,pos=a.pos)
    check_config(a.output/'ua-config.json',configuration)
    if a.prepare_only:return
    active=sum(bool(row['ua_ids']) and row['supervised'] for rows,_ in datasets['train']['groups'].values() for row in rows)
    if not active:
        write_json(a.output/'NO_UA_SUPERVISION.json',dict(status='unavailable',reason='No root-compatible UA slots in held-out training predictions',prepared=True))
        return
    def evaluation(model,data,device,batch_size,output=None):
        if 'parts' not in data:return evaluate(model,data,device,batch_size,output)
        result={}
        for name,pair in data['groups'].items():
            part=data['parts'][name];one=dict(part,groups={name:pair});result.update(evaluate(model,one,device,batch_size,output))
        return result
    shared.train_editor(a,configuration,datasets,relations,tags,summary=summary,evaluation=evaluation)


if __name__=='__main__':main()
