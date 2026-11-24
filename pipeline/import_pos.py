"""Reuse a frozen Stanza POS cache after verifying all labeled input splits."""
import argparse,json,os,shutil
from pathlib import Path
from .common import read_json,write_json,sha256
from .data import label_atom


def surface_word(word):
    return {'-LRB-':'(', '-RRB-':')'}.get(word,word)


def gold_sentences(path):
    rows=[];sentence=[]
    for line in path.read_text().splitlines()+['']:
        if not line.strip():
            if sentence:rows.append(sentence);sentence=[]
        elif not line.startswith('#'):
            fields=line.split('\t')
            if not fields[0].isdigit():raise ValueError('POS cache gold files must contain ordinary token rows')
            sentence.append((fields[1],fields[4]))
    return rows


def verify_gold(trees,source):
    """Only the PTB round-bracket notation and label escaping may differ."""
    if len(trees)!=len(source):raise ValueError('Shared POS training/evaluation split sizes differ')
    for number,(tree,sentence) in enumerate(zip(trees,source,strict=True),1):
        target=[(p.children[0].label,p.label) for p in tree.yield_preterminals()]
        normalized=[(surface_word(word),label_atom(tag)) for word,tag in sentence]
        if target!=normalized:raise ValueError(f'Shared POS labeled input differs at sentence {number}')


def import_cache(spec,source,output):
    from stanza.models.constituency import tree_reader
    ready=read_json(source/'ready.json')
    if ready['status']!='complete' or ready.get('smoke') or ready['seed']!=1111:
        raise ValueError('Expected a completed seed-1111 POS tagger')
    fingerprint=sha256(source/'ready.json')
    if (output/'ready.json').exists():
        old=read_json(output/'ready.json')
        if old.get('reused_from',{}).get('ready_sha256')!=fingerprint:raise ValueError('The reused POS tagger changed')
        for name,digest in old['artifacts'].items():
            if sha256(output/name)!=digest:raise ValueError('The imported POS cache changed')
        return
    output.mkdir(parents=True,exist_ok=True);artifacts={};reports={};source_gold={}
    prepared={split:tree_reader.read_treebank(path) for split,path in spec['prepared'].items()}
    gold={split:gold_sentences(source/(split+'.gold.conllu')) for split in prepared}
    for split in prepared:verify_gold(prepared[split],gold[split])
    for name,digest in ready['artifacts'].items():
        if sha256(source/name)!=digest:raise ValueError('The shared POS artifact changed: '+name)
    for split,trees in prepared.items():
        path=source/(split+'.predicted.jsonl')
        with path.open() as stream:predictions=[json.loads(line) for line in stream]
        if len(predictions)!=len(trees):raise ValueError('Shared POS prediction split size differs')
        target=output/path.name;temporary=target.with_suffix('.jsonl.tmp');matched=total=0
        with temporary.open('w') as stream:
            for number,(tree,row,sentence) in enumerate(zip(trees,predictions,gold[split],strict=True),1):
                if [x[0] for x in row['tokens']]!=[x[0] for x in sentence]:raise ValueError('Shared predictions changed the word sequence')
                points=list(tree.yield_preterminals());tokens=[]
                for point,(word,tag) in zip(points,row['tokens'],strict=True):
                    if point.children[0].label!=surface_word(word):raise ValueError('Prediction words do not align')
                    predicted=label_atom(tag);tokens.append([point.children[0].label,predicted]);total+=1;matched+=point.label==predicted
                stream.write(json.dumps(dict(id=f"{spec['dataset']}-{split}-{number}",tokens=tokens),ensure_ascii=False)+'\n')
        os.replace(temporary,target);artifacts[target.name]=sha256(target)
        reports[split]=dict(sentences=len(trees),tokens=total,matched=matched,accuracy=100*matched/total)
        source_gold[split]=sha256(source/(split+'.gold.conllu'))
    best=output/'best.pt'
    if best.exists():
        if sha256(best)!=ready['artifacts']['best.pt']:raise ValueError('Destination POS model differs')
    else:
        try:os.link(source/'best.pt',best)
        except OSError:shutil.copyfile(source/'best.pt',best)
    artifacts['best.pt']=sha256(best)
    imported={k:ready[k] for k in ['steps_run','epochs_started','best_step','best_epoch','stopping_reason']}
    imported.update(status='complete',corpus=spec['dataset'],seed=1111,smoke=False,splits=reports,artifacts=artifacts,
        sources={split:sha256(Path(path)) for split,path in spec['prepared'].items()},
        condition='shared_stanza_predicted_xpos_train_dev_test',training_retagging='in-sample',
        reused_from=dict(cache=str(source.resolve()),ready_sha256=fingerprint,gold_sha256=source_gold,
            normalization='PTB round brackets and label escaping; predicted labels unchanged'))
    write_json(output/'ready.json',imported)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path);args=parser.parse_args();spec=read_json(args.spec)
    import_cache(spec,args.source,args.output or Path(spec['out'])/'pos')

if __name__=='__main__':main()
