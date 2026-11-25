"""Half-data unconstrained TD/BU and UA-only T5 preparation."""
import argparse
import json
import os
from pathlib import Path

from .common import check_config, read_json, sha256, write_json
from .constraints import write_spec
from .path import conllu_blocks
from .wordpos import parser_arguments
from . import __main__ as runner


def save_text(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text()!=text:raise ValueError('Existing split changed: '+str(path))
    if not path.exists():path.write_text(text)


def prepare(spec,output):
    source=Path(spec['out']);aux=output/'auxiliary'
    rows=list(conllu_blocks(Path(spec['sources']['train'])));midpoint=len(rows)//2
    if not midpoint:raise ValueError('Half training requires at least two sentences')
    sources={'train':aux/'sources/train.conllu','test':aux/'sources/test.conllu','dev':Path(spec['sources']['dev'])}
    for split,blocks in [('train',rows[:midpoint]),('test',rows[midpoint:])]:
        save_text(sources[split],''.join('\n'.join(b)+'\n\n' for b in blocks))
    for kind,root in [('data',source/'data'),('gold_data',Path(spec['prepared']['train']).parent)]:
        full=(root/'train.mrg').read_text().splitlines()
        if len(full)!=len(rows):raise ValueError('Tree and dependency training splits differ')
        for split,lines in [('train',full[:midpoint]),('test',full[midpoint:]),('dev',(root/'dev.mrg').read_text().splitlines())]:
            save_text(aux/kind/(split+'.mrg'),'\n'.join(lines)+'\n')
    write_spec(aux/'data/train.mrg',aux/'data/dependency_constraints.json')
    settings=dict(source_spec=spec,midpoint=midpoint,first_half=midpoint,second_half=len(rows)-midpoint,
                  pos='Frozen full-data POS checkpoint and its cached tags, shared by both half parsers',
                  heldout='Syntactic parser training is first half only; upstream POS is reused',
                  full_pos_sha256=sha256(source/'data/POS_INPUT.json'))
    check_config(aux/'data/preparation.json',settings)
    write_json(aux/'sources.json',{k:str(v) for k,v in sources.items()})
    write_json(output/'PREPARED.json',dict(status='complete',**settings,expected_pooled_pairs=2*(len(rows)-midpoint)))


def parser_run(spec,output,stanza,device,system,memory_gib,full=False):
    args,resources=parser_arguments(spec,stanza,device)
    directory=Path(spec['out']) if full else output/'auxiliary'
    sources={k:Path(v) for k,v in (spec['sources'] if full else read_json(directory/'sources.json')).items()}
    leaf=directory/'unconstrained'/system/'seed_1111'
    if full and not (leaf/'COMPLETE.json').exists():raise ValueError('The full-data unconstrained run must finish first')
    original=runner.stage
    def bounded(command,log,arguments):
        if command[:2]!=['-m','stanza.models.constituency_parser']:raise ValueError('Unexpected native parser')
        prefix=['-m','pipeline.parser_entry','--condition','unconstrained']
        if memory_gib:prefix+=['--memory-gib',str(memory_gib)]
        return original(prefix+['--']+command[2:],log,arguments)
    runner.stage=bounded
    try:leaf,common,_=runner.train_parser(args,directory,sources,'unconstrained',system,1111,resources,False)
    finally:runner.stage=original
    gradient=read_json(leaf/'models/BERT_GRADIENT.json')
    if not gradient.get('finite') or not gradient.get('nonzero'):raise ValueError('Missing full-transformer gradient')
    beam=leaf/'beam4'
    if not (beam/'run.json').exists():
        splits=['dev','test'] if full else ['test']
        command=['-m','pipeline.beam','--checkpoint',leaf/'models/best.pt','--prepared',directory/'data','--output',beam,
                 '--condition','unconstrained','--pretagged','--splits',*splits,'--gold-files',*[sources[s] for s in splits],'--',*common]
        runner.stage(command,leaf/'logs/ua-beam4.log',args)
    marker=output/('full-'+system+'.json' if full else 'aux-'+system+'.json')
    write_json(marker,dict(status='complete',beam=str(beam),beam_sha256=sha256(beam/'run.json'),parser_seed=1111,parser_epochs=10))


def editor_manifest(spec,output,resources,old_upos=None):
    aux=output/'auxiliary';full=Path(spec['out'])
    pos='xpos' if spec['dataset']=='en_penn' else 'upos'
    result=dict(dataset=spec['dataset'],lang=spec['lang'],pos=pos,output=str(output/'editor'),resources=str(resources),
                train_trees=spec['prepared']['train'],splits={})
    for split in ['train','dev','test']:
        heldout=split=='train';prediction_split='test' if heldout else split
        base=aux if heldout else full
        item=dict(gold=str(aux/'sources/test.conllu') if heldout else spec['sources'][split],
                  gold_trees=str(aux/'gold_data/test.mrg') if heldout else spec['prepared'][split],
                  prediction_split=prediction_split,runs={s:str(base/'unconstrained'/s/'seed_1111/beam4') for s in ['bu','td']})
        if old_upos and pos=='upos':item['upos_cache']=str(Path(old_upos)/(split+'.json'))
        result['splits'][split]=item
    path=output/'editor-manifest.json';check_config(path,result);return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=['prepare','aux-bu','aux-td','full-bu','full-td','editor-prepare','editor'],required=True)
    p.add_argument('--stanza',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--memory-gib',type=float)
    p.add_argument('--resources',type=Path,default=Path.home()/'stanza_resources');p.add_argument('--old-upos',type=Path)
    p.add_argument('--model',default='t5-base');a=p.parse_args()
    import sys
    sys.path.insert(0,str(a.stanza));spec=read_json(a.spec);a.output.mkdir(parents=True,exist_ok=True)
    if spec['dataset'] not in ['grc_perseus','en_ewt','fi_tdt','fr_gsd','he_htb','ru_gsd','ta_ttb','ug_udt','wo_wtb','en_penn']:
        raise ValueError('This UA pipeline covers the nine UD treebanks and PTB')
    if a.stage=='prepare':prepare(spec,a.output)
    elif a.stage.startswith(('aux-','full-')):
        parser_run(spec,a.output,a.stanza,a.device,a.stage.split('-')[1],a.memory_gib,a.stage.startswith('full-'))
    else:
        manifest=editor_manifest(spec,a.output,a.resources,a.old_upos)
        command=['-m','pipeline.ua_editor','--manifest',manifest,'--model',a.model,'--device',a.device]
        if a.stage=='editor-prepare':command+=['--prepare-only']
        runner.stage(command,a.output/(a.stage+'.log'),argparse.Namespace(stanza=a.stanza))
        write_json(a.output/(a.stage+'.json'),dict(status='complete',manifest=str(manifest)))


if __name__=='__main__':main()
