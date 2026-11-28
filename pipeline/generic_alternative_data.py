"""Prepared UD data for frozen generic proposers and corpus-specific selectors."""
from pathlib import Path
from .common import read_json,sha256
from .retained_pairs import filter_training
from .tree_linearization import FORMAT


def subset(data,corpus):
    return dict(data,groups={k:v for k,v in data['groups'].items() if k.startswith(corpus+'/')})


def generic_data(editor,split,corpus=None):
    from .generic_tree_editor import merge_split
    editor=Path(editor);c=read_json(editor/'tree-config.json')
    assert c['format']==FORMAT and c['pos']=='upos'
    records=read_json(Path(c['datasets']))['datasets']
    assert len(records)==9 and len({r['corpus'] for r in records})==9
    offset=0
    if corpus:
        for record in records:
            if record['corpus']==corpus:break
            offset+=len(read_json(Path(record['editor'])/'upos'/(split+'.json'))['tags'])
        else:raise ValueError('Unknown corpus')
        records=[record]
    data=merge_split(records,split,c['systems'],c['seeds'])
    data['cache_index_offset']=offset
    if split=='train':
        if c.get('dataset_mode')=='identity_once':
            path=editor/'train.jsonl'
            if sha256(path)!=c['train_pairs_sha256']:raise ValueError('New generic training pairs changed')
            data,audit=filter_training(data,path,set(data['groups']) if corpus else None)
        else:
            audit=dict(retained_pairs=sum(len(v[0]) for v in data['groups'].values()),dataset_mode='original')
        data['retained_pair_audit']=audit
    return data
