"""Shared data adapters for Penn XPOS/UPOS post-editing alternatives."""
from pathlib import Path
from .common import read_json,sha256
from .tree_linearization import FORMAT
from .ud_tree_editor import load_split


def load_data(editor,split):
    c=read_json(editor/'tree-config.json')
    if c.get('format')!=FORMAT or c.get('pos') not in ('upos','xpos'):
        raise ValueError('Expected a fixed-structure XPOS or UPOS editor')
    held=split=='train'
    trees=Path(c['heldout_trees'] if held else c[split+'_trees'])
    tags=None
    if c['pos']=='upos':
        cache=read_json(editor/'upos'/(split+'.json'))
        if cache['configuration']['tree_sha256']!=sha256(trees):
            raise ValueError('The saved predicted-UPOS cache differs from source trees')
        tags=cache['tags']
    return load_split(Path(c['heldout_beam'] if held else c['full_beam']),c.get('corpus'),
        'test' if held else split,Path(c['heldout_gold'] if held else c[split+'_gold']),
        trees,c['systems'],c['seeds'],tags,c.get('wrong_head_labels','keep'))


def feature_space(editors):
    relations=set();tags=set()
    for editor in editors:
        p=read_json(Path(editor)/'PREPARED.json')
        relations.update(p['relations']);tags.update(p['pos_tags'])
    return dict(relations=sorted(relations),pos_tags=sorted(tags),variant_indicator='0=XPOS, 1=UPOS')


def training_finished(editor):
    editor=Path(editor)
    if (editor/'COMPLETE.json').exists():
        return True
    if not (editor/'history.json').exists():
        return False
    c=read_json(editor/'tree-config.json')
    h=read_json(editor/'history.json')
    if not h:return False
    return (h[-1]['epoch']>=c['epochs'] or h[-1]['epoch']-h[-1]['best_epoch']>=c['patience'])


def final_metadata(editor):
    editor=Path(editor)
    if (editor/'COMPLETE.json').exists():
        return read_json(editor/'COMPLETE.json')
    if not training_finished(editor):
        raise ValueError('The source T5 training has not finished')
    c=read_json(editor/'tree-config.json')
    h=read_json(editor/'history.json')
    epoch=h[-1]['best_epoch']
    best=next(row for row in h if row['epoch']==epoch)
    return dict(format=FORMAT,pos_type=c['pos'],best_epoch=epoch,epochs_completed=len(h),
                dev=dict(runs=best['dev']),baseline_export_pending=True)


def checkpoint_fingerprint(editor):
    import hashlib,json
    editor=Path(editor)
    metadata=final_metadata(editor)
    descriptor=dict(config_sha256=sha256(editor/'tree-config.json'),best_epoch=metadata['best_epoch'],
        files=[dict(path=str(p.relative_to(editor/'best_model')),bytes=p.stat().st_size,
                    modified_ns=p.stat().st_mtime_ns)
               for p in sorted((editor/'best_model').rglob('*')) if p.is_file()])
    return hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()


def wait_archives(editor,split):
    c=read_json(Path(editor)/'tree-config.json')
    from .generic_selector_dependencies import wait_archives as require
    require(editor,split,[f'{system}/seed_{seed}' for system in c['systems'] for seed in c['seeds']])


def wait_final(editor):
    from .generic_selector_dependencies import wait_final as require
    return require(editor)
