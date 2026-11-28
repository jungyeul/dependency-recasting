"""Fixed-proposer and archive dependencies for the generic UD selector."""
from pathlib import Path
import hashlib
import json
import time
from .common import read_json,sha256
from .tree_linearization import FORMAT


def training_finished(editor):
    editor=Path(editor)
    if (editor/'COMPLETE.json').exists():return True
    if not (editor/'history.json').exists():return False
    c=read_json(editor/'tree-config.json');h=read_json(editor/'history.json')
    return bool(h and (h[-1]['epoch']>=c['epochs'] or h[-1]['epoch']-h[-1]['best_epoch']>=c['patience']))


def model_metadata(editor):
    editor=Path(editor)
    if (editor/'COMPLETE.json').exists():return read_json(editor/'COMPLETE.json')
    if not training_finished(editor):raise ValueError('Generic T5 is still training')
    c=read_json(editor/'tree-config.json');h=read_json(editor/'history.json')
    best=h[-1]['best_epoch'];r=next(v for v in h if v['epoch']==best)
    return dict(format=FORMAT,pos_type='upos',best_epoch=best,epochs_completed=len(h),
                dev=dict(runs=r['dev']),baseline_exports_pending=True)


def model_fingerprint(editor):
    editor=Path(editor);metadata=model_metadata(editor)
    descriptor=dict(configuration=sha256(editor/'tree-config.json'),epoch=metadata['best_epoch'],
        files=[dict(path=str(p.relative_to(editor/'best_model')),bytes=p.stat().st_size,mtime=p.stat().st_mtime_ns)
               for p in sorted((editor/'best_model').rglob('*')) if p.is_file()])
    return hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()


def wait_archives(editor, split, groups):
    missing = [str(Path(editor)/'final'/split/group/'scores.json') for group in groups
               if not (Path(editor)/'final'/split/group/'scores.json').exists()]
    if missing:
        raise FileNotFoundError('Complete ordinary T5 evaluation first: ' + ', '.join(missing))


def wait_final(editor):
    path = Path(editor)/'COMPLETE.json'
    if not path.exists():
        raise FileNotFoundError('Complete ordinary T5 training/evaluation first: ' + str(path))
    return read_json(path)
