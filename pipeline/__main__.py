"""Train and evaluate dependency parsers through canonical constituency transitions."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from .common import PATCH, ROOT, SEEDS, check_config, describe, read_json, sha256, write_json
from .constraints import recover_without_fixing, write_spec
from .data import evaluate_predictions, prepare_split
from .path import conllu_blocks

SPLITS = ('train', 'dev', 'test')
SCHEMES = {'td': 'CANONICAL_TOP_DOWN', 'bu': 'CANONICAL_BOTTOM_UP'}
BERT = {'en': 'google-bert/bert-large-cased', 'zh-hans': 'google-bert/bert-base-chinese'}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=('constrained', 'unconstrained', 'postedit'))
    parser.add_argument('--spec',type=Path,help='Shared POS-first specification for a matched parser comparison')
    parser.add_argument('--memory-gib',type=float,help='Optional per-process CUDA ceiling with --spec')
    for split in SPLITS:
        parser.add_argument('--' + split, type=Path, help=f'{split} CoNLL-U file')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--lang', help='Stanza language code, e.g. en or zh-hans')
    parser.add_argument('--systems', nargs='+', choices=SCHEMES, default=['td', 'bu'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[1111], metavar='SEED')
    parser.add_argument('--stanza', type=Path, default=ROOT.parent / 'stanza',
                        help='External patched Stanza source checkout (default: sibling stanza directory)')
    parser.add_argument('--device', default='cuda:0', help='PyTorch device, e.g. cuda:0 or cpu')
    parser.add_argument('--resources', type=Path,
                        default=Path(os.environ.get('STANZA_RESOURCES_DIR', Path.home() / 'stanza_resources')))
    parser.add_argument('--corenlp', type=Path, default=os.environ.get('CORENLP_HOME'),
                        help='CoreNLP distribution directory, or set CORENLP_HOME')
    parser.add_argument('--pos', choices=('xpos', 'upos'), default='xpos',
                        help='Tag column in recast targets, with UPOS fallback')
    parser.add_argument('--gold-pos', action='store_true', help='Disable Stanza POS retagging')
    parser.add_argument('--retag-package', default='default')
    parser.add_argument('--charlm', choices=('auto', 'none'), default='auto')
    parser.add_argument('--pretrain', type=Path, help='Use a local Stanza word-vector .pt file')
    parser.add_argument('--bert-model', help='Transformer ID or directory. Use "none" to disable.')
    parser.add_argument('--bert-finetune', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--bert-learning-rate', type=float, default=2e-5)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--epoch-size', type=int, default=0, help='0 uses the whole training split')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=16)
    parser.add_argument('--hidden-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--editor-format', choices=('trees', 'relations'), default='trees',
                        help='Tree editor with exact POS copying (default); relations selects the legacy editor')
    parser.add_argument('--editor-pos', choices=('upos', 'xpos'), default='upos',
                        help='Editor POS: UPOS for UD (default); choose XPOS for PTB/CTB')
    parser.add_argument('--wrong-head-labels', choices=('keep', 'gold'), default='keep')
    parser.add_argument('--editor-model', default='t5-base')
    parser.add_argument('--editor-epochs', type=int, default=20)
    parser.add_argument('--editor-seed', type=int, default=1111)
    parser.add_argument('--prepare-only', action='store_true', help='Prepare recast datasets without training')
    raw=list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw)
    if args.spec is not None:
        if args.workflow=='postedit':parser.error('--spec selects a full-parser comparison; the held-out post-editing pipeline has separate inputs')
        allowed={'--spec','--stanza','--systems','--seeds','--device','--memory-gib','--corenlp'}
        extra={x.split('=',1)[0] for x in raw if x.startswith('--')}-allowed
        if extra:parser.error('With --spec, data and training settings come from that shared file; remove '+', '.join(sorted(extra)))
        args.spec=args.spec.expanduser().resolve();args.stanza=args.stanza.expanduser().resolve()
        if not args.spec.is_file():parser.error('Shared specification does not exist: '+str(args.spec))
        if len(set(args.systems))!=len(args.systems) or len(set(args.seeds))!=len(args.seeds):parser.error('Select each system and seed at most once')
        if any(not 0<=seed<2**32 for seed in args.seeds):parser.error('Seeds must be unsigned 32-bit integers')
        if args.memory_gib is not None and args.memory_gib<=0:parser.error('The CUDA ceiling must be positive')
        if args.corenlp is not None:args.corenlp=Path(args.corenlp).expanduser().resolve()
        return args
    if args.workflow in ('constrained','unconstrained') and not args.gold_pos:
        parser.error('Use --spec from the POS-first preparation for constrained/unconstrained comparisons; both conditions must share tagged inputs and training settings')
    missing=[name for name in (*SPLITS,'out','lang') if getattr(args,name) is None]
    if missing:parser.error('Missing '+', '.join('--'+name for name in missing))

    if len(set(args.systems)) != len(args.systems) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Select each system and seed at most once')
    if any(not 0 <= seed < 2**32 for seed in (*args.seeds, args.editor_seed)):
        parser.error('Seeds must be in the range [0, 2**32)')
    if min(args.epochs, args.editor_epochs, args.batch_size, args.eval_batch_size, args.hidden_size) <= 0:
        parser.error('Epochs, batch sizes, and hidden size must be positive')
    if args.epoch_size < 0 or args.learning_rate <= 0:
        parser.error('Epoch size must be nonnegative and learning rate positive')
    args.systems = sorted(args.systems, key=tuple(SCHEMES).index)
    args.seeds.sort()
    for field in (*SPLITS, 'out', 'stanza', 'resources', 'corenlp', 'pretrain'):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, Path(value).expanduser().resolve())
    args.bert_model = args.bert_model or BERT.get(args.lang, 'xlm-roberta-base')
    for field in ('bert_model', 'editor_model'):
        path = Path(getattr(args, field)).expanduser()
        if path.is_dir():
            setattr(args, field, str(path.resolve()))
    for field in (*SPLITS, 'pretrain'):
        value = getattr(args, field)
        if value is not None and not value.is_file():
            parser.error(f'File does not exist: {value}')
    if len({args.train, args.dev, args.test}) != len(SPLITS):
        parser.error('Use separate train, dev, and test files')
    return args


def prepare(sources, destination, pos):
    manifest = destination / 'preparation.json'
    inputs = {'pos': pos, 'sha256': {split: sha256(path) for split, path in sources.items()}}
    if manifest.is_file():
        saved = read_json(manifest)
        if inputs != saved['inputs']:
            raise ValueError(f'Data or POS settings changed for {destination}')
        if any(sha256(destination / name) != digest for name, digest in saved['outputs'].items()):
            raise ValueError(f'Prepared files changed in {destination}')
        return
    reports = {split: prepare_split(path, destination, split, pos) for split, path in sources.items()}
    write_spec(destination / 'train.mrg', destination / 'dependency_constraints.json')
    outputs = {path.name: sha256(path) for path in destination.iterdir() if path.is_file()}
    write_json(manifest, {'inputs': inputs, 'splits': reports, 'outputs': outputs})
    print(f'Prepared {destination}: {reports}', flush=True)


def split_training(sources, directory):
    blocks = list(conllu_blocks(sources['train']))
    midpoint = len(blocks) // 2
    if not midpoint:
        raise ValueError('Post-editing requires at least two training sentences')
    directory.mkdir(parents=True, exist_ok=True)
    files = {'dev': sources['dev']}
    for split, rows in (('train', blocks[:midpoint]), ('test', blocks[midpoint:])):
        path = directory / f'{split}.conllu'
        text = '\n\n'.join('\n'.join(block) for block in rows) + '\n\n'
        if path.is_file() and path.read_text(encoding='utf-8') != text:
            raise ValueError(f'Existing half split differs: {path}')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(text, encoding='utf-8')
        temporary.replace(path)
        files[split] = path
    return files


def runtime(args):
    check = subprocess.run(['git', '-C', str(args.stanza), 'apply', '--reverse', '--check', str(PATCH)],
                           text=True, capture_output=True)
    if check.returncode:
        raise ValueError(f'Expected the pinned Stanza checkout with {PATCH.name} applied at {args.stanza}. See README.md.')
    if args.corenlp is None or not any(args.corenlp.glob('stanford-corenlp-*.jar')):
        raise ValueError('Set --corenlp or CORENLP_HOME to a Stanford CoreNLP distribution with its JARs')
    os.environ['STANZA_RESOURCES_DIR'] = str(args.resources)
    os.environ['CORENLP_HOME'] = str(args.corenlp)
    sys.path.insert(0, str(args.stanza))

    import stanza
    from stanza.resources.default_packages import default_charlms, default_pretrains
    from stanza.utils.training.common import find_charlm_file, find_wordvec_pretrain

    if stanza.__version__ != '1.14.0' or Path(stanza.__file__).resolve().parent != args.stanza / 'stanza':
        raise ValueError('Expected Stanza 1.14.0 from the specified checkout')
    pretrain = args.pretrain or find_wordvec_pretrain(args.lang, default_pretrains, model_dir=str(args.resources))
    flags = ['--wordvec_pretrain_file', str(pretrain)]
    charlm = default_charlms.get(args.lang)
    if args.charlm == 'auto' and charlm:
        for direction in ('forward', 'backward'):
            model = find_charlm_file(direction, args.lang, charlm, model_dir=str(args.resources))
            flags.extend((f'--charlm_{direction}_file', str(model)))
    if args.gold_pos:
        flags.append('--no_retag')
    else:
        stanza.download(args.lang, model_dir=str(args.resources), processors='pos',
                        package=args.retag_package, verbose=False)
        flags.extend(('--retag_package', args.retag_package))
    return flags


def stage(command, log, args):
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    env['PYTHONPATH'] = os.pathsep.join((str(args.stanza), str(ROOT), env.get('PYTHONPATH', '')))
    cmd = [sys.executable, *map(str, command)]
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f'Running {cmd[2]} → {log}', flush=True)
    with log.open('a', encoding='utf-8') as stream:
        result = subprocess.run(cmd, cwd=args.stanza, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Stage exited with code {result.returncode}. See {log}.')


def train_parser(args, directory, sources, condition, system, seed, resources, evaluate):
    prepared = directory / 'data'
    leaf = directory / condition / system / f'seed_{seed}'
    models = leaf / 'models'
    best = models / 'best.pt'
    checkpoint = models / 'checkpoint.pt'
    native = 'stanza.models.constituency_parser'
    common = ['--lang', args.lang, '--shorthand', f'{args.lang}_recast_{system}',
              '--transition_scheme', SCHEMES[system], '--seed', seed, '--device', args.device,
              '--oracle_level', 0, '--oracle_frequency', 0, '--oracle_forced_errors', 0,
              '--save_dir', models, '--save_name', best.name, '--retag_method', 'xpos',
              '--no_strict_check_constituents', '--eval_batch_size', args.eval_batch_size, *resources]
    constrained = condition == 'constrained'
    spec = prepared / 'dependency_constraints.json'
    constraint_args = ['--dependency_constraint_spec', spec] if constrained else []
    if constrained:
        native = 'stanza.models.constituency.dependency_constrained_parser'

    transformer = (['--no_bert_model'] if args.bert_model == 'none'
                   else ['--bert_model', args.bert_model, '--bert_hidden_layers', 4,
                         '--bert_finetune' if args.bert_finetune else '--no_bert_finetune',
                         '--bert_learning_rate', args.bert_learning_rate / args.learning_rate])
    train = ['-m', native, *common, *constraint_args, '--mode', 'train',
             '--train_file', prepared / 'train.mrg', '--eval_file', prepared / 'dev.mrg',
             '--checkpoint_save_name', checkpoint, '--no_multistage', '--optim', 'adamw',
             '--loss', 'cross', '--learning_rate', args.learning_rate, '--epochs', args.epochs,
             '--epoch_size', args.epoch_size, '--train_batch_size', args.batch_size, '--no_train_remove_duplicates',
             '--hidden_size', args.hidden_size, *transformer]
    check_config(leaf / 'config.json', dict(command=list(map(str, train)), patch_sha256=sha256(PATCH),
                                           preparation_sha256=sha256(prepared / 'preparation.json')))
    trained = leaf / 'trained.json'
    if not trained.is_file():
        stage(train, leaf / 'logs/train.log', args)
        if not best.is_file():
            raise RuntimeError(f'Training finished without a dev-selected model at {best}')
        write_json(trained, {'best_sha256': sha256(best)})
    elif sha256(best) != read_json(trained)['best_sha256']:
        raise ValueError(f'Trained model changed: {best}')

    scores = {}
    if evaluate:
        predictions = leaf / 'predictions'
        predictions.mkdir(exist_ok=True)
        for split in ('dev', 'test'):
            metrics = leaf / 'dependencies' / f'{split}.metrics.json'
            complete = leaf / f'{split}.complete.json'
            if not complete.is_file():
                stage(['-m', native, *common, *constraint_args, '--mode', 'predict', '--load_name', best,
                       '--eval_file', prepared / f'{split}.mrg', '--predict_dir', predictions,
                       '--predict_file', split, '--predict_output_gold_tags'], leaf / 'logs' / f'{split}.log', args)
                result = evaluate_predictions(sources[split], predictions / f'{split}.pred.mrg', metrics.parent, split,
                                              recover_without_fixing if constrained else None,
                                              allow_incomplete=True)
                if constrained and (result['valid_percent'] not in (None, 100) or result['ua_arcs']):
                    raise RuntimeError('A constrained prediction failed validity checks')
                write_json(complete, {'metrics_sha256': sha256(metrics)})
            if sha256(metrics) != read_json(complete)['metrics_sha256']:
                raise ValueError(f'Metrics changed: {metrics}')
            scores[split] = read_json(metrics)
    return leaf, common, scores


def decode_beam(args, leaf, common, prepared, sources, splits):
    output = leaf / 'beam4'
    marker = output / 'run.json'
    if not marker.is_file():
        command = ['-m', 'pipeline.beam', '--checkpoint', leaf / 'models/best.pt',
                   '--prepared', prepared, '--output', output,
                   '--splits', *splits, '--gold-files', *(sources[split] for split in splits),
                   '--', *common]
        stage(command, leaf / 'logs/beam4.log', args)
    return read_json(marker)['results']


def summarize(runs, systems, seeds):
    return {
        system: {
            split: {key: describe([runs[system][str(seed)][split][key] for seed in seeds])
                    for key in ('uas', 'las', 'complete_percent')}
            for split in ('dev', 'test')
        }
        for system in systems
    }


def execute(args):
    sources = {split: getattr(args, split) for split in SPLITS}
    full = args.out / 'full'
    prepare(sources, full / 'data', args.pos)
    postedit = args.workflow == 'postedit'
    auxiliary = args.out / 'postedit' / 'auxiliary'
    if postedit:
        half = split_training(sources, auxiliary / 'splits')
        prepare(half, auxiliary / 'data', args.pos)
    if args.prepare_only:
        return

    resources = runtime(args)
    condition = 'constrained' if postedit else args.workflow
    runs = {system: {} for system in args.systems}
    beams = {system: {} for system in args.systems}
    for system in args.systems:
        for seed in args.seeds:
            leaf, common, scores = train_parser(args, full, sources, condition, system, seed, resources, True)
            runs[system][str(seed)] = scores
            if postedit:
                beams[system][str(seed)] = decode_beam(args, leaf, common, full / 'data', sources, ('dev', 'test'))
                aux_leaf, aux_common, _ = train_parser(args, auxiliary, half, condition, system, seed, resources, False)
                decode_beam(args, aux_leaf, aux_common, auxiliary / 'data', half, ('test',))

    selection = '_'.join(args.systems) + '__' + '_'.join(map(str, args.seeds))
    report = full / condition / f'summary_{selection}.json'
    write_json(report, {'runs': runs, 'summary': summarize(runs, args.systems, args.seeds)})
    print(f'Parser scores: {report}', flush=True)
    if postedit:
        editor = (args.out / 'postedit' / 'tree_editor' / selection if args.editor_format == 'trees'
                  else args.out / 'postedit' / selection)
        write_json(editor / 'beam4.json', {'runs': beams, 'summary': summarize(beams, args.systems, args.seeds)})
        command = ['-m', 'pipeline.editor', '--train-gold', args.train, '--heldout-gold', half['test'],
                   '--dev-gold', args.dev, '--test-gold', args.test, '--output', editor,
                   '--full-beam', full / condition, '--heldout-beam', auxiliary / condition,
                   '--systems', *args.systems, '--seeds', *args.seeds, '--device', args.device,
                   '--model', args.editor_model, '--epochs', args.editor_epochs, '--seed', args.editor_seed]
        if args.editor_format == 'trees':
            command = ['-m', 'pipeline.ud_tree_editor', '--heldout-gold', half['test'],
                       '--dev-gold', args.dev, '--test-gold', args.test, '--output', editor,
                       '--full-beam', full / condition, '--heldout-beam', auxiliary / condition,
                       '--train-trees', full / 'data/train.mrg',
                       '--heldout-trees', auxiliary / 'data/test.mrg',
                       '--dev-trees', full / 'data/dev.mrg', '--test-trees', full / 'data/test.mrg',
                       '--systems', *args.systems, '--seeds', *args.seeds, '--device', args.device,
                       '--model', args.editor_model, '--epochs', args.editor_epochs, '--seed', args.editor_seed,
                       '--pos', args.editor_pos, '--lang', args.lang, '--resources', args.resources,
                       '--retag-package', args.retag_package, '--wrong-head-labels', args.wrong_head_labels]
        check_config(editor / 'config.json', {'command': list(map(str, command))})
        if not (editor / 'COMPLETE.json').is_file():
            stage(command, editor / 'editor.log', args)
        print(f'Post-editor scores: {editor / "COMPLETE.json"}', flush=True)


def main():
    args = arguments()
    if args.spec is not None:
        from .wordpos import main as shared_parser
        if args.corenlp is not None:os.environ['CORENLP_HOME']=str(args.corenlp)
        command=['--spec',str(args.spec),'--condition',args.workflow,'--stage','all',
                 '--stanza',str(args.stanza),'--device',args.device,'--systems',*args.systems,
                 '--seeds',*map(str,args.seeds)]
        if args.memory_gib is not None:command+=['--memory-gib',str(args.memory_gib)]
        return shared_parser(command)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with (args.out / '.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f'Another pipeline is using {args.out}') from None
            execute(args)
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))


if __name__ == '__main__':
    main()
