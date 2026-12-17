"""Train one direct discontinuous dependency parser and evaluate recovered arcs."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random
import time
from pipeline.common import sha256, write_json
from pipeline.dependency import parse_conllu, conllu_blocks
from . import METHODS, BACKEND_REVISION
from .prepare import backend
from .records import load_cache as load
from .runtime import build_model, optimizer, decode, score
from .constraints import CONSTRAINED_METHODS, constraint_version, validate_inventory


def save(value, path, torch):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=METHODS)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--resources', required=True, type=Path)
    parser.add_argument('--discontinuous-repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=1111)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--hidden-size', type=int, default=512)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--decoding', choices=('constrained', 'unconstrained'), default='constrained')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='one update and recovery check; never a reported run')
    args = parser.parse_args()
    if args.seed != 1111 or args.epochs != 10:
        parser.error('This experiment uses seed 1111 and ten complete passes')
    constrained = args.decoding == 'constrained'
    if constrained and args.method not in CONSTRAINED_METHODS:
        parser.error('Unknown constrained discontinuous parser')
    backend(args.discontinuous_repo)
    import numpy as np
    import torch
    import neural
    from .swap import neural_api
    neural = neural_api(neural)
    torch.set_num_threads(args.threads)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one CUDA device')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    manifest = json.loads((args.cache / 'READY.json').read_text())
    if manifest['method'] != args.method:
        raise ValueError('Cache method mismatch')
    for split, info in manifest['splits'].items():
        if sha256(args.cache / (split + '.pkl')) != info['cache_sha256']:
            raise ValueError('Cache fingerprint mismatch')
    resources = json.loads(args.resources.read_text())
    inventory = load(args.cache / 'inventory.pkl')
    if constrained:
        validate_inventory(args.method, inventory['actions'], inventory['roots'])
    train = load(args.cache / 'train.pkl')
    dev = load(args.cache / 'dev.pkl')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    protocol = dict(method=args.method, corpus=manifest['corpus'], seed=args.seed, epochs=args.epochs,
                    batch_size=args.batch_size, micro_batch_size=1, hidden_size=args.hidden_size,
                    num_lstm_layers=2, parser_lr=1e-3, transformer_lr=2e-5,
                    optimizer='AdamW', weight_decay=0., clip_norm=5., full_transformer_finetuning=True,
                    mixed_precision='BF16 autocast; FP32 weights and optimizer states',
                    checkpoint_selection='highest development dependency LAS, earliest tie',
                    decoding=args.decoding,
                    dependency_constraints=constraint_version(args.method) if constrained else None,
                    teacher_forcing='unchanged native action cross-entropy',
                    pos=manifest['pos'], backend=BACKEND_REVISION, diagnostic=args.smoke,
                    cache_sha256=sha256(args.cache / 'READY.json'),
                    source_sha256={f.name: sha256(f) for f in Path(__file__).parent.glob('*.py')},
                    resources=resources, torch=str(torch.__version__))
    if args.method in ('swap', 'compound-swap'):
        from .swap_model import SCORER_VERSION
        protocol['scorer'] = SCORER_VERSION
    run_path = output / 'run.json'
    if run_path.exists():
        previous = json.loads(run_path.read_text())
        if previous != protocol or not args.resume:
            raise ValueError('Existing run requires matching settings and --resume')
    else:
        write_json(run_path, protocol)
    if (output / 'result.json').exists():
        print('Already completed', flush=True); return
    model = build_model(neural, args.method, inventory, resources, args.hidden_size).cuda()
    opt = optimizer(model)
    transformer = [(n, p) for n, p in model.named_parameters() if n.startswith('bert_model.') and p.requires_grad]
    print(json.dumps(dict(status='initialized', corpus=manifest['corpus'], method=args.method,
                          train_sentences=len(train), trainable_transformer_parameters=sum(p.numel() for _, p in transformer))), flush=True)
    if not transformer:
        raise ValueError('Transformer fine-tuning was disabled')
    start_epoch, best_epoch, best_las = 1, 0, -1.
    if args.resume and (output / 'last.pt').exists():
        last = torch.load(output / 'last.pt', map_location='cpu', weights_only=False)
        if last['protocol'] != protocol:
            raise ValueError('Resume checkpoint settings differ')
        model.load_state_dict(last['model']); opt.load_state_dict(last['optimizer'])
        random.setstate(last['rng']['python']); np.random.set_state(last['rng']['numpy'])
        torch.set_rng_state(last['rng']['torch']); torch.cuda.set_rng_state_all(last['rng']['cuda'])
        start_epoch, best_epoch, best_las = last['epoch'] + 1, last['best_epoch'], last['best_las']
        del last
    references = parse_conllu(Path(manifest['splits']['dev']['gold_source']).read_text())
    dev_blocks = list(conllu_blocks(Path(manifest['splits']['dev']['gold_source'])))
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.monotonic(); model.train()
        order = list(range(len(train))); random.shuffle(order)
        if args.smoke:
            # Include a medium-length case; avoid a trivial one-token smoke test.
            order = sorted(order, key=lambda i: abs(len(train[i].gold.leaves) - 30))[:args.batch_size]
            probe_parameter = next(p for n, p in transformer if n.endswith('attention.self.query.weight'))
            before = probe_parameter.detach().clone()
        running_loss = running_actions = 0
        for start in range(0, len(order), args.batch_size):
            batch = [train[i] for i in order[start:start + args.batch_size]]
            total_actions = sum(len(row.actions) for row in batch)
            opt.zero_grad(set_to_none=True)
            for row in batch:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _, actions = neural.teacher_loss(args.method, model, [row])
                    weighted = loss * (actions / total_actions)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite teacher-forcing loss')
                weighted.backward()
                running_loss += float(loss.detach()) * actions; running_actions += actions
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            if start // args.batch_size % 100 == 0:
                progress = dict(epoch=epoch, batch=start // args.batch_size,
                                      sentences=min(start + len(batch), len(order)),
                                      loss=running_loss / running_actions,
                                      peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20)
                write_json(output / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
        if args.smoke:
            if not torch.isfinite(probe_parameter).all() or torch.equal(before, probe_parameter):
                raise RuntimeError('Transformer did not receive a finite update')
            sample = dev[:2]
            predictions, failures = decode(neural, args.method, model, sample, batch_size=1,
                                           constrained=constrained)
            report = score(sample, references[:2], predictions, failures, output / 'smoke', dev_blocks[:2])
            write_json(output / 'SMOKE.json', dict(loss=running_loss / running_actions,
                transformer_updated=True, peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20, evaluation=report))
            print(json.dumps(dict(status='smoke_passed', **report)), flush=True); return
        predictions, failures = decode(neural, args.method, model, dev, batch_size=1,
                                       constrained=constrained)
        metrics = score(dev, references, predictions, failures)
        if metrics['LAS'] > best_las:
            best_epoch, best_las = epoch, metrics['LAS']
            save(dict(protocol=protocol, model=model.state_dict(), epoch=epoch, dev=metrics), output / 'best.pt', torch)
            score(dev, references, predictions, failures, output / 'dev', dev_blocks)
        record = dict(epoch=epoch, loss=running_loss / running_actions, dev=metrics,
                      best_epoch=best_epoch, seconds=time.monotonic() - started)
        write_json(output / 'metrics' / f'{epoch:03d}.json', record)
        save(dict(protocol=protocol, model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                  best_epoch=best_epoch, best_las=best_las,
                  rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                           torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())), output / 'last.pt', torch)
        print(json.dumps(record), flush=True)
    selected = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model']); del selected
    test = load(args.cache / 'test.pkl')
    reference_path = Path(manifest['splits']['test']['gold_source'])
    predictions, failures = decode(neural, args.method, model, test, batch_size=1,
                                   constrained=constrained)
    result = dict(method=args.method, corpus=manifest['corpus'], seed=args.seed,
                  epochs_run=args.epochs, best_epoch=best_epoch, best_dev_LAS=best_las,
                  decoding=args.decoding,
                  dependency_constraints=constraint_version(args.method) if constrained else None,
                  test=score(test, parse_conllu(reference_path.read_text()), predictions, failures,
                             output / 'test', list(conllu_blocks(reference_path))),
                  training_exclusions=0, diagnostic=False)
    if args.method in ('swap', 'compound-swap'):
        result['scorer'] = protocol['scorer']
    write_json(output / 'result.json', result)
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
