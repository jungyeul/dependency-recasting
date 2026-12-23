"""Decode saved discontinuous parsers with explicit dependency constraints."""
import argparse
import json
from pathlib import Path
import random

from pipeline.common import sha256, write_json
from pipeline.dependency import parse_conllu, conllu_blocks
from . import METHODS
from .constraints import constraint_version, validate_inventory
from .prepare import backend
from .records import load_cache
from .runtime import build_model, decode, score
from .beam import decode as beam_decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--discontinuous-repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--splits', choices=('dev', 'test'), nargs='+', default=['dev', 'test'])
    parser.add_argument('--decoding', choices=('constrained', 'unconstrained'), default='constrained')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--beam-size', type=int, default=1,
                        help='1 preserves greedy decoding; use 4 for the beam comparison')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.beam_size < 1 or args.batch_size < 1:
        parser.error('Beam size and batch size must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output directory; saved predictions are never overwritten')
    backend(args.discontinuous_repo)
    import numpy as np
    import torch
    import neural
    from .swap import neural_api
    neural = neural_api(neural)
    torch.set_num_threads(args.threads)
    random.seed(1111); np.random.seed(1111); torch.manual_seed(1111)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1111)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    ready = json.loads((args.cache / 'READY.json').read_text())
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    protocol = saved['protocol']; method = protocol['method']
    if method not in METHODS or method != ready['method'] or protocol['corpus'] != ready['corpus']:
        raise ValueError('Checkpoint and cache refer to different parsers or corpora')
    if sha256(args.cache / 'READY.json') != protocol['cache_sha256']:
        raise ValueError('Checkpoint and prepared-cache fingerprints differ')
    if method in ('swap', 'compound-swap'):
        from .swap_model import SCORER_VERSION
        if protocol.get('scorer') != SCORER_VERSION:
            raise ValueError('SWAP scorer version differs; use the frozen source recorded by that checkpoint')
    inventory = load_cache(args.cache / 'inventory.pkl')
    constrained = args.decoding == 'constrained'
    if constrained:
        validate_inventory(method, inventory['actions'], inventory['roots'])
    resources = json.loads(args.resources.read_text())
    model = build_model(neural, method, inventory, resources, protocol['hidden_size'])
    model.load_state_dict(saved['model'])
    selected_epoch = saved['epoch']; del saved
    model.to(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(method=method, corpus=ready['corpus'], decoding=args.decoding,
                  search='greedy' if args.beam_size == 1 else 'beam', beam_size=args.beam_size,
                  dependency_constraints=constraint_version(method) if constrained else None,
                  checkpoint_sha256=sha256(args.checkpoint), selected_epoch=selected_epoch,
                  checkpoint_selected_with=protocol.get('decoding', 'unconstrained'),
                  checkpoint_dependency_constraints=protocol.get('dependency_constraints'),
                  checkpoint_search=protocol.get('search', 'greedy'),
                  decoder_source_sha256={f.name: sha256(f) for f in Path(__file__).parent.glob('*.py')},
                  checkpoint_selection=protocol['checkpoint_selection'], splits={})
    if method in ('swap', 'compound-swap'):
        report['scorer'] = protocol['scorer']
        report['constraint_evaluation'] = ('ranked exact certification; inaccessible closing-partner pruning'
                                           if constrained else None)
    if args.beam_size > 1:
        report['beam_scoring'] = 'sum of native-legal action log probabilities; dependency mask after normalization; no length penalty'
    for split in args.splits:
        info = ready['splits'][split]; cache = args.cache / (split + '.pkl')
        if sha256(cache) != info['cache_sha256']:
            raise ValueError('Prepared split fingerprint differs')
        rows = load_cache(cache)
        source = Path(info['gold_source'])
        if sha256(source) != info['gold_sha256']:
            raise ValueError('Gold reference fingerprint differs')
        if args.beam_size == 1:
            trees, failures = decode(neural, method, model, rows, args.batch_size, constrained)
        else:
            trees, failures = beam_decode(neural, method, model, rows, args.batch_size, constrained, args.beam_size)
        report['splits'][split] = score(rows, parse_conllu(source.read_text()), trees, failures,
                                        args.output / split, list(conllu_blocks(source)))
    write_json(args.output / 'result.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
