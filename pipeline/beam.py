"""Batched beam search using the trained parser's state and action scores."""
import json

import torch


@torch.inference_mode()
def beam_decode(model, trees, batch_size, policy, width=4):
    """Return the best completed derivation or None for every input sentence."""
    predictions = [None] * len(trees)
    for start in range(0, len(trees), batch_size):
        initial = model.initial_state_from_gold_trees(trees[start:start + batch_size])
        beams = [(start + index, [state]) for index, state in enumerate(initial)]
        while beams:
            live = [state for _, beam in beams for state in beam if not state.finished(model)]
            if not live:
                for index, beam in beams:
                    tree = beam[0].get_tree(model)
                    predictions[index] = tree.reverse() if model.reverse_sentence else tree
                break
            scores = iter(model.forward(live).log_softmax(dim=1).cpu().tolist())
            choices, chosen, groups = [], [], []
            for index, beam in beams:
                candidates = []
                for state in beam:
                    if state.finished(model):
                        candidates.append((state.score, state, None))
                        continue
                    logits = next(scores)
                    # A dead hypothesis contributes no extensions. Match the
                    # canonical parser's state-dependent transition limit.
                    limit = max(len(state.word_queue) * 20,
                                (4 * state.sentence_length + 2) * (model.unary_limit + 3)
                                + state.sentence_length + 2)
                    if state.num_transitions >= limit:
                        continue
                    accepted = 0
                    for column in sorted(range(len(logits)), key=logits.__getitem__, reverse=True):
                        action = model.transitions[column]
                        legal = (policy.reason(action, state, model) is None if policy
                                 else action.is_legal(state, model))
                        if legal:
                            candidates.append((state.score + logits[column], state, action))
                            accepted += 1
                            if accepted == width:
                                break
                if not candidates:
                    continue
                slots = []
                for score, state, action in sorted(candidates, key=lambda x: x[0], reverse=True)[:width]:
                    if action is None:
                        slots.append(state)
                    else:
                        slots.append(len(choices))
                        choices.append(action)
                        chosen.append(state._replace(score=score))
                groups.append((index, slots))
            updated = model.bulk_apply(chosen, choices, fail=True) if choices else []
            beams = []
            for index, slots in groups:
                beam = [updated[slot] if isinstance(slot, int) else slot for slot in slots]
                if beam[0].finished(model):
                    # Future log probabilities are nonpositive.
                    tree = beam[0].get_tree(model)
                    predictions[index] = tree.reverse() if model.reverse_sentence else tree
                else:
                    beams.append((index, beam))
    return predictions


def main():
    import argparse
    from pathlib import Path

    from stanza.models import constituency_parser
    from stanza.models.common.utils import set_random_seed
    from stanza.models.constituency import retagging, tree_reader
    from stanza.models.constituency.dependency_constraints import DependencyPolicy
    from stanza.models.constituency.trainer import Trainer
    from stanza.models.constituency.utils import retag_trees

    from .common import read_json, write_json
    from .constraints import recover_without_fixing
    from .data import evaluate_predictions

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'prepared', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--splits', nargs='+', choices=('dev', 'test'), required=True)
    parser.add_argument('--gold-files', nargs='+', type=Path, required=True)
    parser.add_argument('--condition', choices=('constrained', 'unconstrained'), default='constrained')
    parser.add_argument('--bert-model', type=Path, help='Relocated copy of the SAME pretrained encoder/tokenizer snapshot')
    parser.add_argument('--pretagged', action='store_true', help='Inputs already contain the frozen predicted POS tags')
    parser.add_argument('native', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    settings = constituency_parser.parse_args(['--mode', 'predict', *args.native[1:]])
    set_random_seed(settings['seed'])
    tagger = retagging.build_retag_pipeline(settings)
    resources = {key: settings[key] for key in ('device', 'wordvec_pretrain_file',
                                                'charlm_forward_file', 'charlm_backward_file')}
    cache = tagger[0].foundation_cache if tagger else None
    if args.bert_model:
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        params = dict(saved['params']); params['config'] = dict(params['config'])
        params['config']['bert_model'] = str(args.bert_model.resolve())
        model = Trainer.model_from_params(params, saved.get('bert_lora'), resources, cache).eval()
        del params, saved
    else:
        trainer = Trainer.load(str(args.checkpoint), args=resources, foundation_cache=cache)
        model = trainer.model.eval()
    spec = read_json(args.prepared / 'dependency_constraints.json')
    if args.condition == 'constrained':
        if model.args.get('dependency_constraint_config') != spec:
            raise ValueError('Beam-4 requires the same constrained training roles')
        policy = DependencyPolicy(spec['relation_labels'], model.tags)
    else:
        if model.args.get('dependency_constraint_config') is not None:
            raise ValueError('Unconstrained beam decoding cannot use a constrained checkpoint')
        policy = None
    args.output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for split, gold in zip(args.splits, args.gold_files, strict=True):
        trees = tree_reader.read_treebank(str(args.prepared / f'{split}.mrg'))
        tagged = retag_trees(trees, tagger, xpos=settings['retag_xpos']) if tagger else trees
        order = sorted(range(len(tagged)), key=lambda i: len(tagged[i]), reverse=True)
        decoded = beam_decode(model, [tagged[i] for i in order], max(1, settings['eval_batch_size'] // 4), policy)
        lines = [None] * len(trees)
        for index, tree in zip(order, decoded, strict=True):
            if tree is not None:
                lines[index] = settings['predict_format'].format(tree)
        predictions = args.output / f'{split}.pred.mrg'
        predictions.write_text(''.join((tree or '').strip() + '\n' for tree in lines), encoding='utf-8')
        result = evaluate_predictions(gold, predictions, args.output, split,
                                      recover_without_fixing if policy else None,
                                      allow_incomplete=True)
        if policy and (result['valid_percent'] not in (None, 100) or result['ua_arcs']):
            raise ValueError('A constrained beam prediction failed validity checks')
        with (args.output / f'{split}.raw.jsonl').open('w', encoding='utf-8') as stream:
            for index, tree in enumerate(lines, 1):
                stream.write(json.dumps({'sentence': index, 'tree': tree}, ensure_ascii=False) + '\n')
        scores[split] = result
    write_json(args.output / 'run.json', {'status': 'complete', 'checkpoint_condition': args.condition, 'beam_width': 4,
                                          'pos_condition': 'predicted' if tagger or args.pretagged else 'gold', 'results': scores})


if __name__ == '__main__':
    main()
