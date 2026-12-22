"""Shared Stanza encoder with full transformer fine-tuning and strict recovery."""
import json
from pathlib import Path
from dataclasses import replace
from pipeline.common import write_json
from .data import recover, constituent_counts
from .constraints import AnchorPolicy, CONSTRAINED_METHODS, ranked_valid_columns


def install_encoder(resources):
    from stanza.models.constituency.lstm_model import LSTMModel
    from stanza.models.common.foundation_cache import load_bert, load_charlm
    from stanza.models.common.pretrain import Pretrain
    original = LSTMModel.__init__
    def initialize(self, pt, forward_charlm, backward_charlm, bert_model, bert_tokenizer,
                   force_bert_saved, peft_name, transitions, constituents, tags, words,
                   rare_words, root_labels, constituent_opens, unary_limit, args):
        files = resources['resources']
        args = {**args, 'bert_model': resources['transformer'], 'bert_finetune': True,
                'stage1_bert_finetune': False, 'bert_hidden_layers': 4,
                'bert_finetune_layers': None, 'use_peft': False,
                'tag_embedding_dim': 20}
        pt = Pretrain(files['pretrain']) if files.get('pretrain') else pt
        forward_charlm = load_charlm(files['forward_charlm']) if files.get('forward_charlm') else None
        backward_charlm = load_charlm(files['backward_charlm']) if files.get('backward_charlm') else None
        bert_model, bert_tokenizer = load_bert(resources['transformer'], local_files_only=True)
        bert_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        return original(self, pt, forward_charlm, backward_charlm, bert_model, bert_tokenizer,
                        True, None, transitions, constituents, tags, words, rare_words,
                        root_labels, constituent_opens, unary_limit, args)
    LSTMModel.__init__ = initialize


def build_model(neural, method, inventory, resources, hidden_size=512):
    from .swap import neural_api
    neural = neural_api(neural)
    install_encoder(resources)
    model = neural.build_model(method, inventory, hidden_size)
    original = model.initial
    # Do not pass gold projections or dependency arcs to parser initialization.
    def initial(trees):
        flat = []
        for tree in trees:
            terminals = tuple(replace(n, children=()) for n in sorted(
                (n for n in tree.nodes() if n.preterminal), key=lambda n: n.index))
            flat.append(type(tree)('INPUT', terminals))
        return original(flat)
    model.initial = initial
    # Frozen language models are reconstructed from the shared resource bundle.
    prefixes = ('embedding.', 'forward_charlm.', 'backward_charlm.')
    trainable = {n for n, v in model.named_parameters() if v.requires_grad}
    original_state, original_load = model.state_dict, model.load_state_dict
    def state_dict(*args, **kwargs):
        return {k: v for k, v in original_state(*args, **kwargs).items()
                if not k.startswith(prefixes) or k in trainable}
    def load_state_dict(state, *args, **kwargs):
        result = original_load(state, strict=False)
        if result.unexpected_keys or any(k in trainable or not k.startswith(prefixes)
                                         for k in result.missing_keys):
            raise ValueError('Checkpoint missing trainable weights: ' + str(result))
        return result
    model.state_dict, model.load_state_dict = state_dict, load_state_dict
    return model


def optimizer(model):
    import torch
    groups = [[], []]
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups[name.startswith('bert_model.')].append(parameter)
    if not all(groups):
        raise ValueError('Both parser and transformer must have trainable parameters')
    return torch.optim.AdamW([dict(params=groups[0], lr=1e-3),
                              dict(params=groups[1], lr=2e-5)], weight_decay=0.)


def decode(neural, method, model, rows, batch_size=4, constrained=False, ranked_constraints=True):
    from .swap import neural_api
    neural = neural_api(neural)
    import torch
    if constrained and method not in CONSTRAINED_METHODS:
        raise ValueError('Unknown constrained discontinuous parser: ' + method)
    predictions, failures = [], []
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                           enabled=next(model.parameters()).is_cuda):
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            states = model.initial([r.gold for r in batch])
            active, results, reasons = list(range(len(batch))), [None] * len(batch), [None] * len(batch)
            while states:
                keep, indices = [], []
                for state, index in zip(states, active, strict=True):
                    if state.core.steps >= neural.step_limit(method, model, len(state.core.words)):
                        reasons[index] = 'decoding step bound'
                    elif not any(neural.fixed_options(method, model, state.core)) and not (
                        method == 'set-based' and state.core.phase == 'structural' and
                        state.core.focus and state.core.memory):
                        reasons[index] = 'no legal action'
                    else:
                        keep.append(state); indices.append(index)
                states, active = keep, indices
                if not states:
                    break
                logits, options = neural.scored_options(method, model, states)
                if constrained and ranked_constraints and method in ('swap', 'compound-swap'):
                    values = logits.float().cpu().tolist()
                    retained, actions = [], []
                    for i, (state, choices, scores) in enumerate(zip(states, options, values, strict=True)):
                        policy = AnchorPolicy(method, state.core, model.transitions)
                        columns = ranked_valid_columns(policy, choices, scores, 1)
                        if columns:
                            retained.append(i); actions.append(choices[columns[0]])
                        else:
                            reasons[active[i]] = 'no dependency-valid action in the learned inventory'
                    if not retained:
                        break
                    states = [states[i] for i in retained]
                    active = [active[i] for i in retained]
                else:
                    if constrained:
                        masks = [AnchorPolicy(method, state.core, model.transitions).mask(choices)
                                 for state, choices in zip(states, options, strict=True)]
                        retained = [i for i, mask in enumerate(masks) if any(mask)]
                        for i, mask in enumerate(masks):
                            if not any(mask):
                                reasons[active[i]] = 'no dependency-valid action in the learned inventory'
                        if not retained:
                            break
                        logits = logits[retained]
                        logits = logits.masked_fill(~torch.tensor(
                            [masks[i] for i in retained], device=logits.device, dtype=torch.bool),
                            float('-inf'))
                        states = [states[i] for i in retained]
                        options = [options[i] for i in retained]
                        active = [active[i] for i in retained]
                    actions = [choices[i] for choices, i in zip(options, logits.argmax(1).tolist(), strict=True)]
                advanced = model.advance(states, actions)
                states, indices = [], []
                for state, index in zip(advanced, active, strict=True):
                    if state.core.finished():
                        try:
                            results[index] = neural.output_tree(method, model, state.core)
                        except ValueError as error:
                            reasons[index] = 'tree extraction: ' + str(error)
                    else:
                        states.append(state); indices.append(index)
                active = indices
            predictions.extend(results); failures.extend(reasons)
    return predictions, failures


def score(rows, references, predictions, failures=None, prefix=None, blocks=None):
    if not (len(rows) == len(references) == len(predictions)):
        raise ValueError('Prediction count differs from the full reference split')
    total = uas = las = full_las = malformed = matched = gold_count = predicted_count = 0
    records, valid_conllu = [], []
    failures = failures or [None] * len(rows)
    for i, (row, reference, prediction, failure) in enumerate(zip(rows, references, predictions, failures, strict=True)):
        m, g, p = constituent_counts(row.gold, prediction)
        matched += m; gold_count += g; predicted_count += p
        total += reference.n
        try:
            tags = [n.label for n in sorted((n for n in row.gold.nodes() if n.preterminal), key=lambda n: n.index)]
            predicted = recover(prediction, reference)
            actual_tags = [n.label for n in sorted((n for n in prediction.nodes() if n.preterminal), key=lambda n: n.index)]
            if tags != actual_tags:
                raise ValueError('Predicted POS changed')
            for gold, actual in zip(reference.tokens, predicted.tokens, strict=True):
                correct = gold.head == actual.head
                uas += correct
                las += correct and gold.deprel.split(':')[0] == actual.deprel.split(':')[0]
                full_las += correct and gold.deprel == actual.deprel
            record = dict(id=row.sid, valid=True, heads=[t.head for t in predicted.tokens],
                          deprels=[t.deprel for t in predicted.tokens])
            if blocks is not None:
                lines = []
                for line in blocks[i]:
                    fields = line.split('\t')
                    if not line.startswith('#') and fields[0].isdigit():
                        token = predicted.tokens[int(fields[0]) - 1]
                        fields[6:8] = [str(token.head), token.deprel]
                        line = '\t'.join(fields)
                    lines.append(line)
                valid_conllu.append('\n'.join(lines))
        except ValueError as error:
            malformed += 1
            record = dict(id=row.sid, valid=False, error=failure or str(error), heads=None, deprels=None)
        records.append(record)
    result = dict(sentences=len(rows), tokens=total, malformed_sentences=malformed,
                  malformed_percent=100 * malformed / len(rows),
                  UAS=100 * uas / total, LAS=100 * las / total, LAS_full=100 * full_las / total,
                  correct_heads=uas, correct_labeled_arcs=las,
                  projection_F1=200 * matched / (gold_count + predicted_count) if gold_count + predicted_count else 0.,
                  evaluation='fixed input tokens; all tokens including punctuation; malformed sentences receive zero; LAS ignores relation subtypes as in CoNLL-18')
    if prefix is not None:
        prefix = Path(prefix)
        prefix.with_suffix('.predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
        prefix.with_suffix('.mrg').write_text(''.join((t.bracket() if t is not None else '# FAILED') + '\n' for t in predictions))
        if blocks is not None:
            prefix.with_suffix('.valid.conllu').write_text('\n\n'.join(valid_conllu) + '\n\n')
        write_json(prefix.with_suffix('.scores.json'), result)
    return result
