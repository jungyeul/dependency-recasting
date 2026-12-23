"""Stanza encoders, parser-specific action scores and legal greedy decoding."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from stanza.models.constituency.lstm_model import ConstituencyComposition, SentenceBoundary, StackHistory
from stanza.models.constituency.parse_tree import Tree

from gap.model import GAPModel
from mlgap.core import Action as EncoderAction
from mlgap.model import MLGapModel
from prepare import core_for, initial_core


@dataclass
class FrontierState:
    core: object
    queue: object


def bounds(span):
    return (min(span), max(span)) if span else (None, None)


class FrontierModel(MLGapModel):
    """Use the ML-GAP Stanza encoder with a task-specific scoring head."""

    def __init__(self, method, config):
        # Stanza requires sortable, fixed transition IDs at initialization.
        # Set-based COMBINE gets an extra score for each current memory item.
        proxy_actions = [EncoderAction(action.kind, action.label or ()) for action in config['actions']]
        super().__init__({**config, 'actions': proxy_actions})
        self.method = method
        self.config = config
        self.core = core_for(method)
        self.transitions = config['actions']
        self.transition_map = {action: i for i, action in enumerate(self.transitions)}
        self.unary_limit = config['max_unaries']
        nfeatures = {'swap': 7, 'set-based': 3, 'attardi': 14}[method]
        hidden = config['classifier_hidden_size']
        dropout = config['args']['predict_dropout']
        self.classifier = nn.Sequential(
            nn.Linear(nfeatures * self.hidden_size, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, len(self.transitions)))
        if method == 'set-based':
            self.combine_index = self.transition_map[self.core.Action('COMBINE')]
            self.partner_scorer = nn.Sequential(
                nn.Linear(4 * self.hidden_size, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, 1))

    def initial(self, trees):
        words = [self.core.terminals(tree) for tree in trees]
        tagged = [[Tree(word.label, [Tree(word.word)]) for word in sentence] for sentence in words]
        queues = self.initial_word_queues(tagged)
        return [FrontierState(initial_core(self.method, self.core, sentence, self.config['roots']), queue)
                for sentence, queue in zip(words, queues, strict=True)]

    def vector(self, state, positions):
        return torch.cat([self.missing_feature if pos is None else state.queue[pos + 1].hx
                          for pos in positions])

    def feature_positions(self, core):
        if self.method == 'swap':
            positions = []
            for offset in (2, 1):
                node = core.stack[-offset] if len(core.stack) >= offset else None
                positions.extend((*bounds(node.leaves), node.head) if node else (None, None, None))
            positions.append(core.buffer[0].index if core.buffer else None)
            return positions
        if self.method == 'set-based':
            return (*bounds(core.focus), core.position if core.position < len(core.words) else None)
        # Attardi S[-1:-3], current and next I, T top, and pending label yield.
        items = [core.stack[-i] if len(core.stack) >= i else None for i in (1, 2, 3)]
        items.extend(core.input[i] if len(core.input) > i else None for i in (0, 1))
        items.append(core.temporary[-1] if core.temporary else None)
        items.append(core.target)
        return tuple(pos for item in items for pos in bounds(item.span if item else ()))

    def forward(self, states):
        return self.classifier(torch.stack([
            self.vector(state, self.feature_positions(state.core)) for state in states]))

    def partner_scores(self, states, candidates):
        vectors = [self.vector(state, (*bounds(state.core.focus), *bounds(item)))
                   for state, items in zip(states, candidates, strict=True) for item in items]
        if not vectors:
            return None
        return self.partner_scorer(torch.stack(vectors)).squeeze(-1)

    def advance(self, states, actions):
        return [FrontierState(state.core.apply(action), state.queue)
                for state, action in zip(states, actions, strict=True)]


def build_model(method, inventory, hidden_size):
    config = {**inventory, 'classifier_hidden_size': 128}
    config['args'] = {
        'hidden_size': hidden_size, 'num_lstm_layers': 2, 'delta_embedding_dim': 100,
        'num_tree_lstm_layers': 1, 'pattn_num_layers': 0, 'lattn_d_proj': 0,
        'bert_model': None, 'bert_finetune': False, 'use_peft': False,
    }
    if method == 'sr-gap':
        config['args'].update({
            'transition_hidden_size': 64,
            'constituency_composition': ConstituencyComposition.BILSTM,
            'constituent_stack': StackHistory.LSTM,
            'transition_stack': StackHistory.LSTM,
            'sentence_boundary_vectors': SentenceBoundary.EVERYTHING,
        })
        return GAPModel(config)
    config['args'].update({'word_dropout': .2, 'predict_dropout': .2, 'lstm_input_dropout': .2})
    return MLGapModel(config) if method == 'ml-gap' else FrontierModel(method, config)


def swap_unary_policy(state, limit):
    depth = 0
    node = state.stack[-1] if state.stack else None
    while node is not None and len(node.children) == 1:
        depth += 1
        node = node.children[0]
    return depth, not state.buffer and len(state.stack) == 1


def fixed_options(method, model, core):
    actions = model.transitions
    if method == 'swap':
        depth, final = swap_unary_policy(core, model.unary_limit)
        return [action if core.legal(action) and
                (action.kind != 'UNARY' or (
                    depth < model.unary_limit and
                    (not final or depth + 1 < model.unary_limit or action.label in core.roots)
                )) else None for action in actions]
    if method == 'attardi':
        # With no input, INSERT can only move items. Only consume the last
        # input entry by SHIFT/EXTRACT when the whole yield is already formed.
        dead_move = len(core.input) == 1 and bool(core.stack or core.temporary)
        return [action if (bool(action.label) or action.kind == 'NO_LABEL') == (core.phase == 'label')
                and (not dead_move or action.kind not in ('SHIFT', 'EXTRACT'))
                and core.legal(action) else None for action in actions]
    if method == 'set-based':
        return [action if action.kind != 'COMBINE'
                and (bool(action.label) or action.kind == 'NO_LABEL') == (core.phase == 'label')
                and core.legal(action) else None for action in actions]
    return [action if core.legal(action) else None for action in actions]


def scored_options(method, model, states):
    logits = model(states)
    options = [fixed_options(method, model, state.core) for state in states]
    if method == 'set-based':
        # Rightmost token identifies the memory item uniquely. Use a stable
        # order, independent of hash iteration, to break ties reproducibly.
        partners = [sorted(state.core.memory, key=max, reverse=True)
                    if state.core.phase == 'structural' and state.core.focus else []
                    for state in states]
        max_partners = max(map(len, partners))
        if max_partners:
            scores = model.partner_scores(states, partners)
            scores = scores + torch.repeat_interleave(
                logits[:, model.combine_index], torch.tensor([len(items) for items in partners],
                                                             device=logits.device),
                output_size=sum(map(len, partners)))
            columns = []
            offset = 0
            for actions, items in zip(options, partners, strict=True):
                count = len(items)
                actions.extend(model.core.Action('COMBINE', item=item) for item in items)
                actions.extend([None] * (max_partners - count))
                columns.append(nn.functional.pad(scores[offset:offset + count],
                                                  (0, max_partners - count), value=float('-inf')))
                offset += count
            logits = torch.cat((logits, torch.stack(columns)), dim=1)
    mask = [[action is not None for action in actions] for actions in options]
    for state, allowed in zip(states, mask, strict=True):
        if not any(allowed):
            raise RuntimeError(f'{method} has no legal action at step {state.core.steps}: {state.core}')
    return logits.masked_fill(~torch.tensor(mask, device=logits.device, dtype=torch.bool), float('-inf')), options


def teacher_loss(method, model, rows):
    states = model.initial([row.gold for row in rows])
    sequences = [row.actions for row in rows]
    losses, hits, count = [], 0, 0
    step = 0
    while states:
        logits, options = scored_options(method, model, states)
        gold = [sequence[step] for sequence in sequences]
        indices = []
        for choices, action in zip(options, gold, strict=True):
            try:
                indices.append(choices.index(action))
            except ValueError as error:
                raise ValueError(f'{method} gold action {action!r} masked at step {step}') from error
        targets = torch.tensor(indices, device=logits.device)
        losses.append(nn.functional.cross_entropy(logits, targets, reduction='sum'))
        hits = hits + (logits.argmax(dim=1) == targets).sum()
        count += len(states)
        advanced = model.advance(states, gold)
        step += 1
        states, remaining = [], []
        for state, sequence in zip(advanced, sequences, strict=True):
            complete = step == len(sequence)
            if state.core.finished() != complete:
                raise ValueError(f'{method} gold derivation completion mismatch at step {step}')
            if not complete:
                states.append(state)
                remaining.append(sequence)
        sequences = remaining
    return torch.stack(losses).sum() / count, int(hits), count


def output_tree(method, model, state):
    if method == 'sr-gap':
        from gap.core import restore
        return restore(state.d[0])
    if method == 'swap':
        return model.core.restore(state.result)
    return state.get_tree()


def step_limit(method, model, n):
    if method == 'swap':
        return (n * n + n - 1) * (model.unary_limit + 1) + 1
    if method == 'set-based':
        return 4 * n - 2
    if method == 'attardi':
        return 5 * n - 1
    return 2 * n * n + 6 * n


@torch.no_grad()
def decode(method, model, rows, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        states = model.initial([row.gold for row in batch])
        active = list(range(len(batch)))
        results = [None] * len(batch)
        while states:
            for state, index in zip(states, active, strict=True):
                if state.core.steps >= step_limit(method, model, len(state.core.words)):
                    raise RuntimeError(f'{method} exceeded its decoding bound on sentence {batch[index].sid}')
            logits, options = scored_options(method, model, states)
            actions = [choices[index] for choices, index in
                       zip(options, logits.argmax(dim=1).tolist(), strict=True)]
            advanced = model.advance(states, actions)
            states, remaining = [], []
            for state, index in zip(advanced, active, strict=True):
                if state.core.finished():
                    results[index] = output_tree(method, model, state.core)
                else:
                    states.append(state)
                    remaining.append(index)
            active = remaining
        predictions.extend(results)
    return predictions
