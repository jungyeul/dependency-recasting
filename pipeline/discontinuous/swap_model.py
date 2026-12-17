"""State-aware SWAP scoring with Stanza composition and transition history."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from gap.model import GAPModel
from mlgap.core import Action as EncoderAction
from parsers import swap as core
from stanza.models.constituency.lstm_model import (
    Constituent, ConstituencyComposition, SentenceBoundary, StackHistory,
)
from stanza.models.constituency.parse_tree import Tree

SCORER_VERSION = 'stanza-composition-history-v2'


@dataclass
class NeuralState:
    core: object
    queue: object
    stack: object
    history: object


class SwapModel(GAPModel):
    """Use SR-GAP's Stanza components over SWAP's own persistent stack.

    Returned items are raw lexical nodes, so re-SHIFT reads their original
    contextual vectors. Binary/unary composition changes the subtree vector;
    every executed action updates transition history. Beam branches share only
    persistent, immutable stack prefixes and the fixed encoded word queue.
    """
    def __init__(self, method, inventory, hidden_size):
        actions = inventory['actions']
        proxies = [EncoderAction(a.kind, (str(a.count),) if a.kind == 'COMPOUNDSWAP'
                                 else (a.label,) if a.label else ()) for a in actions]
        labels = sorted(set(inventory['labels']) | {a.label for a in actions if a.label})
        config = {**inventory, 'actions': proxies, 'labels': labels, 'args': {
            'hidden_size': hidden_size, 'num_lstm_layers': 2,
            'delta_embedding_dim': 100, 'num_tree_lstm_layers': 1,
            'pattn_num_layers': 0, 'lattn_d_proj': 0,
            'bert_model': None, 'bert_finetune': False, 'use_peft': False,
            'transition_hidden_size': 64,
            'constituency_composition': ConstituencyComposition.BILSTM,
            'constituent_stack': StackHistory.LSTM,
            'transition_stack': StackHistory.LSTM,
            'sentence_boundary_vectors': SentenceBoundary.EVERYTHING,
        }}
        super().__init__(config)
        self.method = method
        self.core = core
        self.transitions = actions
        self.transition_map = {action: i for i, action in enumerate(actions)}
        self.unary_limit = inventory['max_unaries']
        self.config = {**config, 'actions': actions, 'scorer': SCORER_VERSION}

    def initial(self, trees):
        words = [core.terminals(tree) for tree in trees]
        tagged = [[Tree(n.label, [Tree(n.word)]) for n in sentence] for sentence in words]
        queues = self.initial_word_queues(tagged)
        return [NeuralState(core.State(sentence, frozenset(self.config['roots'])), queue,
                            self.initial_constituents(), self.initial_transitions())
                for sentence, queue in zip(words, queues, strict=True)]

    def forward(self, states):
        def head(state, offset):
            return (state.queue[state.core.stack[-offset].head + 1].hx
                    if len(state.core.stack) >= offset else self.word_zeros)
        features = [torch.cat((
            state.queue[state.core.buffer[0].index + 1].hx if state.core.buffer else state.queue[-1].hx,
            self.transition_stack.output(state.history),
            self.constituent_stack.output(state.stack.parent if state.core.stack else state.stack),
            self.constituent_stack.output(state.stack),
            head(state, 2), head(state, 1))) for state in states]
        return self.gap_output(torch.stack(features))

    def advance(self, states, actions):
        following = [state.core.apply(action) for state, action in zip(states, actions, strict=True)]
        histories = self.push_transitions([state.history for state in states], actions)
        result = [None] * len(states)
        reductions, labels, children, bases = [], [], [], []
        for i, (state, action, next_core, history) in enumerate(
                zip(states, actions, following, histories, strict=True)):
            if action.kind == 'SHIFT':
                node = next_core.stack[-1]
                value = Constituent(node, state.queue[node.index + 1].hx.unsqueeze(0), None)
                stack = self.push_constituents([state.stack], [value])[0]
            elif action.kind in ('SWAP', 'COMPOUNDSWAP'):
                count = 1 if action.kind == 'SWAP' else action.count
                top = state.stack.value.value
                base = state.stack.parent
                for _ in range(count):
                    base = base.parent
                stack = self.push_constituents([base], [top])[0]
            elif action.kind in ('UNARY', 'BINARY-L', 'BINARY-R'):
                values = [state.stack.value.value]
                base = state.stack.parent
                if action.kind != 'UNARY':
                    values.insert(0, base.value.value)
                    base = base.parent
                reductions.append(i)
                labels.append(action.label)
                children.append([SimpleNamespace(value=value) for value in values])
                bases.append(base)
                continue
            elif action.kind == 'FINISH':
                stack = state.stack.parent
            elif action.kind == 'IDLE':
                stack = state.stack
            else:
                raise ValueError('Unknown SWAP action: ' + action.kind)
            result[i] = NeuralState(next_core, state.queue, stack, history)
        if reductions:
            composed = self.build_constituents(labels, children)
            values = [value._replace(value=following[i].stack[-1])
                      for i, value in zip(reductions, composed, strict=True)]
            stacks = self.push_constituents(bases, values)
            for i, stack in zip(reductions, stacks, strict=True):
                result[i] = NeuralState(following[i], states[i].queue, stack, histories[i])
        return result
