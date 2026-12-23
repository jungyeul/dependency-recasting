"""CCC2019 BASE feature templates over Stanza's contextual word encoder.

The transition system and seven positional features follow CCC2019. The
encoder is a controlled Stanza adaptation; the shared entry point supplies
frozen predicted POS and pretrained language representations. No head features or stack
history/composition representations are used by the scorer.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import torch
from torch import nn
from stanza.models.constituency.lstm_model import LSTMModel, ConstituencyComposition
from stanza.models.constituency.parse_tree import Tree
from stanza.models.constituency_parser import build_argparse
from stanza.models.common.pretrain import PretrainedWordVocab
from .core import State, initial_state

@dataclass
class NeuralState:
    core: State
    queue: object

class MLGapModel(LSTMModel):
    def __init__(self, config):
        args=vars(build_argparse().parse_args([]))
        args.update(config['args'])
        args['num_tree_lstm_layers']=1
        args['constituency_composition']=ConstituencyComposition.MAX
        if args['reduce_position'] is None:args['reduce_position']=args['hidden_size']//4
        vocab=PretrainedWordVocab([])
        pretrain=SimpleNamespace(emb=torch.zeros(len(vocab),1),vocab=vocab)
        labels=sorted({'@'.join(a.label) for a in config['actions'] if a.label}) or ['ROOT']
        super().__init__(pretrain,None,None,None,None,False,None,
                         config['actions'],labels,config['tags'],config['words'],
                         config.get('rare_words',[]),config['roots'],labels,1,args)
        self.config=config
        # Retain the inherited word/POS encoder and discard unused components.
        for name in ('output_layers','transition_stack','constituent_stack',
                     'transition_embedding','constituent_open_embedding',
                     'dummy_embedding','reduce_linear','constituent_reduce_lstm'):
            if hasattr(self,name):delattr(self,name)
        self.missing_feature=nn.Parameter(torch.zeros(self.hidden_size))
        nn.init.normal_(self.missing_feature,std=.05)
        hidden=config.get('classifier_hidden_size',128)
        dropout=args['predict_dropout']
        self.classifier=nn.Sequential(
            nn.Linear(7*self.hidden_size,hidden),nn.ReLU(),nn.Dropout(dropout),
            nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(dropout),
            nn.Linear(hidden,len(self.transitions)))

    def initial(self, trees):
        states=[initial_state(tree,roots=frozenset(self.config['roots'])) for tree in trees]
        tagged=[[Tree(n.label,[Tree(n.word)]) for n in state.words] for state in states]
        queues=self.initial_word_queues(tagged)
        return [NeuralState(state,queue) for state,queue in zip(states,queues)]

    @staticmethod
    def feature_positions(state):
        """Table 3, zero-based: max S1, min S0, max S0, max D1,
        min D0, max D0, i (the last shifted token). Missing positions are None.
        """
        s,d=state.s,state.d
        return (max(s[-2]) if len(s)>1 else None,
                min(s[-1]) if s else None,max(s[-1]) if s else None,
                max(d[-2]) if len(d)>1 else None,
                min(d[-1]) if d else None,max(d[-1]) if d else None,
                state.position-1 if state.position else None)

    def forward(self, states):
        features=[]
        for state in states:
            features.append(torch.cat([
                self.missing_feature if pos is None else state.queue[pos+1].hx
                for pos in self.feature_positions(state.core)]))
        return self.classifier(torch.stack(features))

    def advance(self, states, actions):
        return [NeuralState(state.core.apply(action),state.queue)
                for state,action in zip(states,actions)]
