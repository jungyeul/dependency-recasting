"""Stanza neural constituency model with CC2017 SR-GAP control flow.

This is a neural adaptation, not the CC2017 sparse perceptron scorer.
The persistent full stack stores S+D, with an additional pointer to S.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import torch
from torch import nn
from stanza.models.constituency.lstm_model import LSTMModel, Constituent
from stanza.models.constituency.parse_tree import Tree
from stanza.models.constituency_parser import build_argparse
from stanza.models.common.pretrain import PretrainedWordVocab
from .core import State, Node

@dataclass
class NeuralState:
    core: State
    queue: object
    full: object
    split: object
    history: object

class GAPModel(LSTMModel):
    def __init__(self, config):
        args=vars(build_argparse().parse_args([]))
        args.update(config['args'])
        if args['num_tree_lstm_layers'] is None: args['num_tree_lstm_layers']=1
        if args['reduce_position'] is None: args['reduce_position']=args['hidden_size']//4
        # There is no fixed pretrained resource in this baseline. A zero,
        # frozen channel accompanies Stanza's trainable delta embeddings.
        vocab=PretrainedWordVocab([])
        pt=SimpleNamespace(emb=torch.zeros(len(vocab),1),vocab=vocab)
        super().__init__(pt,None,None,None,None,False,None,
            config['actions'],config['labels'],config['tags'],config['words'],
            config['rare_words'],config['roots'],config['labels'],1,args)
        self.config=config
        self.gap_output=nn.Sequential(nn.Linear(5*self.hidden_size+self.transition_hidden_size,self.hidden_size),nn.ReLU(),nn.Dropout(args['predict_dropout']),nn.Linear(self.hidden_size,len(self.transitions)))
        # The inherited three-channel classifier is not used for split-stack states.
        del self.output_layers

    def initial(self, trees):
        words=[tuple(sorted((n for n in t.nodes() if n.preterminal),key=lambda n:n.index)) for t in trees]
        tagged=[[Tree(n.label,[Tree(n.word)]) for n in sent] for sent in words]
        queues=self.initial_word_queues(tagged)
        out=[]
        for sent,q in zip(words,queues):
            empty=self.initial_constituents()
            out.append(NeuralState(State(sent,frozenset(self.root_labels)),q,empty,empty,self.initial_transitions()))
        return out

    def forward(self, states):
        def head(q,nodes): return q[nodes[-1].head+1].hx if nodes else self.word_zeros
        hx=[torch.cat((s.queue[s.core.position+1].hx,
                       self.transition_stack.output(s.history),
                       self.constituent_stack.output(s.split),
                       self.constituent_stack.output(s.full),
                       head(s.queue,s.core.s),head(s.queue,s.core.d))) for s in states]
        return self.gap_output(torch.stack(hx))

    def advance(self, states, actions):
        cores=[s.core.apply(a) for s,a in zip(states,actions)]
        histories=self.push_transitions([s.history for s in states],actions)
        results=[None]*len(states); reduce_indices=[]; labels=[]; children=[]
        for i,(s,a,c,hist) in enumerate(zip(states,actions,cores,histories)):
            if a.kind=='IDLE': results[i]=NeuralState(c,s.queue,s.full,s.split,hist)
            elif a.kind=='GAP': results[i]=NeuralState(c,s.queue,s.full,s.split.parent,hist)
            elif a.kind=='SHIFT':
                value=Constituent(c.d[-1],s.queue[c.position].hx.unsqueeze(0),None)
                full=self.push_constituents([s.full],[value])[0]
                results[i]=NeuralState(c,s.queue,full,s.full,hist)
            else:
                reduce_indices.append(i); labels.append(a.label)
                pair=[s.full.value.value]
                if a.kind!='UNARY': pair.append(s.split.value.value)
                pair.sort(key=lambda v:min(v.value.leaves))
                children.append([SimpleNamespace(value=v) for v in pair])
        if reduce_indices:
            composed=self.build_constituents(labels,children)
            for i,v in zip(reduce_indices,composed):
                s,a,c,hist=states[i],actions[i],cores[i],histories[i]
                v=v._replace(value=c.d[-1])
                if a.kind=='UNARY': base=s.full.parent; split=s.split
                else:
                    skipped=[]; cursor=s.full.parent
                    for _ in s.core.d[:-1]: skipped.append(cursor.value.value); cursor=cursor.parent
                    base=s.split.parent
                    for previous in reversed(skipped): base=self.push_constituents([base],[previous])[0]
                    split=base
                full=self.push_constituents([base],[v])[0]
                results[i]=NeuralState(c,s.queue,full,split,hist)
        return results
