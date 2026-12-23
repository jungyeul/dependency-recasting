"""Three-corpus CC2017 SR-GAP oracle layer; original transitions retained.
English support uses the shared language-specific head policy. A colon POS tag
is a real terminal, never a temporary binary node. No neural model is loaded.
"""
from dataclasses import dataclass, field
from collections import Counter
import re

"""Shared German/English rules for the two headed three-corpus notebooks.

German selection preserves the earlier CC2017 implementation. English selection
follows find_head in the authors' discbracket_to_ctbk.py: left/right prioritize
categories; leftdis/rightdis prioritize positions; fallback uses the first
ordinary left/right direction. LIKE aliases are expanded without relabelling
gold trees. Unary nodes inherit their only child's head, including PRT|ADVP.
No dependency-derived head information is used.
"""
from collections import Counter


class HeadRules:
    def __init__(self, text, profile='german'):
        if profile not in ('german','english'):
            raise ValueError('Head-rule profile must be german or english')
        self.profile = profile
        entries = {}
        for line in text.splitlines():
            fields = line.upper().split()
            if len(fields)<2 or fields[0].startswith('%'):
                continue
            entries.setdefault(fields[0],[]).append((fields[1],tuple(fields[2:])))
        if profile == 'german':
            entries.setdefault('PN',[]).append(('LEFT-TO-RIGHT',()))
        self.rules = {}
        def resolve(label, active=()):
            if label in active:
                raise ValueError('Cyclic head-rule alias: '+label)
            if label in self.rules:
                return self.rules[label]
            if label not in entries:
                raise ValueError('Unknown head-rule alias: '+label)
            rules = []
            for direction,cats in entries[label]:
                if direction == 'LIKE':
                    if len(cats)!=1:
                        raise ValueError('LIKE requires one category')
                    rules.extend(resolve(cats[0],active+(label,)))
                else:
                    expected = {'LEFT-TO-RIGHT','RIGHT-TO-LEFT'} if profile=='german' else {'LEFT','RIGHT','LEFTDIS','RIGHTDIS','LEFT-TO-RIGHT','RIGHT-TO-LEFT'}
                    if direction not in expected:
                        raise ValueError('Unsupported direction '+direction)
                    rules.append((direction,cats))
            self.rules[label] = tuple(rules)
            return self.rules[label]
        for label in entries:
            resolve(label)
        self.missing = Counter()
        self.unary_without_rule = Counter()

    def choose(self,node):
        return self.choose_labels(node.label,tuple(child.label for child in node.children))

    def choose_labels(self,label,children):
        if not children:
            raise ValueError('Head selection requires children')
        rules = self.rules.get(label,())
        if self.profile == 'english' and len(children)==1:
            if not rules:
                self.unary_without_rule[label] += 1
            return 0
        if not rules:
            self.missing[label] += 1
            if self.profile == 'english':
                raise ValueError('No English head rule for multi-child constituent '+label)
            return 0  # original CC2017 unknown-category fallback
        for direction,priority in rules:
            left = direction in ('LEFT','LEFT-TO-RIGHT','LEFTDIS')
            indices = range(len(children)) if left else range(len(children)-1,-1,-1)
            if direction in ('LEFTDIS','RIGHTDIS'):
                for i in indices:
                    if children[i] in priority:
                        return i
            else:
                for category in priority:
                    for i in indices:
                        if children[i] == category:
                            return i
        if self.profile == 'german':
            for direction,_ in rules:
                indices = range(len(children)) if direction=='LEFT-TO-RIGHT' else range(len(children)-1,-1,-1)
                for i in indices:
                    if not children[i].startswith('$'):
                        return i
            return 0 if rules[0][0]=='LEFT-TO-RIGHT' else len(children)-1
        for direction,_ in rules:
            if direction in ('LEFT','LEFT-TO-RIGHT'):
                return 0
            if direction in ('RIGHT','RIGHT-TO-LEFT'):
                return len(children)-1
        raise ValueError('English head rule has no matching category or fallback: '+label)


@dataclass(eq=False)
class Node:
    label: str
    children: tuple = ()
    index: int = -1
    word: str = ''
    head: int = -1
    parent: object = field(default=None, repr=False)

    @property
    def preterminal(self): return self.index >= 0
    @property
    def leaves(self):
        return (self.index,) if self.preterminal else tuple(sorted(i for c in self.children for i in c.leaves))
    @property
    def temporary(self): return not self.preterminal and self.label.endswith(':')
    def nodes(self):
        yield self
        for c in self.children: yield from c.nodes()
    def bracket(self):
        if self.preterminal: return '('+self.label+' '+str(self.index)+'='+self.word.replace('(', '#LRB#').replace(')', '#RRB#')+')'
        return '(' + self.label + ' ' + ' '.join(c.bracket() for c in self.children) + ')'

def read_tree(line):
    # The prepared discbracket writer escapes literal parentheses in words.
    tokens = re.findall(r'\(|\)|[^\s()]+', line)
    p = 0
    def read():
        nonlocal p
        assert tokens[p] == '('; label = tokens[p+1]; p += 2
        if tokens[p] != '(':
            idx, word = tokens[p].split('=', 1); p += 1
            node = Node(label, index=int(idx), word=word.replace('#LRB#','(').replace('#RRB#',')'), head=int(idx))
        else:
            children = []
            while tokens[p] == '(': children.append(read())
            node = Node(label, tuple(sorted(children, key=lambda c: min(c.leaves))))
        assert tokens[p] == ')'; p += 1
        return node
    tree = read(); assert p == len(tokens)
    assert sorted(tree.leaves) == list(range(len(tree.leaves)))
    return tree

def transform(tree, rules):
    """Head annotate, head-outward order-0 binarize, then merge unaries."""
    def binary(n):
        if n.preterminal: return Node(n.label, index=n.index, word=n.word, head=n.index)
        # Head rules apply to the original children before binarization.
        h = rules.choose(n)
        children = [binary(c) for c in n.children]
        head = children[h].head
        while len(children) > 2 and h > 0:
            children[h-1:h+1] = [Node(n.label+':', tuple(children[h-1:h+1]), head=head)]; h -= 1
        while len(children) > 2:
            children[h:h+2] = [Node(n.label+':', tuple(children[h:h+2]), head=head)]
        return Node(n.label, tuple(children), head=head)
    def unary(n):
        for c in n.children: unary(c)
        if len(n.children) == 1 and not n.children[0].preterminal:
            c=n.children[0]; n.label += '@'+c.label; n.children=c.children
        for c in n.children: c.parent=n
    result=binary(tree); unary(result)
    return result

def restore(n):
    if n.preterminal: return Node(n.label,index=n.index,word=n.word,head=n.head)
    children=[]
    for c in n.children:
        r=restore(c)
        if c.temporary: children.extend(r.children)
        else: children.append(r)
    labels=n.label.split('@')
    out=Node(labels[-1],tuple(sorted(children,key=lambda c:min(c.leaves))),head=n.head)
    for label in reversed(labels[:-1]): out=Node(label,(out,),head=n.head)
    return out

@dataclass(frozen=True, order=True)
class Action:
    kind: str
    label: str = ''

SHIFT=Action('SHIFT')
GAP=Action('GAP')
IDLE=Action('IDLE')

@dataclass
class State:
    words: tuple
    roots: frozenset
    s: tuple = ()
    d: tuple = ()
    position: int = 0
    last: Action = None
    steps: int = 0
    def finished(self):
        return self.position == len(self.words) and not self.s and len(self.d)==1 and self.d[0].label in self.roots
    def legal(self,a):
        if a.kind=='IDLE': return self.finished()
        if self.finished(): return False
        if a.kind=='SHIFT': return self.position<len(self.words) and self.last!=GAP
        if a.kind=='GAP':
            return bool(self.d) and len(self.s)>1 and (not self.d[-1].temporary or any(not n.temporary for n in self.s[:-1]))
        if a.kind=='UNARY':
            return bool(self.d) and (self.last==SHIFT or (not self.s and len(self.d)==1 and self.position==len(self.words) and self.d[0].label not in self.roots and a.label in self.roots))
        if a.kind not in ('LEFT','RIGHT') or not self.s or not self.d: return False
        left,right=self.s[-1],self.d[-1]
        if left.temporary and right.temporary: return False
        final=self.position==len(self.words) and len(self.s)==len(self.d)==1
        if final: return a.label in self.roots
        if a.label in self.roots: return False
        if a.label.endswith(':'):
            if self.position==len(self.words) and not any(not n.temporary for n in self.s[:-1]+self.d[:-1]): return False
            if a.kind=='LEFT': return not right.temporary
            return not left.temporary
        return True
    def apply(self,a, check=True):
        if check and not self.legal(a): raise ValueError(f'Illegal {a} at {self.position}: S={[n.label for n in self.s]} D={[n.label for n in self.d]} last={self.last}')
        s,d,p=self.s,self.d,self.position
        if a.kind=='SHIFT': s=s+d; d=(self.words[p],); p+=1
        elif a.kind=='GAP': s,d=s[:-1],(s[-1],)+d
        elif a.kind=='UNARY': d=d[:-1]+(Node(a.label,(d[-1],),head=d[-1].head),)
        elif a.kind in ('LEFT','RIGHT'):
            left,right=s[-1],d[-1]
            head=left.head if a.kind=='LEFT' else right.head
            node=Node(a.label,tuple(sorted((left,right),key=lambda c:min(c.leaves))),head=head)
            s,d=s[:-1]+d[:-1],(node,)
        return State(self.words,self.roots,s,d,p,a,self.steps+1)

def oracle(tree):
    words=tuple(sorted((n for n in tree.nodes() if n.preterminal),key=lambda n:n.index))
    state=State(words,frozenset((tree.label,))); actions=[]
    # Identity-based gold frontier, independent of reconstructed State nodes.
    s=[]; d=[]; p=0
    while not (p==len(words) and not s and len(d)==1 and d[0] is tree):
        if not d: a=SHIFT
        else:
            top=d[-1]; parent=top.parent
            if parent is None: raise ValueError('Reached gold root before termination')
            if len(parent.children)==1: a=Action('UNARY',parent.label)
            elif s and s[-1].parent is parent:
                a=Action('LEFT' if parent.head==s[-1].head else 'RIGHT',parent.label)
            elif any(c.parent is parent for c in s): a=GAP
            else: a=SHIFT
        state=state.apply(a); actions.append(a)
        if a==SHIFT: s.extend(d); d=[words[p]]; p+=1
        elif a==GAP: d.insert(0,s.pop())
        elif a.kind=='UNARY': d[-1]=parent
        else: s.pop(); d.pop(); s.extend(d); d=[parent]
        if len(actions)>len(words)**2+5*len(words): raise ValueError('Oracle failed to terminate')
    assert state.finished()
    assert state.d[0].bracket()==tree.bracket()
    return tuple(actions)

def signature(tree):
    return Counter((n.label,n.leaves) for n in tree.nodes() if not n.preterminal)

def terminals(tree):
    return tuple(sorted((n for n in tree.nodes() if n.preterminal),key=lambda n:n.index))

def is_discontinuous(tree):
    return any(not n.preterminal and max(n.leaves)-min(n.leaves)+1!=len(n.leaves) for n in tree.nodes())

def format_action(action):
    return action.kind+("("+action.label+")" if action.label else "")

def format_items(items):
    return "["+", ".join(n.label+"{"+",".join(map(str,n.leaves))+"}" for n in items)+"]"

TRACE_HEADERS=["Step","Action","S (bottom → top)","D (bottom → top)","Unshifted words"]

def round_trip(gold,keep_trace=False,rules=None):
    if rules is None:
        raise ValueError("Supply the corpus-specific head rules")
    transformed=transform(gold,rules)
    actions=oracle(transformed)
    words=tuple(Node(n.label,index=n.index,word=n.word,head=n.index) for n in terminals(gold))
    state=State(words,frozenset((transformed.label,)))
    trace=[]
    for step,action in enumerate(actions,1):
        state=state.apply(action)
        if keep_trace:
            trace.append([step,format_action(action),format_items(state.s),format_items(state.d),
                          " ".join(n.word for n in words[state.position:])])
    assert state.finished()
    actual=state.d[0]
    assert actual.bracket()==transformed.bracket()
    assert Counter((n.label,n.leaves,n.head) for n in actual.nodes())==Counter((n.label,n.leaves,n.head) for n in transformed.nodes())
    rebuilt=restore(actual)
    assert rebuilt.bracket()==gold.bracket() and signature(rebuilt)==signature(gold)
    assert [(n.index,n.word,n.label) for n in terminals(rebuilt)]==[(n.index,n.word,n.label) for n in terminals(gold)]
    counts=Counter(a.kind for a in actions);n=len(words)
    assert counts['SHIFT']==n and counts['LEFT']+counts['RIGHT']==n-1
    return rebuilt,actions,trace

