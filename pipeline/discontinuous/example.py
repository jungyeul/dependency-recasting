"""One worked illustration, shared by the notebooks and appendix tables."""
from urllib.parse import unquote

from pipeline.dependency import Sentence, Token
from .data import project, recover, DirectHeadRules
from .constraints import AnchorPolicy, SR_ROOT

SENTENCE_ID = 'email-enronsent23_04-0014'
SOURCE = 'https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.14/en_ewt-ud-test.conllu'
# This eight-token illustration is not a training/evaluation dataset.
WORDS = ('i', 'have', 'stronger', 'will', 'than', 'you', 'think', '.')
TAGS = ('PRP', 'VBP', 'JJR', 'NN', 'IN', 'PRP', 'VBP', '.')
HEADS = (2, 0, 4, 2, 7, 7, 3, 2)
RELATIONS = ('nsubj', 'root', 'amod', 'obj', 'mark', 'nsubj', 'advcl', 'punct')


def sentence():
    return Sentence(tuple(Token(i, word, head, relation)
                          for i, (word, head, relation) in enumerate(zip(WORDS, HEADS, RELATIONS), 1)),
                    {'sent_id': SENTENCE_ID, 'text': 'i have stronger will than you think.'})


def label_text(labels):
    return '/'.join(unquote(s[2:]) if s.startswith('D_') else s for s in labels)


def span_text(span):
    return '{' + ','.join(str(i + 1) for i in sorted(span)) + '}'


def frontier_text(state, spans):
    labels = {frozenset(indices): label_text(chain) for chain, indices in state.constituents}
    return '[' + ' | '.join((labels.get(span, '') + ':' if span in labels else '') +
                            span_text(span) for span in spans) + ']'


def derivation(method, parser_backend):
    """Return verified one-based trace rows and the exact reconstructed tree."""
    core = parser_backend.core_for(method)
    reference = sentence()
    gold = project(reference, TAGS, core.Node)
    if method in ('swap', 'compound-swap'):
        return swap_derivation(method, core, reference, gold)
    if method == 'sr-gap':
        return sr_gap_derivation(core, reference, gold)
    actions = core.oracle(gold)
    words = tuple(core.Node(tag, index=i, word=word) for i, (word, tag) in enumerate(zip(WORDS, TAGS)))
    state = core.State(words, frozenset((('ROOT', 'D_root'),)))
    transitions = tuple(dict.fromkeys(actions))
    records = []

    def record(step, action):
        policy = AnchorPolicy(method, state, transitions)
        if method == 'ml-gap':
            left, focus = frontier_text(state, state.s), frontier_text(state, state.d)
        else:
            left = frontier_text(state, sorted(state.memory, key=lambda s: (max(s), tuple(sorted(s)))))
            focus = frontier_text(state, [state.focus] if state.focus else [])
        records.append(dict(step=step, action=action, memory=left, focus=focus,
                            unread=' '.join(str(i + 1) for i in range(state.position, len(words))) or '-',
                            available_anchors=tuple(i + 1 for i in sorted(policy.available))))

    record(0, 'Initial')
    for step, action in enumerate(actions, 1):
        reason = AnchorPolicy(method, state, transitions).reason(action)
        if reason is not None:
            raise ValueError(f'Gold example action {step} was masked: {reason}')
        text = action.kind
        if action.label:
            text += '(' + label_text(action.label) + ')'
        if action.kind == 'COMBINE':
            text += '(' + span_text(action.item) + ')'
        state = state.apply(action)
        record(step, text)
    rebuilt = state.get_tree()
    actual = recover(rebuilt, reference, TAGS)
    assert tuple(t.head for t in actual.tokens) == HEADS
    assert tuple(t.deprel for t in actual.tokens) == RELATIONS
    assert rebuilt.bracket() == gold.bracket()
    return records, rebuilt


def sr_gap_derivation(core, reference, gold):
    """Replay headed binary actions, then remove temporary nodes and ROOT chains."""
    transformed = core.transform(gold, DirectHeadRules())
    actions = core.oracle(transformed)
    words = tuple(core.Node(tag, index=i, word=word, head=i)
                  for i, (word, tag) in enumerate(zip(WORDS, TAGS)))
    state = core.State(words, frozenset((SR_ROOT,)))
    transitions = tuple(dict.fromkeys(actions))
    records = []

    def items(nodes):
        return '[' + ' | '.join(
            label_text(n.label.split('@')) + span_text(n.leaves) +
            '^' + str(n.head + 1) for n in nodes) + ']'

    def record(step, action):
        policy = AnchorPolicy('sr-gap', state, transitions)
        records.append(dict(step=step, action=action, memory=items(state.s), focus=items(state.d),
                            unread=' '.join(str(i + 1) for i in range(state.position, len(words))) or '-',
                            available_anchors=tuple(i + 1 for i in sorted(policy.available))))

    record(0, 'Initial')
    for step, action in enumerate(actions, 1):
        reason = AnchorPolicy('sr-gap', state, transitions).reason(action)
        if reason is not None:
            raise ValueError(f'Gold SR-GAP example action {step} was masked: {reason}')
        text = action.kind + ('(' + label_text(action.label.split('@')) + ')' if action.label else '')
        state = state.apply(action)
        record(step, text)
    assert state.finished()
    rebuilt = core.restore(state.d[0])
    actual = recover(rebuilt, reference, TAGS)
    assert tuple(t.head for t in actual.tokens) == HEADS
    assert tuple(t.deprel for t in actual.tokens) == RELATIONS
    assert rebuilt.bracket() == gold.bracket()
    return records, rebuilt


def swap_derivation(method, core, reference, gold):
    """Replay single/block returns on fresh lexical items, then restore projections."""
    actions = core.oracle(core.prepare(gold, DirectHeadRules()), compound=method == 'compound-swap')
    words = tuple(core.Node(tag, index=i, word=word, head=i)
                  for i, (word, tag) in enumerate(zip(WORDS, TAGS)))
    state = core.State(words, frozenset((gold.label,)))
    transitions = tuple(dict.fromkeys(actions))
    records = []

    def items(nodes):
        return '[' + ' | '.join(label_text(n.label.split('@')) + span_text(n.leaves)
                               + '^' + str(n.head + 1) for n in nodes) + ']'

    def record(step, action):
        policy = AnchorPolicy(method, state, transitions)
        records.append(dict(step=step, action=action, memory=items(state.stack),
                            focus=items(state.buffer),
                            unread=' '.join(str(i + 1) for n in state.buffer for i in n.leaves) or '-',
                            available_anchors=tuple(i + 1 for i in sorted(policy.available))))

    record(0, 'Initial')
    for step, action in enumerate(actions, 1):
        reason = AnchorPolicy(method, state, transitions).reason(action)
        if reason is not None:
            raise ValueError(f'Gold {method} example action {step} was masked: {reason}')
        text = action.kind
        if action.label:
            text += '(' + label_text(action.label.split('@')) + ')'
        if action.kind == 'COMPOUNDSWAP':
            text += '(' + str(action.count) + ')'
        state = state.apply(action)
        record(step, text)
    assert state.finished()
    rebuilt = core.restore(state.result)
    actual = recover(rebuilt, reference, TAGS)
    assert tuple(t.head for t in actual.tokens) == HEADS
    assert tuple(t.deprel for t in actual.tokens) == RELATIONS
    assert rebuilt.bracket() == gold.bracket()
    return records, rebuilt
