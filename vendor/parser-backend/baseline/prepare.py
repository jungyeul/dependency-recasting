"""Parser API used by the dependency-projection pipeline."""
from collections import Counter
import importlib
from protocol import action_key, terminal_records

MODULES = {'sr-gap': 'gap.core', 'ml-gap': 'mlgap.core',
           'swap': 'parsers.swap', 'set-based': 'parsers.set_based'}

def core_for(method):
    return importlib.import_module(MODULES[method])

def root_for(method, core, gold, actions):
    if method == 'sr-gap':
        return actions[-1].label
    if method == 'swap':
        return gold.label
    return core.root_label(gold)

def initial_core(method, core, words, roots):
    if method == 'attardi':
        return core.State.initial(words, roots)
    return core.State(words, frozenset(roots))

def training_inventory(method, core, rows, diagnostic=False):
    actions, labels, tags, roots = set(), set(), set(), set()
    words = Counter()
    max_unaries = 0
    for gold, sequence, _ in rows:
        roots.add(root_for(method, core, gold, sequence))
        unary_count = 0
        for action in sequence:
            if action.kind == 'COMBINE':
                # COMBINE's partner is selected from the current memory.
                actions.add(core.Action('COMBINE'))
            else:
                actions.add(action)
            if action.label:
                labels.add(action.label if isinstance(action.label, str) else '@'.join(action.label))
            unary_count = unary_count + 1 if action.kind == 'UNARY' else 0
            max_unaries = max(max_unaries, unary_count)
        for _, word, tag in terminal_records(gold):
            words[word] += 1
            tags.add(tag)
    if method == 'sr-gap':
        actions.update((core.SHIFT, core.GAP, core.IDLE))
    if method == 'ml-gap':
        actions.update((core.SHIFT, core.MERGE, core.GAP, core.NO_LABEL))
    if method == 'swap':
        actions.add(core.SWAP)
    if method == 'attardi':
        actions.update(core.Action(kind) for kind in
                       (*core.REDUCTIONS, 'SHIFT', 'EXTRACT', 'INSERT', 'NO_LABEL', 'FINISH'))
    if method == 'set-based':
        actions.update((core.SHIFT, core.NO_LABEL, core.Action('COMBINE')))
    if method in ('sr-gap', 'swap') and not diagnostic:
        if method == 'sr-gap' and not any(a.kind in ('LEFT', 'RIGHT') and a.label in roots for a in actions):
            raise ValueError(f'{method} has no final binary action')
        if not any(a.kind == 'UNARY' and a.label in roots for a in actions):
            raise ValueError(f'{method} has no root unary for singleton input')
    return {
        'actions': sorted(actions, key=action_key), 'labels': sorted(labels),
        'tags': sorted(tags), 'roots': sorted(roots), 'words': sorted(words),
        'rare_words': sorted(word for word, count in words.items() if count == 1),
        'max_unaries': max_unaries,
    }
