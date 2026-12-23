"""Stable parser inventory and cache record helpers."""
from typing import NamedTuple

class Row(NamedTuple):
    gold: object
    actions: tuple
    sid: str

def action_key(action):
    label = action.label if isinstance(action.label, tuple) else (action.label,)
    return action.kind, label, getattr(action, 'count', 1)

def terminal_records(tree):
    return sorted((node.index, node.word, node.label) for node in tree.nodes() if node.preterminal)
