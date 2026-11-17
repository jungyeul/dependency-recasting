"""CoNLL-U basic trees and PATH pseudo-projectivization."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class Token:
    idx: int
    form: str
    head: int
    deprel: str
    fields: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Sentence:
    tokens: Tuple[Token, ...]
    metadata: Dict[str, str] = field(default_factory=dict, compare=False)

    @property
    def n(self) -> int:
        return len(self.tokens)

    @property
    def heads(self) -> Dict[int, int]:
        return {token.idx: token.head for token in self.tokens}

    @property
    def deprels(self) -> Dict[int, str]:
        return {token.idx: token.deprel for token in self.tokens}

    @property
    def forms(self) -> Dict[int, str]:
        return {token.idx: token.form for token in self.tokens}


class TreeValidationError(ValueError):
    pass


def parse_conllu(text: str) -> List[Sentence]:
    """Read ten-column CoNLL-U, ignoring multiword-token and empty-node rows."""
    sentences: List[Sentence] = []
    tokens: List[Token] = []
    metadata: Dict[str, str] = {}

    def finish_sentence() -> None:
        nonlocal tokens, metadata
        if tokens:
            sentence = Sentence(tuple(tokens), dict(metadata))
            validate_dependency_tree(sentence)
            sentences.append(sentence)
        tokens = []
        metadata = {}

    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.rstrip("\n")
        if not line.strip():
            finish_sentence()
            continue
        if line.startswith("#"):
            if "=" in line:
                key, value = line[1:].split("=", 1)
                metadata[key.strip()] = value.strip()
            continue
        columns = line.split("\t")
        if len(columns) != 10:
            raise ValueError(
                f"Line {line_number}: expected 10 tab-separated columns, found {len(columns)}"
            )
        if "-" in columns[0] or "." in columns[0]:
            continue
        if columns[6] == "_":
            raise ValueError(f"Line {line_number}: missing basic HEAD")
        tokens.append(
            Token(
                idx=int(columns[0]),
                form=columns[1],
                head=int(columns[6]),
                deprel=columns[7],
                fields=tuple(columns),
            )
        )
    finish_sentence()
    return sentences


def validate_dependency_tree(
    sentence: Sentence, require_single_root: bool = False
) -> None:
    ids = [token.idx for token in sentence.tokens]
    expected = list(range(1, sentence.n + 1))
    if ids != expected:
        raise TreeValidationError(f"Word IDs must be contiguous: expected {expected}, found {ids}")

    heads = sentence.heads
    roots = [dependent for dependent, head in heads.items() if head == 0]
    if not roots:
        raise TreeValidationError("A dependency tree must be reachable from node 0")
    if require_single_root and len(roots) != 1:
        raise TreeValidationError(
            "The Stanza Finalize transition requires exactly one root dependent; "
            f"found {len(roots)}"
        )

    for dependent, head in heads.items():
        if head < 0 or head > sentence.n:
            raise TreeValidationError(f"Invalid head {head} for token {dependent}")
        if dependent == head:
            raise TreeValidationError(f"Self-loop at token {dependent}")

        seen = set()
        node = dependent
        while node != 0:
            if node in seen:
                raise TreeValidationError(f"Directed cycle containing token {node}")
            seen.add(node)
            node = heads[node]


def is_descendant(node: int, ancestor: int, heads: Dict[int, int]) -> bool:
    while node != ancestor and node != 0:
        node = heads[node]
    return node == ancestor


def is_projective(sentence: Sentence) -> bool:
    """Test the interval/dominance definition of projectivity."""
    heads = sentence.heads
    for dependent, head in heads.items():
        left, right = sorted((dependent, head))
        for middle in range(left + 1, right):
            if not is_descendant(middle, head, heads):
                return False
    return True


UP_ARROW = "↑"
DOWN_ARROW = "↓"


def _replace_basic_annotation(token: Token, head: int, deprel: str) -> Token:
    """Copy a token while keeping its stored CoNLL-U fields synchronized."""
    fields = list(token.fields)
    if len(fields) == 10:
        fields[6] = str(head)
        fields[7] = deprel
    return Token(token.idx, token.form, head, deprel, tuple(fields))


def sentence_with_annotations(
    template: Sentence,
    heads: Mapping[int, int],
    deprels: Mapping[int, str],
) -> Sentence:
    return Sentence(
        tuple(
            _replace_basic_annotation(token, heads[token.idx], deprels[token.idx])
            for token in template.tokens
        ),
        dict(template.metadata),
    )


def strip_path_markers(label: str) -> str:
    return label.replace(UP_ARROW, "").replace(DOWN_ARROW, "")


@dataclass(frozen=True)
class LiftStep:
    dependent: int
    old_head: int
    new_head: int


@dataclass(frozen=True)
class PathProjectivization:
    encoded: Sentence
    lifts: Tuple[LiftStep, ...]
    lifted_tokens: Tuple[int, ...]
    path_tokens: Tuple[int, ...]


def _is_descendant_in_heads(
    node: int, ancestor: int, heads: Mapping[int, int]
) -> bool:
    seen = set()
    while node not in (0, ancestor):
        if node in seen:
            raise ValueError(f"cycle encountered at token {node}")
        seen.add(node)
        node = heads[node]
    return node == ancestor


def nonprojective_dependents(heads: Mapping[int, int]) -> List[int]:
    """Return dependents whose current incoming arcs are non-projective."""
    output: List[int] = []
    for dependent, head in heads.items():
        if head == 0:
            continue
        left, right = sorted((dependent, head))
        if any(
            not _is_descendant_in_heads(middle, head, heads)
            for middle in range(left + 1, right)
        ):
            output.append(dependent)
    return output


def projectivize_path(sentence: Sentence) -> PathProjectivization:
    """Construct a shortest-first PATH-encoded projective copy of a UD tree."""
    validate_dependency_tree(sentence)
    marked = [
        token.idx
        for token in sentence.tokens
        if UP_ARROW in token.deprel or DOWN_ARROW in token.deprel
    ]
    if marked:
        raise ValueError(
            "Input already contains reserved PATH markers at tokens " + str(marked)
        )

    heads = dict(sentence.heads)
    lifted_tokens = set()
    path_tokens = set()
    lifts: List[LiftStep] = []

    while True:
        candidates = nonprojective_dependents(heads)
        if not candidates:
            break
        dependent = min(
            candidates,
            key=lambda item: (
                abs(item - heads[item]),
                min(item, heads[item]),
                max(item, heads[item]),
                item,
            ),
        )
        old_head = heads[dependent]
        if old_head == 0:
            raise AssertionError("An artificial-root arc cannot be non-projective")
        new_head = heads[old_head]
        if new_head == old_head:
            raise AssertionError("Lifting did not move the dependent toward the root")

        lifted_tokens.add(dependent)
        path_tokens.add(old_head)
        lifts.append(LiftStep(dependent, old_head, new_head))
        heads[dependent] = new_head

        # Every lift strictly decreases the dependent's depth.  This guard turns
        # malformed inputs into an error instead of an unbounded loop.
        if len(lifts) > sentence.n * sentence.n:
            raise AssertionError("Projectivization exceeded the finite lift bound")

    deprels = {}
    for token in sentence.tokens:
        label = token.deprel
        if token.idx in lifted_tokens:
            label += UP_ARROW
        if token.idx in path_tokens:
            label += DOWN_ARROW
        deprels[token.idx] = label

    encoded = sentence_with_annotations(sentence, heads, deprels)
    validate_dependency_tree(encoded)
    if not is_projective(encoded):
        raise AssertionError("PATH lifting did not produce a projective tree")
    return PathProjectivization(
        encoded=encoded,
        lifts=tuple(lifts),
        lifted_tokens=tuple(sorted(lifted_tokens)),
        path_tokens=tuple(sorted(path_tokens)),
    )


@dataclass(frozen=True)
class RecoveryDecision:
    dependent: int
    linear_head: int
    recovered_head: Optional[int]


@dataclass(frozen=True)
class PathRecovery:
    recovered: Sentence
    decisions: Tuple[RecoveryDecision, ...]
    unresolved: Tuple[int, ...]


def _children_from_heads(heads: Mapping[int, int]) -> Dict[int, List[int]]:
    children: Dict[int, List[int]] = defaultdict(list)
    for dependent, head in heads.items():
        children[head].append(dependent)
    for values in children.values():
        values.sort()
    return children


def _path_recovery_candidate(
    dependent: int,
    heads: Mapping[int, int],
    path_tokens: set[int],
) -> Optional[int]:
    children = _children_from_heads(heads)

    def marked_children(head: int) -> List[int]:
        return [
            child
            for child in children.get(head, [])
            if child in path_tokens and child != dependent
        ]

    queue = deque(marked_children(heads[dependent]))
    visited = set()
    while queue:
        candidate = queue.popleft()
        if candidate in visited:
            continue
        visited.add(candidate)
        descendants = marked_children(candidate)
        if not descendants:
            return candidate
        queue.extend(descendants)
    return None


def recover_path(sentence: Sentence) -> PathRecovery:
    """Apply deterministic PATH recovery to a parsed encoded tree."""
    validate_dependency_tree(sentence)
    heads = dict(sentence.heads)
    deprels = dict(sentence.deprels)
    lifted = {
        dependent for dependent, label in deprels.items() if UP_ARROW in label
    }
    path_tokens = {
        dependent for dependent, label in deprels.items() if DOWN_ARROW in label
    }
    decisions: List[RecoveryDecision] = []

    # A top-down, left-to-right breadth-first traversal is repeated because
    # moving one dependent may expose a marked route needed by another.  The
    # finite pass bound is conservative.
    for _ in range(len(heads) + 1):
        moved = False
        children = _children_from_heads(heads)
        order: List[int] = []
        agenda = deque(children.get(0, []))
        while agenda:
            node = agenda.popleft()
            order.append(node)
            agenda.extend(children.get(node, []))

        for dependent in order:
            if dependent not in lifted:
                continue
            linear_head = heads[dependent]
            candidate = _path_recovery_candidate(
                dependent, heads, path_tokens
            )
            decisions.append(
                RecoveryDecision(dependent, linear_head, candidate)
            )
            if candidate is not None:
                heads[dependent] = candidate
                lifted.remove(dependent)
                moved = True
        if not moved:
            break

    cleaned = {
        dependent: strip_path_markers(label)
        for dependent, label in deprels.items()
    }
    recovered = sentence_with_annotations(sentence, heads, cleaned)
    validate_dependency_tree(recovered)
    return PathRecovery(
        recovered=recovered,
        decisions=tuple(decisions),
        unresolved=tuple(sorted(lifted)),
    )


def conllu_blocks(path: Path) -> Iterator[list[str]]:
    block: list[str] = []
    with path.open("r", encoding="utf-8") as source:
        for raw in source:
            line = raw.rstrip("\r\n")
            if line:
                block.append(line)
            elif block:
                yield block
                block = []
    if block:
        yield block


def rewrite_block(
    lines: list[str], heads: dict[int, int], deprels: dict[int, str]
) -> list[str]:
    output = []
    seen: set[int] = set()
    for line in lines:
        if line.startswith("#"):
            output.append(line)
            continue
        fields = line.split("\t")
        if len(fields) != 10:
            raise ValueError("Expected ten CoNLL-U columns: " + line)
        if fields[0].isdigit():
            index = int(fields[0])
            if index not in heads or index not in deprels:
                raise ValueError(f"Missing transformed annotation for token {index}")
            fields[6] = str(heads[index])
            fields[7] = deprels[index]
            seen.add(index)
        output.append("\t".join(fields))
    if seen != set(heads):
        raise ValueError("The transformed tree does not match the integer-ID rows")
    return output
