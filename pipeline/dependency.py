"""Basic indexed CoNLL-U dependency trees, validation and serialization."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Tuple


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
            "Expected exactly one root dependent; "
            f"found {len(roots)}"
        )

    for dependent, head in heads.items():
        if head < 0 or head > sentence.n:
            raise TreeValidationError(f"Invalid head {head} for token {dependent}")
        if dependent == head:
            raise TreeValidationError(f"Self-loop at token {dependent}")

    for dependent, head in heads.items():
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
