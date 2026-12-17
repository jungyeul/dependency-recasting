# Discontinuous dependency trees

## Projection and inverse

For each dependency token, create a projection labeled by its incoming relation.
Its children are its own POS/word terminal and the projections of its immediate
dependents. A single artificial ROOT wraps the root token's projection. Each
terminal retains its original index, and children are serialized by minimum
index. A projection's yield can contain gaps, preserving non-projective arcs.

The inverse identifies each projection's unique direct lexical terminal as its
anchor. A child projection's anchor attaches to its parent projection's anchor,
using the child's relation label. The ROOT child's anchor attaches to zero.
This recovers every original HEAD and DEPREL. A valid predicted projection must
cover all input terminals exactly once and have one direct anchor per lexical
projection and one full-sentence root. The inverse validates these conditions.

A two-word format illustration is:

```text
(ROOT (D_root (D_nsubj (NNS 0=Birds)) (VBP 1=fly)))
```

The indexed leaves are zero based internally. Recovery yields `2 -> 1 (nsubj)`
and `0 -> 2 (root)` in one-based CoNLL-U. Relation labels are reversibly escaped;
POS occupies a distinct namespace. The notebooks show the common eight-token
English example with crossing arcs and a gapped projection.

## Constrained parsing applications

| Parser | State and combination | Projection construction |
| --- | --- | --- |
| SWAP (single/compound) | Stack and buffer; headed reductions; return one lexical item or a block | Head-outward binary groups, with the original indexed projection restored before recovery |
| SR-GAP | Stack S and deque D; headed LEFT/RIGHT reductions; GAP exposes an older partner | Head-outward binary groups with temporary labels; restore the non-binary tree before recovery |
| ML-GAP | Stack S and deque D; MERGE and GAP | Separate LABEL/NO_LABEL decisions over non-binary groups |
| Set-based | Unordered memory and focus; COMBINE selects a partner | Separate LABEL/NO_LABEL decisions over non-binary groups |

A completed dependent has already consumed its own lexical anchor. An available
anchor is a shifted token not yet assigned to a completed projection. SR-GAP
requires exactly one such anchor in a binary reduction and chooses its head
accordingly. The SWAP variants impose the same headed-reduction condition.
ML-GAP and set-based parsing permit at most one; combining zero-anchor
groups assembles dependents before the parent anchor becomes accessible.

Projection closure requires exactly one available anchor. Root reservation,
continuation checks and the final ROOT/root-chain condition preserve dependency
well-formedness. The headed parsers additionally constrain temporary labels,
head direction and future closure. [The constraint specification](constrained-discontinuous.md)
gives the invariant, gold-oracle coverage conditions and implementation details.

For n input tokens, SR-GAP uses `2n + u - 1 + g` decisions, where u counts words
without dependents and g counts GAP actions. ML-GAP uses `4n - 2 + g`; set-based
parsing uses `4n - 2`. These counts describe derivations rather than runtime.
SWAP returns lexical items to the buffer, where they must be shifted again.
A compound return changes the return-decision count while preserving those
subsequent shifts. Its state effect equals repeated single swaps. Both variants
use the same Stanza composition, recurrent stack and transition history; their
return actions and oracle sequences differ. Labels and executed actions update
the scored state even when token boundaries and lexical heads are unchanged.

## Shared neural protocol

A separate Stanza POS tagger is trained once per dataset and frozen. Its word-only
predictions retag train, dev and test; training retagging is in-sample. All parsing methods
receive identical indexed `(word, predicted POS)` inputs and independently
train their syntax components. Their static gold action sequences supervise the
native action cross-entropy. At inference, initialization receives only the input
lexical items, and additional dependency constraints mask native-legal actions.

The common encoder is Stanza's two-layer word LSTM with width 512 and learned
20-dimensional POS embeddings. Parser transformers are fully fine-tuned: XLM-R
base for the nine UDs and BERT large cased for PTB. Each run uses seed 1111 and ten
full passes. Dependency LAS on development selects the model; test is evaluated
once after selection. Parser-specific state features and action scorers remain
those of the pinned backend, with a state-aware SWAP scorer using the same
Stanza composition and history components as SR-GAP.

## Sources

SWAP uses the strict-eager oracle and indexed return operations of the pinned
backend, with separate single and compound return actions. The other transition
systems follow [SR-GAP](https://aclanthology.org/E17-1118/),
[ML-GAP](https://aclanthology.org/Q19-1005/) and
[set-based parsing](https://aclanthology.org/N19-1018/). The repository applies
dependency-anchor constraints and direct dependency projection to these systems.
The exact Stanza and backend revisions are pinned in the [README](../README.md).
