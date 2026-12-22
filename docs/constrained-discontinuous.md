# Constrained discontinuous dependency parsing

SWAP (single and compound), SR-GAP, ML-GAP and set-based parsing predict the same
indexed dependency projections. Every lexical projection has one direct POS/word anchor and completed
dependent projections as its other children. A single artificial ROOT wraps the
full-sentence lexical root projection. Token indices preserve gapped yields.

## SWAP and compound-SWAP

Use method `swap` for single-SWAP and `compound-swap` for compound-SWAP.
Both use the pinned backend's strict-eager static oracle and head-outward binary
conversion with each dependency projection's own lexical anchor. Single-SWAP
returns the next-to-top raw terminal to the buffer. Compound-SWAP returns a
contiguous eligible block below the top item in one action; it has the same
effect as that many single swaps. Native original-index guards are retained.

Both variants use Stanza's bidirectional subtree composition, recurrent
constituent-stack representations and action history, as in SR-GAP. Their scorer
reads the next buffered token, the top and lower stack representations, the two
top lexical heads and transition history. A unary closure updates both the
composed projection and history; the scorer can distinguish it from its raw
lexical anchor. A return removes raw lexical entries below the stack top, and
re-shifting them retrieves their original indexed contextual word vectors.

The variants share the encoder, scorer dimensions, optimization, supplied POS
and model-selection protocol. Compound counts have distinct classifier and
history-embedding IDs. Their training-derived range includes one, so larger
returns can also be expressed as successive smaller returns. Checkpoints record
scorer version `stanza-composition-history-v2`. Source and architecture must match
when resuming or decoding; earlier boundary-feature checkpoints use their own
frozen runtime.

Each binary reduction combines exactly one available anchor with a completed
dependent, and the head direction selects that anchor. Temporary groups retain
their parent relation and a future dependent. Unread non-root anchors can supply
that dependent after the sentence root has been committed; they do not have to
remain root candidates. A temporary root cannot be constructed above a pending
non-root temporary projection, because neither item can then close or be returned
by SWAP. A non-root closure preserves a
usable root candidate under the learned finishing directions. Ordinary unary
actions close raw terminals. Only full-sentence D_root may receive the separate
ROOT wrapper, followed by FINISH.

Version `dependency-anchors-swap-v3` admits a candidate only when its successor
has a complete structural derivation using the fixed learned inventory. This
check applies at every buffer length. The earlier v2 policy checked only the
final one-word suffix, stopped after 64 uncached states, and allowed an
inconclusive result. It could therefore admit a damaging action before the
suffix check became active, or before the available search budget established
that the successor was dead.

The v3 search runs to a completion witness or exhaustion, using an explicit DFS
stack and memoized structural states. The decoder tests candidates in stable
neural-score order and stops after the top one for greedy search. Beam search
merges the candidates from all parents before certification and stops after the
top four viable successors across the whole beam. Unused lower-ranked actions do not require a completion search;
native probability normalization is unchanged. An early necessary-condition test
rejects a temporary group whose learned closing partner is inaccessible. A group
without left-headed closure must already have a completed partner below it,
separated only by raw items that can be returned with the learned return counts.
A temporary group cannot itself be returned, and its minimum index cannot
increase, so this pruning preserves supported completions. A pending temporary
root also cannot bury a raw anchor whose index guard already forbids returning
it: that anchor cannot be consumed before root closure, and the completed root
cannot become its dependent. Raw lexical items retain their original
indices. Completed non-root dependents retain the leftmost index needed by the
SWAP guard. Temporary groups retain their root status, exposed head, leftmost
index, and four inventory bits: left/right closing and left/right continuing
actions. Relation names with identical bits have the same continuation behavior:
a reduction cannot combine two exposed temporary groups, and a temporary group
can only continue or close with its own relation. Words, POS values, gold arcs
and neural scores do not participate. Native index ordering and anchor-consuming
reductions make this a finite search. Its worst-case search cost can still be
exponential; no fixed search budget is used during decoding.

If the initial state has a supported completion, the first action of a completion
witness is admissible. Every selected successor again has such a witness.
Consequently a native-legal greedy or beam derivation cannot exhaust its action
set before finishing, provided the native derivation bound is respected.
No supported successful derivation is removed: its remaining suffix witnesses
completion after every step. This conditional completion guarantee is separate
from inverse-domain validity and from preservation of a particular gold analysis. The check adds no action
classes, invents no arcs, and performs no structural fixing. All selected model
weights and neural scores remain unchanged. Every completed output is strictly
inverted.

For example, prepare using `--methods swap compound-swap`, then run the ordinary
training command with either method. Use the same selected model with
`--beam-size 4` for the final search comparison. Data and scheduling records
remain outside the repository.

## Common invariant

An available anchor is a shifted lexical item not yet assigned to a completed
projection. A completed dependent contributes zero available anchors to its
parent. Frontier yields are disjoint. Structural combination permits at most one
available anchor; projection closure requires exactly one. Ordinary unary chains
over completed projections are prohibited. Only the final root construction introduces the
ROOT/root chain, and only that lexical projection has the root relation. The GAP
and set-based parsers collapse that chain into one action; SWAP uses separate
D_root and ROOT closures.

The implementation filters native-legal actions using the current state and
learned inventory. It reads no gold dependencies during decoding. SHIFT preserves
supplied indexed word/POS pairs, and teacher forcing keeps native action
cross-entropy. Dependency recovery validates every completed prediction.

## SR-GAP

SR-GAP builds headed binary trees using S and D, LEFT/RIGHT reductions and GAP.
Gold projections are binarized head-outward around their own direct lexical
terminal. Each temporary binary node is labeled `D_relation:` and keeps its
anchor exposed. A completed relation projection consumes that anchor.

A binary reduction must contain exactly one exposed anchor, and its direction
must select that anchor. A temporary child's relation must match the enclosing
projection. UNARY closes a raw terminal and cannot wrap a completed projection.
The final wrapper/root label is the collapsed `ROOT@D_root`. Debinarization
flattens temporary children and expands this root chain before recovery.

A non-root temporary group has committed its anchor to that relation. Root
reservation therefore counts unread terminals, raw frontier terminals and a
pending `D_root:` group; at least one root-eligible anchor must survive a non-root
closure or commitment. At most one temporary root group may be pending.
Root eligibility also respects the learned finishing actions. In a multiword
input, the final token cannot be reserved as root when the inventory lacks
`RIGHT(ROOT@D_root)`. With that action absent, an exhausted-input temporary root
is also blocked, and a dependent anchor remains available until separate
headless groups have been combined for the final LEFT root reduction.

A temporary group must retain another completed dependent, or an unread token
that can become one while preserving root eligibility. Pending non-root temporary
groups close before the last unread token is shifted if that token is the only
remaining root candidate. Once input is exhausted, creating a temporary root
group requires every other frontier anchor to be consumed. GAP lookahead retains
an accessible learned reduction with a compatible label, direction and anchor.
The same directional check applies to ordinary temporary groups: a group cannot
be shifted onto S without a learned LEFT continuation, or introduced after input
exhaustion without a learned RIGHT closing action. When a candidate leaves at
most one unread token, a memoized structural completion search additionally
checks the learned inventory, expanding at most 256 uncached structural states
per candidate. Proven dead ends are filtered; an inconclusive search retains
the locally permitted action. This search
uses no gold arcs, words, POS labels or model scores and introduces no new action
classes. Its temporary groups retain their relation commitments; completed
dependent groups can share a structural summary.

## ML-GAP

S and D store indexed groups. MERGE combines their tops; GAP moves an intervening
item from S to the front of D to expose an older partner. LABEL or NO_LABEL follows
each SHIFT or MERGE. Intermediate groups remain unlabeled.

Combining zero available anchors is allowed: it assembles completed dependents
before the parent anchor becomes accessible. LABEL requires exactly one available
anchor. A non-root label leaves another available or unread anchor, and the final
label emits the ROOT/root chain. NO_LABEL requires an inventory-supported future
SHIFT or compatible MERGE, possibly after GAP. A GAP may not skip the last
compatible partner for the required merge.

## Set-based parsing

An unordered memory and a focus replace sequential stack access. COMBINE selects
a memory item and unions it with the focus. SHIFT and COMBINE receive the same
LABEL/NO_LABEL decision as ML-GAP, under the same anchor and root conditions.
NO_LABEL requires unread input or a compatible memory item with an available
COMBINE action. Memory order is irrelevant to the structural representation.

## Soundness and gold coverage

Native actions preserve disjoint indexed input coverage. Each real projection
closes around one direct anchor and completed dependents. The headed temporary
groups in SWAP and SR-GAP preserve this condition when flattened. Final root closure
creates one lexical root projection under one artificial wrapper. Inverting the
restored hierarchy consequently yields a connected, acyclic, single-root
dependency tree with unchanged words and POS.

With the full required action vocabulary, every valid projection retains a gold
oracle derivation. Gold combinations join sibling groups containing at most one
parent anchor; the headed parsers' head-outward groups contain exactly one. The gold root
anchor stays eligible until final closure. Gold temporary groups retain another
child, and oracle GAP/NO_LABEL decisions retain their next required combination
or shift. Restricted training inventories can still lack a needed test action;
those cases produce explicit failures rather than invented actions or repairs.

SR-GAP uses `2n + u - 1 + g` decisions, ML-GAP uses `4n - 2 + g`, and set-based
parsing uses `4n - 2`, where u counts dependency leaves and g counts GAP actions
in the relevant derivation. For the common eight-token example the totals are
20, 31 and 30. The root chain counts once even though it expands into two nodes.

## Verification and reproduction

The [SWAP](../notebooks/constrained_swap.ipynb),
[SR-GAP](../notebooks/constrained_sr_gap.ipynb),
[ML-GAP](../notebooks/constrained_ml_gap.ipynb) and
[set-based](../notebooks/constrained_set_based.ipynb) notebooks use the same
illustration. The SWAP notebook replays single and compound variants.
[The appendix example](derivations.tex) includes the dependency graph and the
SR-GAP, ML-GAP and set-based traces. Every displayed action is checked by the
production policy, and recovery agrees exactly across systems.

The tests replay all 76 single-root dependency trees through four tokens, explore
every admitted short prefix under a complete synthetic inventory, and check
longer random gold trees and action paths. They test temporary categories, head
direction, root reservation, missing actions and adverse scores in the production
neural decoder. The completion-state abstraction is also checked against exhaustive concrete-state
reachability with full and sparse inventories. Long random action paths test
continuation with sparse root-closing directions. An arbitrary restricted
inventory need not support an initial completion; v3 preserves completion once
such a witness exists.

The masks use identifiers `dependency-anchors-swap-v3` for SWAP variants,
`dependency-anchors-sr-gap-v2` for SR-GAP, and `dependency-anchors-v1` for
ML-GAP/set-based. Re-decoding a saved model records
its original selection protocol, including the constraint version used for
checkpoint selection, and fingerprints the corrected decoder source. Re-decoding
a v1-selected checkpoint with corrected v2/v3 constraints does not retrospectively reselect it.
Training uses fresh source fingerprints and
constrained development LAS; resume only with matching recorded source/settings.
