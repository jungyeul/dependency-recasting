# Constrained discontinuous dependency parsing

The available systems are SR-GAP, ML-GAP and set-based constituency parsing. All predict
the same indexed, non-binary dependency projections. Each projection has exactly
one direct POS/word preterminal; its other children are completed dependent
projections. Its relation label names the incoming dependency arc. The artificial
`ROOT` wraps exactly one lexical `root` projection covering the whole input.
Original token indices permit gapped yields and crossing dependencies.

The implementation is in `pipeline/discontinuous/constraints.py`. It filters the
existing native-legal decoding actions. Teacher forcing retains native action
cross-entropy, the learned action classes remain training-derived, and no
completed tree is repaired. SHIFT copies a frozen `(word, predicted POS)` input.

## Available anchors in ML-GAP and set-based parsing

A shifted terminal is available until it is contained in a labeled projection.
An unlabeled frontier group represents a forest of completed projections and
available terminals. A completed dependent projection contributes zero available
anchors to its parent's group: its own terminal has already been assigned to it.
The policy obtains available indices from the executed constituent records and
the current input position, never from gold dependency arcs or gold parent links.

Every admitted frontier group has at most one available anchor. Combining two
groups is legal only when their total is at most one. This still allows combining
two groups containing only completed dependents before their parent anchor has
been read or exposed. Labeling a group requires exactly one available anchor.

## Action restrictions

| Action | Dependency restriction, in addition to native legality |
| --- | --- |
| SHIFT | Preserve the supplied word, POS and original index. |
| MERGE / COMBINE | The combined group has at most one available anchor. |
| Non-root LABEL | One relation label, exactly one available anchor, and at least one other anchor still available or unread. |
| Final LABEL | Exactly one available anchor and the full-sentence `ROOT/D_root` chain. |
| NO_LABEL | An inventory-supported structural continuation exists. |
| GAP | A compatible partner remains in the portion of S still accessible for merging. |

An ordinary LABEL cannot introduce a unary chain over completed projections.
That would create a projection without a direct terminal. The final collapsed
`ROOT/D_root` chain is allowed because ROOT is an artificial wrapper, not another
lexical projection. The `root` relation cannot label an embedded projection.

The last-anchor reservation generalizes the continuous bottom-up condition:
closing a non-root projection must leave at least one available or unread
terminal for a future projection. It is not sufficient on its own. After a
NO_LABEL, ML-GAP must be able to SHIFT, MERGE a compatible top item, or use an
available GAP action to expose a compatible older item. A GAP cannot skip the
last compatible partner. In set-based parsing, NO_LABEL must leave either an
unread token or a compatible memory item for COMBINE. These checks use the
learned inventory's structural action types.

## Structural guarantee

Initially, every shifted token enters as an available singleton. Native
transitions preserve a disjoint partition of shifted token indices. MERGE and
COMBINE preserve the at-most-one-anchor invariant. Each non-root LABEL consumes
the unique available terminal of its group and makes one correctly anchored
projection; previously completed projections remain its dependent children.
The final LABEL consumes the remaining sentence-root anchor and introduces the
single ROOT wrapper. Consequently, every completed constrained derivation has
one lexical projection per token and one direct anchor per projection.

Connecting each parent projection's anchor to each child projection's anchor
gives one head for every non-root token. The ROOT child's anchor has head zero.
These arcs inherit an acyclic, connected hierarchy from the projection tree;
token indices retain the original surface order. Recovery therefore produces
a unique single-root dependency tree, including non-projective trees. Strict
recovery independently checks labels, terminal coverage, words and supplied POS.

## Coverage and completion in ML-GAP and set-based parsing

For full action inventories, every valid dependency projection tree retains a
legal static-oracle derivation. An eager structural combination joins sibling
groups whose parent has only one direct anchor, so it never joins two available
anchors. Labeling occurs only after the target projection's children are ready.
The target root's anchor remains unread or available until the final label,
which establishes the reservation condition for every earlier projection.
Oracle GAP decisions retain the target merge partner below them, and a gold
NO_LABEL always has its following structural continuation. The constraints
therefore preserve the gold oracle, including gapped projections.

Completion is a separate claim from validity of accepted trees. Assume SHIFT,
NO_LABEL, the appropriate merge action, at least one non-root LABEL and the final
root LABEL are available. When input remains, a structural phase can SHIFT. When
input is exhausted, a focus with no available anchor can combine with a frontier
item. A focus with one available anchor can combine with an anchor-free item;
ML-GAP may expose it by GAP when that action is available. If no compatible item
exists, the preceding labeling decision must close the focus rather than take
NO_LABEL. That closure is permitted because another frontier item still holds
an available anchor. Conversely, a non-final group holding the last available
anchor can continue combining with anchor-free items without closing early.
The GAP guard prevents entry into a gap phase without a compatible merge.

SHIFT consumes input, each MERGE/COMBINE decreases the frontier size, and a GAP
moves one stack item before a required merge. Labeling phases alternate with
structural phases. Thus these continuations terminate at the final root. A
restricted learned inventory can still prevent coverage of a particular gold
tree, for example if a relation or GAP action was unseen. Missing actions are
reported explicitly; the decoder never invents a learned class or repairs arcs.

For n tokens, every successful set-based derivation has n SHIFT, n-1 COMBINE,
n LABEL and n-1 NO_LABEL actions, for 4n-2 in total. ML-GAP has the same count
plus its GAP actions. The final LABEL counts once although it expands into the
two-node ROOT/root chain. These are transition counts, not runtime bounds.

## Headed binary constraints in SR-GAP

SR-GAP builds a headed binary tree before restoring the non-binary projections.
The same direct terminal supplies every gold projection's head. Head-outward
binarization creates temporary nodes labeled `D_relation:`; the final artificial
ROOT and lexical root projection share the collapsed label `ROOT@D_root`.
These labels are reversibly separated from escaped dependency relations.

A raw terminal exposes its anchor. A temporary binary group also exposes exactly
one anchor; a completed dependent projection exposes none. A LEFT or RIGHT
reduction must combine exactly one exposed anchor with a completed dependent,
and its head direction must select that anchor. Two raw anchors and two
completed dependents cannot be reduced together. A temporary child must have
the same relation as its enclosing temporary or completed projection. UNARY
closes a raw terminal and cannot wrap an already completed projection or create
a temporary node. Only the full input may receive `ROOT@D_root`.

Temporary groups commit their exposed anchors to their relation. Consequently,
root reservation counts only unread terminals, raw frontier terminals and an
existing `D_root:` group. A non-root temporary group is no longer eligible to
become the sentence root. At most one temporary root group may be pending.
Creating or closing a non-root group must leave a root-eligible anchor.

A temporary group needs a further dependent before it can close. The policy
requires a completed dependent elsewhere, or an unread token that could become
one while preserving a root anchor. Before shifting the last unread token as
the sole possible root, pending non-root temporary groups must be closed. Once
input is exhausted, a temporary root group may be formed only after every
other frontier anchor has been consumed. GAP lookahead checks that at least one
learned, native-legal, dependency-valid binary reduction remains accessible
after skipping; it checks actual labels and directions, not just anchor counts.

Inductively, each completed relation projection has one direct anchor after its
temporary children are flattened. Its other children are completed projections.
The chosen binary head agrees with this anchor throughout construction. Final
root closure therefore restores exactly one ROOT wrapper over a valid lexical
root projection. The strict inverse yields a connected, acyclic, single-root
dependency tree with unchanged indexed words and supplied POS.

The constraints preserve gold head-outward oracle derivations. Every gold
binary group contains exactly one direct anchor; temporary groups retain their
parent label and have another child to incorporate. The gold root anchor stays
eligible until final closure, and every oracle GAP retains its gold reduction
partner. This is a coverage claim for the full required action vocabulary, not
a guarantee that every test relation or direction occurs in training. Restricted
learned inventories can still cause explicit decoding failures.

Every successful SR-GAP derivation uses n SHIFT, n-1 binary reductions, u unary
reductions and g GAP actions, for `2n + u - 1 + g` actions. Here u counts unary
actions in that derivation; unlike the two unheaded systems, SR-GAP's total is
not determined by sentence length and GAP count alone. Its mask is recorded as
`dependency-anchors-sr-gap-v1`; the existing ML-GAP/set-based mask remains v1.

## Reproduction and verification

- [SR-GAP notebook](../notebooks/constrained_sr_gap.ipynb)
- [ML-GAP notebook](../notebooks/constrained_ml_gap.ipynb)
- [Set-based notebook](../notebooks/constrained_set_based.ipynb)
- [Complete appendix derivations](constrained-parser-derivations.tex)
- [Training, prediction and shared inputs](discontinuous-dependencies.md)

The common eight-token English EWT example takes 31 ML-GAP actions, including
one GAP, and 30 set-based actions. Every displayed action is checked by the same
policy used during neural decoding, and both derivations recover identical
HEAD/DEPREL annotations and supplied word/POS pairs.

The [SR-GAP derivation](constrained-sr-gap-derivation.tex) uses the same input and
recovers the same dependency tree in 20 actions, with one GAP and four unary
reductions. Its notebook displays the binary heads and temporary nodes as well
as the restored tree.

The regression tests enumerate all 76 valid single-root dependency trees through
four tokens for both systems, and explore every reachable constrained prefix
through four tokens. The latter check verifies that no admitted prefix is stuck
and that all completed outputs recover valid dependencies. Longer random paths,
adverse neural action scores, root reservation, GAP lookahead and missing-action
cases provide additional implementation checks. Finite tests support the
implementation; the invariant and completion argument above state the general
conditions separately.

`tests/test_sr_gap_constraints.py` separately checks all 76 gold trees through
four tokens, every admitted SR-GAP prefix through that size, longer randomized
gold trees and action paths, escaped relation labels, head direction, temporary
categories, root reservation, GAP inventory restrictions and the production
decoder under adverse scores. These finite continuation checks do not assume
that a restricted training inventory admits a completion for every input.

New training uses constrained development decoding for model selection. An old
unconstrained checkpoint can be re-decoded with the constraints, but its original
selection rule is retained in the prediction report. Use fresh run directories
for the new condition. No datasets, model weights, predictions or operational
scheduling records belong in Git.
