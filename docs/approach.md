# Approach

We use constituency parsing machinery to predict dependency trees. A dependency
projection becomes a non-binary constituent containing one POS-tagged lexical head
and its dependent projections. Projection labels encode dependency relations;
children follow the sentence's word order. PATH pseudo-projectivization handles
nonprojective inputs before recasting, and dependency recovery applies the inverse
PATH procedure. Preparation records conversion and round-trip statistics.

A separate Stanza POS tagger supplies `(word, predicted XPOS)` pairs. It is trained
once per dataset and seed condition, selected on development POS accuracy, and
frozen before parsing. The same checkpoint retags training in-sample and supplies
development/test tags. TD/BU and constrained/unconstrained parsers reuse exactly
those inputs. Parsing actions predict syntactic structure and labels, not POS.
Each parser independently fine-tunes its pretrained transformer.

## Constrained and unconstrained parsing

Both variants learn canonical top-down or bottom-up non-binary derivations through
static-oracle action sequences and teacher forcing. For a controlled comparison,
data, seeds, pass budget, representations, optimizer settings and model selection
are shared. Development bracket F1 selects the syntactic checkpoint. Greedy and
beam-4 decoding reuse that checkpoint.

Constrained decoding adds dependency-specific legality checks to constituency
transitions, including the requirement for a single direct lexical head in each
projection. Unconstrained decoding uses ordinary constituency transition legality.
Its outputs may violate dependency headedness. The deterministic one-head repair
establishes a usable projection structure before dependency recovery, introducing
`UA` where the repaired arc has no assigned relation. This is the procedure called
“manual fixing” in experiment outputs; it runs automatically.

Evaluate unconstrained predictions both before and after repair. Raw evaluation
applies no fixing: each malformed or failed sentence contributes zero correct
attachments for all its tokens in the full test denominator. Fixed evaluation uses
the repaired output. Both include punctuation and use the same basic-word
segmentation and CoNLL-2018 attachment scorer. Repair and post-editing conditions
must remain explicit when comparing scores.

## Structure-preserving T5 editing

Train auxiliary BU/TD parsers on the first half of the training sentences and
predict the second half with beam four, preserving corpus order. These auxiliary
parsers share the full-data frozen POS tagger; the second half is held out from
syntactic-parser training. Pool their held-out predictions to construct editor
source/target pairs. Development predictions select editor checkpoints/settings;
test predictions provide final evaluation.

The editor input is a paired-label linearization containing only POS leaves and
dependency opening/closing labels. For example:

```text
source: (root (dep NOUN )dep VERB )root
target: (root (obj NOUN )obj VERB )root
```

There are no surface words, position tokens or uppercase ROOT wrapper in T5 input.
UD editors use shared predicted UPOS leaves from a frozen Stanza POS pipeline,
separately from parser XPOS. PTB uses XPOS, with a separate UPOS variant
for relation-editing comparisons. Ordered POS copying and constrained decoding fix
bracket positions, child/POS order, root placement and PATH markers. Only relation
labels can change, and each closing label matches its opening. Original words are
restored from the predicted template. Dependency heads and UAS remain fixed.

The two editing tasks have different supervision:

- Relation correction can revise assigned DEPRELs. A correct-head edge receives its
  gold relation in the target; an incorrect-head edge keeps its source label.
- UA labeling changes only `UA` placeholders. Existing labels stay fixed. UA slots
  receive their dependent token's gold relation, including when the predicted head
  is wrong; root-incompatible training rows are excluded explicitly. Sentences
  without UA are copied without updating the UA model.

Generic UD editors share one model across nine treebanks with equal language
weight. PTB remains a separate dataset-specific model. Generic UA training does
not require completed language-specific editors.

## Identity pairs and edit selection

Original T5 training retains every available pair. The new variant retains one
copy of each exact identity pair and every occurrence of a nonidentity pair.
For generic training, identities shared across languages remain single examples,
with origin shares and loss weights preserving equal total language contribution.
Development/test examples are unchanged.

Two alternatives control edits from a frozen relation-correction T5. An edit
penalty increases the source-label score at editable openings; development LAS
selects its strength. A KEEP/REPLACE sequence selector accepts the T5-proposed label
or retains the source label at each proposed edit. It uses frozen T5 states,
relation/POS information, confidence and structural features. Beneficial label
changes on correct-head edges receive REPLACE supervision; other proposals receive
KEEP. Selector training proposals are in-sample, not cross-fitted. Its epoch and
acceptance threshold are selected on development data, with keep-all allowed.
Language-specific or generic selectors can use the matching T5 proposals. Neither
alternative changes bracketing, POS or dependency heads.
