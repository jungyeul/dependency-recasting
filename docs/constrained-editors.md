# Constrained editor variants

These methods apply to the earlier constrained parser predictions. They are
separate from the current fully fine-tuned parser comparison and from unconstrained
UA-only labeling. Each T5 editor preserves the source brackets, POS sequence, root,
PATH markers and heads. UD uses predicted UPOS; PTB has separate XPOS/UPOS runs.
The generic models cover the nine UDs only. Recreate data from retained second-half
predictions with the original split/order and cached POS before training editors.

## Original and new T5 data

Use the main README's language-specific and generic preparation/training commands
for the original editor. A completed or prepare-only editor directory contains
`train.jsonl`, `dev.jsonl`, `test.jsonl`, `PREPARED.json` and `tree-config.json`.
The new editor starts from the same pretrained T5-base snapshot, using these same
source predictions and development/test examples:

```sh
python -m pipeline.identity_once --editor runs/en_ewt/editor \
  --output runs/en_ewt/new_editor --corpus en_ewt \
  --model /path/to/t5-base-snapshot --device cuda:0
python -m pipeline.identity_once --editor runs/generic_upos/editor \
  --output runs/generic_upos/new_editor \
  --model /path/to/t5-base-snapshot --device cuda:0
```

Identity pairs are deduplicated across the entire selected pool. Every nonidentity
occurrence remains, including repeated identical corrections. For the generic pool,
an identity shared by several languages is stored once; its contribution is split
equally among its origin languages. Retained-example loss weights give each of the
nine languages equal total weight. Multiplicity of an identity does not increase
its training weight. `DATASET.json` records before/after counts, origin languages,
weights, and verification of the unchanged nonidentity multiset.

Use `--prepare-only` to inspect pairs. Later add `--train-only` with the same editor
and output arguments. Training uses the original settings: seed 1111, at most twenty
epochs, patience three, batch size two, eight accumulation steps and learning rate
5e-5. New output directories prevent overwriting existing experiments.

## Development-tuned edit penalties

For a completed language-specific editor, including either PTB POS variant:

```sh
python -m pipeline.inference_penalty --editor runs/en_ewt/editor \
  --output runs/en_ewt/penalties --device cuda:0
```

Use `pipeline.generic_penalties` for a completed generic UD editor. Repeat with
`new_editor` to evaluate the new model. Weights stay frozen. The candidate penalties
are 0, 0.1, 0.25, 0.5, 1, 2 and 4, plus keeping the source unchanged. A penalty is
added to the source-label logit only at editable opening labels. The closing label
still matches its opening. Development mean LAS across TD/BU selects a setting;
ties prefer fewer edits, then stronger source preference. Generic evaluation selects
one setting per language. Test scores do not select settings. `SELECTION.json`,
`DEV_COMPARISON.json` and `COMPLETE.json` record the comparisons.

## KEEP/REPLACE selectors

For a language-specific UD T5, train a language-specific selector:

```sh
python -m pipeline.keep_replace_selector --editor runs/en_ewt/editor \
  --output runs/en_ewt/selector --device cuda:0
```

The same command accepts the new language-specific editor and automatically uses
its retained training occurrences. For PTB, use `pipeline.penn_keep_replace_selector`
with the XPOS or UPOS editor. It preserves the Penn feature-space/POS-variant adapter.
Each POS variant has its own selector; `--feature-editors` can supply the matching
feature-vocabulary sources when reconstructing a saved Penn comparison.

For a generic T5 proposer:

```sh
python -m pipeline.generic_keep_replace_selector \
  --editor runs/generic_upos/editor --output runs/generic_upos/selector --device cuda:0
python -m pipeline.new_generic_selector \
  --editor runs/generic_upos/new_editor --output runs/generic_upos/new_selector --device cuda:0
```

These train one pooled UD selector. To train a language-specific selector on the
same generic T5 proposals, reuse the matching generic selector's completed feature
cache; T5 inference is not repeated:

```sh
python -m pipeline.cached_language_selector \
  --editor runs/generic_upos/new_editor --cache runs/generic_upos/new_selector \
  --corpus en_ewt --output runs/en_ewt/new_generic_proposer_selector
```

Run this once per UD treebank. The original generic editor/cache combination works
with the same command. Complete the generic selector first; missing prerequisites
raise a clear error instead of starting a background queue.

Selectors keep T5 frozen. Inputs include its decoder states, original/proposed
relations, POS/head POS, confidence and source structural features. A replacement
is supervised only when it improves coarse LAS on a correct-head edge; otherwise
the target is KEEP. Proposals on T5's training examples are in-sample, not
cross-fitted. Only positions where T5 proposes a change are candidate edits.
The BiLSTM selector trains on CPU for at most fifty epochs, patience ten, with seed
1111; development LAS selects its epoch and acceptance threshold. Generic training
and selection give languages equal weight. A keep-all threshold is allowed.

T5 proposal generation uses `--device`; physical GPU allocation is external to this
repository. `--memory-gib` is an optional upper limit, not a reservation. Outputs
include selected settings, selector weights, feature-space metadata, before/after
scores, predictions and per-token decisions. A REPLACE decision substitutes T5's
proposed label; it does not generate another label. Structure and UAS stay fixed.
No penalties or selectors were evaluated for the unconstrained UA labelers.
