# Direct discontinuous dependency parsing

This pipeline converts a basic dependency tree directly into an indexed
constituency representation, trains constrained SR-GAP, ML-GAP or set-based
parsers, and recovers dependencies from their output. Unconstrained decoding
remains available as a separate condition. It does not apply PATH or any other
pseudo-projectivization. PTB uses the same supplied dependency CoNLL-U splits as
the continuous recasting experiment; it does not use DPTB phrase trees.

## Representation

For every token h, construct a projection labeled with its incoming dependency
relation. Its children are h's own POS/word preterminal and the projections of
h's direct dependents. An artificial ROOT wraps the root token's projection.
Leaves retain their original zero-based surface indices. Child serialization
uses the minimum descendant index, while a child's full yield can be gapped.
Labels are reversibly escaped so relation subtypes cannot collide with SR-GAP's
binarization and unary-chain notation.

The inverse identifies the unique direct terminal of each projection as its
anchor. The anchor of the parent projection supplies HEAD, and the child's
projection label supplies DEPREL. The ROOT child's anchor receives HEAD 0. This
recovers every original arc, including non-projective arcs. One projection per
token and exactly one direct terminal per projection are required for a valid
inverse.

SR-GAP uses head-outward binarization for its static oracle; each gold projection's
own terminal supplies the head. No phrase-category head rules are estimated or
imported. Debinarization restores the original projections before dependency
recovery. ML-GAP and set-based parsing use the non-binary projections directly.
All three consume only words and frozen predicted POS during decoding. Their
native action rules and method-specific feature templates come from the pinned
backend below. All three methods additionally enforce the
dependency-anchor policy described in [Constrained discontinuous parsing](constrained-discontinuous.md).
Invalid or incomplete outputs are reported explicitly, without automatic repair
or post-editing. SR-GAP also constrains binary head direction, temporary-node
labels and continuation before debinarization.

## Inputs and preparation

Prepare the shared upstream bundles as described in [Shared dataset
preparation](shared-data.md). Reuse the same frozen Stanza XPOS predictions for
all three parsers. Training uses the existing in-sample retagging policy;
development and test use cached predicted POS. No new POS tagger is needed when
a matching bundle already exists.

The nine UD corpus identifiers are `grc_perseus`, `en_ewt`, `fi_tdt`, `fr_gsd`,
`he_htb`, `ru_gsd`, `ta_ttb`, `ug_udt` and `wo_wtb`; PTB is `en_penn`. Integer-ID
basic words are parser tokens. Multiword-token and empty-node rows are preserved
in CoNLL-U export, but are not additional parser tokens. No sentence-length
filtering, sentence deduplication or split mixing is performed.

Install this repository's Stanza environment as documented in the README. Clone
the external parser backend at the exact revision used here:

```sh
git clone https://github.com/jungyeul/discontinuous-constituency.git ../discontinuous-constituency
git -C ../discontinuous-constituency checkout --detach 02d338288afacd130b1fc59a3726ba0cd3756214
export DISCONTINUOUS_REPO="$PWD/../discontinuous-constituency"
python -m unittest tests.test_discontinuous tests.test_discontinuous_constraints tests.test_sr_gap_constraints -v
```

Prepare one corpus from its shared dependency/POS bundle:

```sh
python -m pipeline.discontinuous.prepare \
  --bundle shared/nine-u-dependencies --corpus en_ewt \
  --discontinuous-repo "$DISCONTINUOUS_REPO" \
  --output runs/discontinuous/en_ewt --methods sr-gap ml-gap set-based
```

For PTB, use `--bundle shared/penn-treebanks/ptb --corpus en_penn` and a separate
output directory. Repeat for the other UD identifiers above. Preparation checks
exact HEAD/DEPREL recovery and complete static-oracle replay on every sentence in
all three splits. Only training actions enter the learned action inventory; the
SR-GAP inventory includes training-derived root-unary closure for singleton
inputs. Each successful cache has a `READY.json` with split counts, source and
cache hashes, non-projective/discontinuous counts, and zero exclusions. Do not
train on a cache without that marker.

## Training and evaluation

Each method uses seed 1111 and ten complete training passes. All methods share
full transformer fine-tuning (XLM-R base for UD; BERT large cased for PTB), the
same frozen vector/character resources when available, a two-layer Stanza word
LSTM of width 512, and 20-dimensional learned POS embeddings. The pinned parser
backend supplies each method's action scorer and feature template. Training uses
static teacher forcing, AdamW with parser learning rate 0.001 and transformer
learning rate 0.00002, zero weight decay and gradient clipping at 5. The optimizer
batch is four sentences, accumulated one sentence at a time with action-count
weighting. BF16 autocast and transformer gradient checkpointing reduce activation
memory; trainable parameters and optimizer states remain FP32. Greedy decoding
uses the native legality checks and dependency-anchor constraints. Teacher-forcing
loss remains native action cross-entropy. The model is selected by highest constrained development
LAS, with the earliest epoch winning ties. Test data do not select models.

```sh
for method in sr-gap ml-gap set-based; do
  python -m pipeline.discontinuous.train \
    --method "$method" --cache "runs/discontinuous/en_ewt/$method" \
    --resources runs/discontinuous/en_ewt/resources.json \
    --discontinuous-repo "$DISCONTINUOUS_REPO" \
    --output "runs/discontinuous/en_ewt/models/$method/seed_1111_constrained" \
    --seed 1111 --epochs 10 --decoding constrained
done
```

The caller selects the visible GPU. Use a separate output for each corpus and
method. `--resume` restores the last complete epoch, optimizer and random states;
it preserves a total budget of ten complete passes. `--smoke` performs a separate
one-update neural check and never writes a reported result.

`best.pt` contains all trained weights, including the fully fine-tuned
transformer. Frozen vector/character models are reconstructed from the shared
bundle. `last.pt` also preserves optimizer and random states. `run.json` records
the settings and source/cache fingerprints. `metrics/` records every epoch.
Development/test `.predictions.jsonl` files contain one ordered record per input
sentence, recovered HEAD/DEPREL arrays for valid outputs and explicit errors for
invalid outputs. Indexed `.mrg` files preserve the parser outputs.

UAS and LAS use the complete original token denominator, including punctuation.
A sentence with an invalid projection or an incomplete decode receives zero
correct arcs; it is never silently removed from the score. With the fixed input
tokenization, LAS uses CoNLL-18's relation-subtype normalization. `LAS_full` also
reports exact DEPREL equality. The malformed-sentence count and ratio accompany
each score. `.valid.conllu` exports only valid sentences for inspection; the
reported full-split scores always come from the complete prediction records.
These exports preserve original non-basic rows and do not invent dependencies
for failed sentences.

Datasets, weights, caches, predictions, shared resources and machine-specific
execution records are generated outside Git. The repository contains only the
conversion/training/evaluation code, settings, documentation and synthetic tests.

## Notebooks and a common example

- [Constrained SR-GAP](../notebooks/constrained_sr_gap.ipynb)
- [Constrained ML-GAP](../notebooks/constrained_ml_gap.ipynb)
- [Constrained set-based parsing](../notebooks/constrained_set_based.ipynb)

All three notebooks contain the same eight-token English EWT illustration, full
verified derivations, legality diagnostics and disabled-by-default commands for
preparation, training and prediction. The ML-GAP derivation takes 31 actions;
the set-based derivation takes 30. SR-GAP takes 20, including one GAP, four unary
reductions and seven binary reductions. Its temporary nodes are removed before
recovery. All three recovered dependency trees agree exactly.
[Appendix-ready LaTeX](constrained-parser-derivations.tex) includes both complete derivation
tables for ML-GAP and set-based parsing; the [SR-GAP derivation](constrained-sr-gap-derivation.tex)
uses the same English example. No corpus files or model weights are
included; the single worked illustration is documented with its source.

## Predicting with an existing checkpoint

```sh
python -m pipeline.discontinuous.predict \
  --checkpoint runs/discontinuous/en_ewt/models/ml-gap/seed_1111_constrained/best.pt \
  --cache runs/discontinuous/en_ewt/ml-gap \
  --resources runs/discontinuous/en_ewt/resources.json \
  --discontinuous-repo "$DISCONTINUOUS_REPO" \
  --output runs/discontinuous/en_ewt/predictions/ml-gap/seed_1111_constrained \
  --splits dev test --decoding constrained --device cuda:0 --batch-size 1
```

This does not retrain. Use `--device cpu` for CPU inference and
`--decoding unconstrained` for the native-legality baseline. An empty output
directory is required. Checkpoint metadata records whether its development
selection used constrained or unconstrained decoding. Re-decoding an older
checkpoint does not change how that checkpoint was originally selected.

Use a fresh output directory for new constrained training. Its source and
selection protocol differ from the stopped unconstrained runs, so their training
states cannot silently be resumed under the new protocol. Existing cache files,
shared POS inputs and baseline predictions remain valid and reusable.
