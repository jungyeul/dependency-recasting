# Training and evaluation

The direct pipeline consumes a frozen shared dependency/POS bundle. Its methods
are `swap` (single-SWAP), `compound-swap`, `sr-gap`, `ml-gap`, and `set-based`.
See [the approach](approach.md) for projection and inverse, and
[shared data preparation](shared-data.md) to create or reuse the upstream inputs.

## Conversion and oracle caches

```sh
python -m pipeline prepare \
  --bundle shared/nine-u-dependencies --corpus en_ewt \
  --discontinuous-repo "$DISCONTINUOUS_REPO" \
  --output runs/en_ewt --methods swap compound-swap sr-gap ml-gap set-based
```

For PTB use `--bundle shared/penn-treebanks/ptb --corpus en_penn`. Repeat for the
other eight UDs. Every sentence retains its basic-word indices, supplied split,
word order and shared predicted POS. Preparation checks direct dependency recovery
and complete static-oracle replay for every sentence, including non-projective
structures and duplicates. SWAP and SR-GAP use the direct lexical anchor for
head-outward binarization. Each restored projection is checked against the
original gold tree. Both SWAP variants share their Stanza composition, recurrent stack, action
history and scorer dimensions; compound counts have distinct learned action and
history-embedding IDs.

The generated layout is:

```text
runs/CORPUS/
  resources.json
  sr-gap/     {train.pkl, dev.pkl, test.pkl, inventory.pkl, READY.json}
  ml-gap/     {train.pkl, dev.pkl, test.pkl, inventory.pkl, READY.json}
  set-based/  {train.pkl, dev.pkl, test.pkl, inventory.pkl, READY.json}
  swap/       {train.pkl, dev.pkl, test.pkl, inventory.pkl, READY.json}
  compound-swap/ {train.pkl, dev.pkl, test.pkl, inventory.pkl, READY.json}
```

Each `READY.json` records the backend revision, original source and POS hashes,
split/cache hashes, sentence/token counts and non-projective/discontinuous counts.
Only training actions enter the learned inventory. SR-GAP adds training-derived
root-unary closure for singleton inputs; the SWAP variants similarly include
training-derived ROOT/D_root closure and allow its two unary actions.
Development/test annotations validate
conversion but never expand the learned vocabulary. Training requires successful
preparation markers and matching fingerprints.

## Neural training

```sh
for method in swap compound-swap sr-gap ml-gap set-based; do
  python -m pipeline train \
    --method "$method" --cache "runs/en_ewt/$method" \
    --resources runs/en_ewt/resources.json \
    --discontinuous-repo "$DISCONTINUOUS_REPO" \
    --output "runs/en_ewt/models/$method/seed_1111" \
    --seed 1111 --epochs 10 --decoding constrained
done
```

Expose exactly one CUDA device for a training process. The command does not select
a physical GPU or schedule other jobs. All methods use the same frozen predicted
POS inputs and pretrained resources; the syntactic components train independently.

| Setting | Value |
| --- | --- |
| Seed and complete passes | 1111 and 10 |
| Word encoder | Stanza two-layer LSTM, width 512 |
| Learned POS embedding | 20 dimensions |
| UD / PTB transformer | XLM-R base / BERT large cased |
| Transformer update | Full fine-tuning, last four layers mixed |
| Optimizer | AdamW, zero weight decay |
| Parser / transformer learning rate | 0.001 / 0.00002 |
| Effective batch / microbatch | 4 sentences / 1 sentence |
| Loss weighting | Action-averaged native teacher-forcing cross-entropy |
| Gradient clipping | 5 |
| Mixed precision | BF16 autocast; FP32 parameters and optimizer states |
| Activation memory | Transformer gradient checkpointing |
| Model selection | Highest constrained development LAS, earliest tie |
| Decoding | Greedy, native legality plus dependency-anchor constraints |

The pinned backend supplies native transitions and oracle extraction. SWAP uses
Stanza composition, recurrent stack representations and action history with
scorer version `stanza-composition-history-v2`; SR-GAP uses its native Stanza
composition/history model. ML-GAP and set-based retain their native scorers. Decoding initialization receives only the input lexical items. No gold
projection links or dependencies reach the decoder. The selected model is tested
once after ten complete passes.

`--resume` restores the last complete epoch, optimizer and random states while
preserving a total budget of ten passes. Source/cache/settings fingerprints must
match. `--smoke` performs one diagnostic update and recovery check in a separate
output; it is not a reported experiment. Each run writes `run.json`, per-epoch
metrics, `best.pt`, `last.pt` and final `result.json`. Checkpoints include trained
transformer weights; frozen vector/character models are reconstructed from the
shared resource bundle.

## Saved prediction and dependency evaluation

```sh
python -m pipeline predict \
  --checkpoint runs/en_ewt/models/sr-gap/seed_1111/best.pt \
  --cache runs/en_ewt/sr-gap --resources runs/en_ewt/resources.json \
  --discontinuous-repo "$DISCONTINUOUS_REPO" \
  --output runs/en_ewt/predictions/sr-gap/seed_1111 \
  --splits dev test --decoding constrained --device cuda:0 --batch-size 1
```

Change the method and its paths together. Prediction requires a fresh output
folder and supports `--device cpu`. The default is constrained decoding;
`--decoding unconstrained` is a native-legality ablation of these same discontinuous
systems. Re-decoding a saved model records its original selection protocol.

Strict recovery checks terminal coverage, words, POS, unique direct anchors and
root conditions. Each split produces:

- `.predictions.jsonl`: one ordered valid/error record per original sentence.
- `.mrg`: indexed projection trees, with explicit failure lines.
- `.valid.conllu`: recovered dependencies for valid sentences, preserving original surface fields.
- `.scores.json`: full-split UAS/LAS, exact-label LAS, projection F1 and malformed counts.

Attachment metrics count every original basic word, including punctuation.
Invalid or incomplete sentences receive zero correct attachments in the full
original denominator. LAS strips relation subtypes as in CoNLL-18; `LAS_full`
uses exact DEPREL equality. The valid-only export is for inspection and never
supplies the score denominator. All caches, weights, references, predictions and
runtime records remain outside Git.

## Beam search

Pass `--beam-size 4` to `pipeline predict` for a separate beam comparison. The
training decoder and default prediction remain greedy (`--beam-size 1`). Use the
same development-selected checkpoint, shared POS and evaluation references for
both searches, and a distinct output directory.

Scores sum log probabilities normalized over native-legal options, matching the
native training loss. Dependency constraints filter successors after normalization.
Completed and active hypotheses compete in the same fixed-width derivation beam;
no length penalty or structural repair is applied. Equal scores use the stable
class/partner order. A best completed hypothesis can terminate search because
future log probabilities are non-positive. Dead or bounded-out prefixes are pruned;
if no completion survives, that sentence receives the ordinary full-denominator
failure score. Metadata records beam width and the original greedy model selection.
