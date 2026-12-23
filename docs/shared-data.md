# Shared CoNLL-U and POS preparation

Each dataset has one shared upstream condition. Train or import its frozen Stanza
POS model once, cache predictions for all splits, and reuse those exact inputs for
SWAP (single and compound), SR-GAP, ML-GAP and set-based parsing. All generated files remain outside Git.

## Original splits and resources

The reported nine-treebank condition uses UD 2.14. Obtain its train/dev/test
CoNLL-U files and the required pretrained resources separately. The reported
reference and predicted-POS split fingerprints are supplied in
[the data provenance table](../results/appendix/data-provenance.csv).
Preserve the original bytes, sentence order, duplicate sentences,
split membership and integer-ID word boundaries. Multiword-token and empty-node
rows remain in the stored references but are not additional parser tokens. PTB
uses the supplied dependency conversion and its train/dev/test splits.

The recorded transformer snapshots were:

| Role | Model | Revision |
| --- | --- | --- |
| UD parser and frozen POS features | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| PTB parser | `google-bert/bert-large-cased` | `06fa25dc1b6e034e91607fd67c247051ccaeff65` |
| PTB frozen POS features | `google/electra-large-discriminator` | `c13c3df7efadc2162f42588bd28eb4e187d602a5` |

Download the exact snapshots, for example with
`huggingface_hub.snapshot_download(repo_id=..., revision=...)`, and supply the
returned local directories. Stanza vector and character packages are:

| Dataset | Language | Pretrain | Forward/backward character packages |
| --- | --- | --- | --- |
| `grc_perseus` | `grc` | `conll17` | omit |
| `en_ewt` | `en` | `conll17` | `1billion` |
| `fi_tdt` | `fi` | `conll17` | `conll17` |
| `fr_gsd` | `fr` | `conll17` | `newswiki` |
| `he_htb` | `he` | `conll17` | `oscar` |
| `ru_gsd` | `ru` | `conll17` | `newswiki` |
| `ta_ttb` | `ta` | `fasttextwiki` | omit |
| `ug_udt` | `ug` | `conll17` | omit |
| `wo_wtb` | `wo` | `fasttextwiki` | omit |
| `en_penn` | `en` | `conll17` | `1billion` |

## Prepare syntax-free POS inputs

```sh
python -m pipeline inputs --corpus en_ewt --lang en \
  --train data/en_ewt/train.conllu --dev data/en_ewt/dev.conllu \
  --test data/en_ewt/test.conllu --output runs/upstream/en_ewt \
  --transformer /path/to/xlm-roberta-base-snapshot \
  --pretrain /path/to/stanza_resources/en/pretrain/conll17.pt \
  --forward-charlm /path/to/stanza_resources/en/forward_charlm/1billion.pt \
  --backward-charlm /path/to/stanza_resources/en/backward_charlm/1billion.pt
```

This produces `input_spec.json` and `pos_inputs/{train,dev,test}.jsonl`. Each
record contains only a sentence ID and word/gold-POS pairs. HEAD and DEPREL never
enter POS input records. XPOS supplies supervision, with UPOS then `X` fallback.
The original Stanza lexical normalization and protected POS-label encoding are
preserved. Source and input hashes detect later changes.

For PTB use `--corpus en_penn --lang en`, the PTB split files and output directory,
`--transformer /path/to/bert-large-cased-snapshot`, and
`--pos-transformer /path/to/electra-large-snapshot`. This keeps the parser and POS
encoders independent. The other resource flags follow the table above.

## Train or import one frozen tagger

Train a fresh dataset-specific POS tagger:

```sh
python -m pipeline pos \
  --spec runs/upstream/en_ewt/input_spec.json \
  --output runs/upstream/en_ewt/pos --device cuda:0
```

The recorded POS condition uses seed 1111, frozen transformer features, batch size
64, at most 50,000 updates, development XPOS evaluation every 100 updates, and
selection by highest development accuracy with the earliest tie. After 3,000
updates without improvement, Adam switches to AMSGrad; another 3,000 stops the run.
The selected tagger predicts all three splits from words only, including in-sample
training retagging. `pos/ready.json` records completion, selection and hashes.

To reuse a matching completed POS cache, replace that training command with:

```sh
python -m pipeline import-pos \
  --spec runs/upstream/en_ewt/input_spec.json \
  --source /path/to/completed-pos-cache --output runs/upstream/en_ewt/pos
```

The cache must include `best.pt`, `ready.json`, and the three
`SPLIT.gold.conllu`/`SPLIT.predicted.jsonl` pairs. Import checks every labeled word
and split before copying. It accepts raw Penn-style tags and the protected labels
produced here; `--label-format raw` or `encoded` resolves a nonstandard cache.
A model trained on another representation can be reused only when its words and
gold POS align. A new shared condition must not silently replace an existing one.

## Export a reusable bundle

```sh
python -m pipeline bundle export \
  --spec runs/upstream/en_ewt/input_spec.json \
  --bundle shared/nine-u-dependencies --resources /path/to/stanza_resources
```

Repeat for the other UD datasets to populate the same bundle. Export verifies the
completed POS artifact hashes, copies references and resources, and writes relative
paths in `metadata/shared_data/CORPUS.json`. Existing shared files must match
byte-for-byte. Optional tokenizer/MWT resources and their dependencies are copied
for reuse in raw-text projects; the parsing comparison uses supplied boundaries.
For PTB use its input specification and `--bundle shared/penn-treebanks/ptb`.
Its separate POS encoder is taken from the specification.

| View | UD bundle path | Content |
| --- | --- | --- |
| Original references | `datasets/CORPUS/gold/SPLIT.conllu` | Byte-identical supplied data |
| Inference | `datasets/CORPUS/inputs/SPLIT.conllu` | Original words and predicted XPOS; other supervision masked |
| Supervised input | `datasets/CORPUS/tagged/SPLIT.conllu` | Same predicted XPOS and original dependency supervision |
| Portable word/POS | `datasets/CORPUS/wordpos/SPLIT.jsonl` | Original spelling and decoded predicted POS |
| Parser word/POS cache | `datasets/CORPUS/encoded_wordpos/SPLIT.jsonl` | Normalized words and protected predicted labels |
| Frozen tagger | `models/pos/CORPUS/seed_1111/best.pt` | Selected Stanza POS model |

A portable record looks like this synthetic illustration:

```json
{"id": "example-1", "tokens": [["Birds", "NNS"], ["fly", "VBP"]]}
```

The PTB equivalents retain `data/dependency/en/SPLIT.conllu`,
`inputs/gold-boundaries/en/`, `inputs/recasting/en/SPLIT.predicted.jsonl` and
`models/pos/en/1111/`. The reader supports these existing shared layouts as well
as freshly exported metadata. Corpus identity is checked through words, labels
and recorded hashes, rather than assumed from the name.

## Reuse an existing bundle directly

Skip all upstream stages if a matching bundle already exists:

```sh
python -m pipeline prepare \
  --bundle shared/nine-u-dependencies --corpus en_ewt \
  --discontinuous-repo "$DISCONTINUOUS_REPO" --output runs/en_ewt \
  --methods sr-gap ml-gap set-based
```

This reads the frozen bundle and creates separate parser caches without modifying
its POS model or predictions. Continue with the training commands in the README.
The same shared references, tagger and input-only CoNLL-U views can be reused by
other parsing projects under the same boundary and tagging condition.
