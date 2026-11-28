# Shared dataset preparation

Shared resources live outside Git. Choose a working directory, for example
`shared/nine-u-dependencies` and `shared/penn-treebanks/ptb`. These are portable
examples, not required locations. Controlled parsing comparisons reuse the same
frozen inputs and upstream models.
The commands below use the external patched Stanza installation in the main README.

## Reuse the prepared shared folders

Use this route when a matching preprocessing bundle is already available. It trains no POS model
and performs no new POS inference. Each command creates a fresh parser workspace,
recasts the original dependency references, copies the selected POS checkpoint and
exact cached predictions, validates sentence/token alignment, and writes a shared
parser specification. It refuses existing run/spec destinations and never changes
the shared folder.

```sh
export SHARED_ROOT=/path/to/shared-data
python -m pipeline.shared_data attach \
  --bundle "$SHARED_ROOT/nine-u-dependencies" --corpus en_ewt \
  --spec runs/en_ewt.json --out runs/en_ewt
python -m pipeline.shared_data attach \
  --bundle "$SHARED_ROOT/penn-treebanks/ptb" --corpus en_penn \
  --spec runs/en_penn.json --out runs/en_penn
```

For all nine UDs, replace `en_ewt` with each of `grc_perseus`, `en_ewt`, `fi_tdt`,
`fr_gsd`, `he_htb`, `ru_gsd`, `ta_ttb`, `ug_udt`, and `wo_wtb`. Keep `en_penn`
separate from English EWT. Then train the syntactic components only:

```sh
python -m pipeline constrained --spec runs/en_ewt.json --systems bu td
python -m pipeline unconstrained --spec runs/en_ewt.json --systems bu td
```

Each parser defaults to seed 1111 and ten complete passes. Both conditions and both
traversals share one frozen POS tagger and the same cached `(word, predicted XPOS)`
inputs. The parser independently fine-tunes XLM-R-base for UD and BERT-large-cased
for PTB. The PTB setup uses a separate POS tagger with frozen ELECTRA-large features.

## Build private shared folders from supplied data

Obtain the original CoNLL-U train/dev/test files separately. Preserve their bytes,
sentence order, basic-word boundaries and split membership. UD multiword-token and
empty-node rows remain in stored CoNLL-U, but parsing consumes integer-ID words.
Record the UD release and source-file hashes. Changing a release, conversion or
split defines a different experiment; file hashes keep shared inputs identifiable. PTB uses the preserved `UD_English-Penn`
dependency conversion, with 39,832/1,700/2,416 train/dev/test sentences. Licensed
PTB constituency trees and raw data must also be obtained separately.

First run the main README's `pipeline.wordpos --stage prepare` and `--stage pos`
commands once per dataset. Their output must include `pos/best.pt`, a completed
`pos/ready.json`, and `pos/{train,dev,test}.predicted.jsonl`. For PTB, import the
matching completed Penn POS cache with `--shared-pos-cache`; the selected model
and cached tags are reused across constituency/dependency representations.
The import checks labeled split alignment rather than assuming equal corpus names
imply equal tokens. Parser training is not required to export preprocessing.

Supply downloaded Stanza vector, character, tokenize/MWT resources and the exact
transformer snapshot directories listed in the main README. The exporter copies
files locally; it does not download corpora, train models, or select checkpoints.
For a newly built UD workspace:

```sh
python -m pipeline.shared_data export --spec runs/en_ewt.json \
  --bundle "$SHARED_ROOT/nine-u-dependencies" \
  --resources /path/to/stanza_resources
```

Repeat with the other eight specifications to add them to the same UD bundle.
Shared encoder/resource files must match byte-for-byte across exports. For a new
PTB shared folder, provide the POS encoder independently of parser BERT:

```sh
python -m pipeline.shared_data export --spec runs/en_penn.json \
  --bundle "$SHARED_ROOT/penn-treebanks/ptb" \
  --resources /path/to/stanza_resources \
  --pos-encoder /path/to/electra-large-snapshot
```

Existing corpus directories are never overwritten. Use `attach` when the shared
folders already exist. The exporter writes independent copies, checks the completed
POS-artifact hashes and every word/tag alignment, and records split/model hashes
under `metadata/shared_data/`. It copies optional raw-text tokenize/MWT models and
their declared dependencies from the supplied Stanza resources. These tokenizers
were not used in the fixed-boundary parsing evaluation.

The exporter prepares the dependency view and upstream resources used by this
pipeline. It does not reconstruct licensed phrase trees from dependencies. A
project that also needs constituency or original raw-text supervision must obtain
those references separately and validate its alignment to the shared tokens.

## Stored input views

| View | UD path within the bundle | Contents |
| --- | --- | --- |
| Reference | `datasets/CORPUS/gold/SPLIT.conllu` | Byte-identical supplied gold data |
| Inference | `datasets/CORPUS/inputs/SPLIT.conllu` | Original words, predicted XPOS; lemma, UPOS, FEATS and dependencies masked |
| Supervised input | `datasets/CORPUS/tagged/SPLIT.conllu` | Same predicted XPOS, with reference dependency supervision |
| Portable word/POS | `datasets/CORPUS/wordpos/SPLIT.jsonl` | Original word spelling and decoded predicted labels |
| Exact recasting cache | `datasets/CORPUS/encoded_wordpos/SPLIT.jsonl` | Original cache IDs and internal label/word escaping |
| POS model | `models/pos/CORPUS/seed_1111/best.pt` | Frozen selected Stanza tagger |

The PTB equivalents are `data/dependency/en/SPLIT.conllu`,
`inputs/gold-boundaries/en/{SPLIT.conllu,SPLIT.dependency.conllu,SPLIT.predicted.jsonl}`,
`inputs/recasting/en/SPLIT.predicted.jsonl`, and `models/pos/en/1111/best.pt`.
Parenthesis spelling and protected POS labels are normalized only for internal
recasting. Sentence IDs may differ between POS-training and dependency views;
word order, token counts and decoded predicted tags are checked explicitly.

A portable word/POS record has the form below. This is a synthetic illustration.

```json
{"id": "example-1", "tokens": [["Birds", "NNS"], ["fly", "VBP"], [".", "."]]}
```

Parser XPOS caches are distinct from the predicted-UPOS caches used by the UD
T5 editors. T5 sees POS-only trees, without words. PTB UA labeling uses XPOS.

## Reusing resources in other parsers

The shared references and input-only/supervised CoNLL-U views can also be consumed
by graph-based dependency parsers or other structured predictors. Join by sentence
ID/order and assert the same basic-word sequence. Use the same frozen upstream
checkpoint and cached tags within a controlled comparison; train only each parser's
syntactic component separately.

`metadata/shared_data/CORPUS.json` records bundle-relative model, encoder, resource,
reference and prediction paths. `models/pos/.../inference.json` records the Stanza
POS loader overrides, including its independent frozen encoder. Raw-text consumers
can build a Stanza tokenize/MWT frontend from the copied resource metadata; supplied
sentence/token experiments reuse the cached inputs directly. The exporter does not
copy a Stanza source tree into Git: install the pinned external checkout in Setup.

No private data, trained models, tokenizer assets, generated pairs, or machine-
specific launch records belong in this repository.
