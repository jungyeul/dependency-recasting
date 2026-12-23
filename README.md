# Discontinuous dependency trees

This repository recasts dependency graphs as indexed, potentially discontinuous
lexical projection trees. It applies **SWAP, SR-GAP, ML-GAP and set-based parsing**
with dependency-anchor constraints and Stanza's neural encoder, then recovers
labeled dependency arcs and reports UAS/LAS. SWAP has single and compound variants.
Original token indices preserve crossing dependencies.

```mermaid
flowchart LR
    A[Supplied CoNLL-U splits] --> B[Shared Stanza POS tagger]
    B --> C[Indexed dependency projections]
    C --> D[Constrained SR-GAP]
    C --> E[Constrained ML-GAP]
    C --> F[Constrained set-based parser]
    C --> I[Constrained single-SWAP]
    C --> J[Constrained compound-SWAP]
    D --> G[Strict dependency recovery]
    E --> G
    F --> G
    I --> G
    J --> G
    G --> H[UAS and LAS]
```

The comparison uses nine UD treebanks and PTB. Each parser receives the same
`(word, predicted POS)` inputs and independently fine-tunes its transformer.
The default condition is seed **1111**, **ten complete training passes**, and
checkpoint selection by constrained development LAS. Data, model weights,
predictions and execution records stay outside Git.

## Parsing methods and notebooks

| Parser | Notebook | Representation |
| --- | --- | --- |
| SWAP (single and compound) | [Constrained SWAP](notebooks/constrained_swap.ipynb) | Headed binary projections; return one lexical item or a block to the buffer |
| SR-GAP | [Constrained SR-GAP](notebooks/constrained_sr_gap.ipynb) | Headed binary projections; GAP exposes an older combination partner |
| ML-GAP | [Constrained ML-GAP](notebooks/constrained_ml_gap.ipynb) | Non-binary projections with split-stack access |
| Set-based | [Constrained set-based parsing](notebooks/constrained_set_based.ipynb) | Non-binary projections with memory/focus access |

All four notebooks use the same short non-projective English example, verify
complete derivations and exact dependency recovery, and provide preparation,
training and prediction commands. The SWAP notebook replays both variants.
Training is disabled by default in every notebook.
See [the approach](docs/approach.md), [constraints and guarantees](docs/constrained-discontinuous.md),
and [the common appendix example](docs/derivations.tex).

## Install the recorded environment

Use Python 3.10 or newer. Install Stanza beside this repository. The native
parser backend is bundled in `vendor/parser-backend`. The recorded environment used Python 3.10.12,
Stanza 1.14.0, PyTorch 2.14.1+cu130 and Transformers 4.57.6.
Choose a PyTorch build appropriate for your CUDA installation.

```sh
git clone https://github.com/stanfordnlp/stanza.git ../stanza
git -C ../stanza checkout --detach 1f4bfdd2bff400969444cf9f290d402448c9d6d5
git -C ../stanza apply "$PWD/patches/stanza-1.14.0.patch"
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ../stanza -r requirements.txt
export DISCONTINUOUS_REPO="$PWD/vendor/parser-backend"
```

The Stanza patch preserves the recorded encoder environment. The bundled, content-pinned backend
provides the transition systems and neural scorers; this repository supplies
dependency projection, anchor constraints, the SWAP composition/history scorer, shared
preprocessing, training and evaluation. Stanza source and resources are installed
separately.

## Prepare inputs and shared POS

Start from the original CoNLL-U train/dev/test splits and downloaded model
resources. Preserve sentence order, duplicate sentences and basic-word boundaries.
Prepare and train **one** Stanza POS tagger per dataset, then freeze it and reuse
its cached predictions across all parsing methods. Matching completed POS caches
and shared bundles can be reused directly.

[Shared data preparation](docs/shared-data.md) gives the complete commands for
fresh CoNLL-U inputs, POS training or cache import, and portable bundle creation.
The shared POS stage uses words only at inference, including training retagging.
UD uses XPOS targets with UPOS fallback; PTB uses XPOS. POS is never predicted by
parsing actions. The supported comparison datasets are:

| Identifier | Treebank | Language |
| --- | --- | --- |
| `grc_perseus` | Ancient Greek Perseus | `grc` |
| `en_ewt` | English EWT | `en` |
| `fi_tdt` | Finnish TDT | `fi` |
| `fr_gsd` | French GSD | `fr` |
| `he_htb` | Hebrew HTB | `he` |
| `ru_gsd` | Russian GSD | `ru` |
| `ta_ttb` | Tamil TTB | `ta` |
| `ug_udt` | Uyghur UDT | `ug` |
| `wo_wtb` | Wolof WTB | `wo` |
| `en_penn` | PTB dependency conversion | `en` |

## Convert dependencies and prepare parser caches

With a completed shared bundle:

```sh
python -m pipeline prepare \
  --bundle shared/nine-u-dependencies --corpus en_ewt \
  --discontinuous-repo "$DISCONTINUOUS_REPO" \
  --output runs/en_ewt --methods swap compound-swap sr-gap ml-gap set-based
```

For PTB, use `--bundle shared/penn-treebanks/ptb --corpus en_penn` and a separate
output directory. Repeat for each UD identifier. This step converts every basic
dependency tree directly into an indexed projection tree, replays the static
oracles, and checks exact HEAD/DEPREL recovery. Each method receives its own cache
and training-only action inventory. A successful cache has a `READY.json` with
source hashes, split sizes, and non-projective/discontinuous counts.

## Train and evaluate

Expose one CUDA device, then train the requested systems:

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

Each run selects the highest development dependency LAS and evaluates that model
on test. Greedy decoding applies the native transition rules and dependency-anchor
constraints. Strict recovery checks the root, anchors, coverage, words and POS.
UAS/LAS include punctuation and the full original token denominator; failed
sentences receive zero correct attachments. Saved results include malformed
counts, indexed trees, recovered HEAD/DEPREL records and valid CoNLL-U exports.
See [training, decoding and output details](docs/discontinuous-dependencies.md).

To decode a selected model independently:

```sh
python -m pipeline predict \
  --checkpoint runs/en_ewt/models/sr-gap/seed_1111/best.pt \
  --cache runs/en_ewt/sr-gap --resources runs/en_ewt/resources.json \
  --discontinuous-repo "$DISCONTINUOUS_REPO" \
  --output runs/en_ewt/predictions/sr-gap/seed_1111 \
  --splits dev test --decoding constrained --device cuda:0
```

## Beam-4 comparison

Greedy decoding remains the default. To compare a saved model with beam width four,
use the same selected checkpoint and a separate output directory:

```sh
python -m pipeline predict \
  --checkpoint runs/en_ewt/models/sr-gap/seed_1111/best.pt \
  --cache runs/en_ewt/sr-gap --resources runs/en_ewt/resources.json \
  --discontinuous-repo "$DISCONTINUOUS_REPO" \
  --output runs/en_ewt/predictions/sr-gap/seed_1111_beam4 \
  --splits dev test --decoding constrained --device cuda:0 --beam-size 4
```

Beam search sums native-legal action log probabilities, then filters successors
by the same dependency constraints. It uses no length penalty. Width one retains
the existing greedy decoder. Prediction reports the search width and the original
checkpoint-selection condition; switching search does not retrain or reselect the
model. Greedy and beam outputs remain separate. The SWAP v3 masks certify a
complete structural continuation for every admitted action using the fixed
learned inventory; this replaces the earlier bounded suffix check. See the
[completion guarantee and search cost](docs/constrained-discontinuous.md#swap-and-compound-swap).

## Appendix analyses

[Appendix analysis commands](docs/appendix-analysis.md) reproduce projectivity
subsets, independent projection audits, oracle action workloads and paired
saved-model greedy/beam-4 results. The tools check checkpoint fingerprints and
full-denominator scores, then write LaTeX tables and aggregate CSVs without
training or distributing datasets. The completed comparison independently validates
51,760 outputs for each search method, with zero incomplete or invalid outputs.
The [main results table](results/appendix/updated-main-results.tex) and
[validation summary](results/appendix/completion-validation.json) contain the reported results.

## Verify the implementation

```sh
python -m unittest discover -s tests -v
```

Set `DISCONTINUOUS_REPO` as above to enable all structural checks. The suite covers
all 76 single-root trees through four tokens across the five configurations,
exhaustive short constrained prefixes, longer random paths, adverse decoder scores, POS
isolation, compound-return equivalence and distinct action IDs, and the complete
shared-input-to-parser-cache preparation path. Neural integration checks require PyTorch and Stanza. The worked notebook cells run on
CPU without downloading datasets or starting training.

## Repository contents

- `pipeline/discontinuous/`: conversion/inverse, constraints, preparation for five parsers, training and decoding.
- `pipeline/inputs.py`, `shared_pos.py`, `import_pos.py`, `shared_data.py`: common CoNLL-U/POS preparation and frozen bundle reuse.
- `vendor/parser-backend/`: content-pinned native transitions and neural adapters, without Git metadata.
- `notebooks/`: SWAP (both variants), SR-GAP, ML-GAP and set-based worked examples.
- `docs/`: method, shared data, constraints, commands and the common derivation example.
- `configs/treebanks.json`: portable language/resource presets for the ten datasets.
- `tests/`: synthetic integrity, conversion and parser tests.
- `patches/`, `licenses/`: the recorded Stanza compatibility patch and attribution.

The repository contains the discontinuous dependency representation and its
parsing applications. Both the top-level commands and `pipeline.discontinuous.*`
module commands support the same shared-bundle layouts. Use the frozen source
version recorded by an existing training run when resuming it; new source fingerprints require fresh training outputs.

## Anonymous distribution

For anonymous review, publish a source archive in a fresh anonymous repository.
The archive should contain this source tree and omit Git history, remotes, and
notebook outputs. Preserve the third-party license notices and data citations.
The bundled backend removes the need for an author-owned clone URL. Use an
anonymous hosting account or review service. In a fresh source copy without a
`.git` directory, set repository-local anonymous authorship before the first commit:

```sh
git init -b main
git config --local user.name "Anonymous"
git config --local user.email "anonymous@example.invalid"
git add .
git commit -m "Initial source release"
```
