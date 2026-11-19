# Recasting dependency parsing as constituency parsing

This repository runs canonical top-down (TD) and bottom-up (BU) parsers on dependencies recast as constituency trees. It includes data conversion, parser training, decoding, dependency recovery and evaluation, and T5 tree post-editing for UD, PTB, and CTB. Supply your own CoNLL-U splits and model resources.

## Setup

Use Python 3.10 or newer, Git, Java, and a [Stanford CoreNLP distribution](https://stanfordnlp.github.io/CoreNLP/download.html). CoreNLP 4.5.10 is suitable. For CUDA, use a PyTorch build compatible with your GPU. The default device is `cuda:0`. Pass `--device cpu` for a small CPU run.

The parser used **Stanza 1.14.0** at upstream commit [`1f4bfdd2bff400969444cf9f290d402448c9d6d5`](https://github.com/stanfordnlp/stanza/commit/1f4bfdd2bff400969444cf9f290d402448c9d6d5) with the included patch. Run these commands from this repository. They keep Stanza in a sibling directory.

```sh
git clone https://github.com/stanfordnlp/stanza.git ../stanza
git -C ../stanza checkout --detach 1f4bfdd2bff400969444cf9f290d402448c9d6d5
git -C ../stanza apply "$PWD/patches/stanza-1.14.0.patch"
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ../stanza -r requirements.txt
export CORENLP_HOME=/path/to/stanford-corenlp
```

For an existing checkout at that revision, apply the patch once and pass `--stanza /path/to/stanza` if it is elsewhere. The pipeline resolves the language's Stanza vector and character models and uses Stanza's POS tagger by default. Use `--resources` for a different model cache, `--pretrain` for a local Stanza embedding file, and `--gold-pos` to keep the input tags. The default frozen transformer is BERT large cased for English, BERT base Chinese for Simplified Chinese, and XLM-R base for other languages. Override it with `--bert-model`. The language code follows Stanza, for example `en` or `zh-hans`.

## Run an experiment

Each invocation takes one treebank with separate train, dev, and test files in CoNLL-U format. Use a common output directory to reuse full-data constrained models in post-editing. Each selected parser runs independently for each seed. The default is TD and BU with seeds 1111, 2222, and 3333.

```sh
# Constrained TD with one seed
python -m pipeline constrained --lang en --systems td --seeds 1111 \
  --train data/train.conllu --dev data/dev.conllu --test data/test.conllu --out runs/example

# T5 tree post-editing with pooled TD and BU predictions from all three seeds
python -m pipeline postedit --lang en --systems td bu --seeds 1111 2222 3333 \
  --train data/train.conllu --dev data/dev.conllu --test data/test.conllu --out runs/example

# Unconstrained BU with automated repair and all three default seeds
python -m pipeline unconstrained --lang en --systems bu \
  --train data/train.conllu --dev data/dev.conllu --test data/test.conllu --out runs/example
```

Use the same post-editing command for PTB with `--lang en`, or for CTB with `--lang zh-hans`, supplying the corresponding CoNLL-U splits. For one-seed UD experiments, pass `--seeds 1111`. Select only `td` or `bu` to train an editor from that system alone.

Run `python -m pipeline --help` for model and training options. Use `--prepare-only` to inspect the recast data without running Stanza. Models run sequentially. To restrict a run to physical GPU 2, set `CUDA_VISIBLE_DEVICES=2` and keep `--device cuda:0`; PyTorch numbers visible GPUs from zero.

Rerunning the same command reuses completed parser stages and resumes interrupted parser training from its saved optimizer state. A completed T5 run is also reused. An already-started, incomplete tree-editor run is preserved and will not be overwritten; archive its editor directory before restarting, or use a new output directory.

## Workflows and outputs

- **Constrained.** Apply PATH pseudo-projectivization where needed and recast dependencies as surface-order constituency trees. Train with static-oracle actions and use dependency constraints during greedy decoding. Recover dependency arcs from completed predictions and reverse PATH encoding where possible.
- **Unconstrained.** Train on the same recast targets and decode with ordinary constituency transition legality. Run the deterministic `fix_illformed` rules before dependency recovery. The experiments call this step “manual fixing.” It runs automatically.
- **Post-editing.** Split the training data in corpus order. Train an auxiliary constrained parser on the first half for each chosen system and seed, select on the original dev split, and decode the second half with beam width four. Pool all completed predictions to train one T5-base tree editor, with equal total weight for each system–seed group. Sources are predicted trees and targets are gold trees with the source POS sequence. Select the editor by mean dev LAS across the full-data parsers' beam-4 predictions, then evaluate their dev and test predictions.

Look in `full/<condition>/<system>/seed_<seed>/` for model weights, run logs, bracketed predictions, recovered CoNLL-U, and UAS/LAS. A summary reports all selected runs, the mean, and sample standard deviation for each system and split. For a single seed, the sample standard deviation is undefined. Constrained beam-4 outputs are under each run's `beam4/` directory. `postedit/auxiliary/` contains first-half parser runs and second-half predictions. Tree-editor datasets, weights, and scores are under `postedit/tree_editor/<systems>__<seeds>/`.

The recovered CoNLL-U replaces basic HEAD and DEPREL and carries over the other input fields. Failed sentence indices are reported and missed sentences remain in the attachment-score denominator.

## Tree post-editing

Tree editing is the default for UD, PTB, and CTB; `--editor-format trees` selects it explicitly. Both sides contain only POS tags and matching opening and closing dependency labels. The lowercase `root` projection is the outer node. There are no words, position tokens, or uppercase `ROOT` wrapper in T5 inputs or targets.

For example, the source is

```text
(root (compound (compound NNP )compound NNP )compound NNP )root
```

and the target is

```text
(root (compound (amod NNP )amod NNP )compound NNP )root
```

Datasets and generated training pairs stay outside Git. Each line of a training JSONL file is one example with these fields:

```json
{"group": "td/seed_1111", "sentence": 1, "source": "(root (compound (compound NNP )compound NNP )compound NNP )root", "target": "(root (compound (amod NNP )amod NNP )compound NNP )root", "pos": ["NNP", "NNP", "NNP"]}
```

`group` identifies the parser and seed. `sentence` is the one-based index in the corresponding gold split; training examples refer to the held-out second half. `source` and `target` are whitespace-delimited tree strings, and `pos` is their shared, ordered POS sequence. The inline example documents the format; the repository contains no corpus files or generated training datasets.

The target uses the gold dependency structure and relations while retaining the predicted tree's POS sequence. Every POS tag is copied exactly once in source order, including repeated tags. The model generates dependency brackets and copies POS tags through an ordered source pointer. Generation and copying scores share a softmax normalizer, following the prediction principle of [CopyNet](https://arxiv.org/abs/1603.06393), adapted to T5 and ordered POS copying. The preserved bibliography key is `gu-EtAl:2016:ACL`.

Decoding enforces matching closing labels, a single lowercase `root`, one direct POS head per dependency projection, and the exact source POS sequence. Words are restored from the original predicted tree in surface order. Relation labels keep their treebank's spelling and case, including CTB labels such as `ADV` and `NMOD`. Editing can change both dependency heads and relations, so evaluation recomputes both UAS and LAS.

Let the original training set have `N` sentences and its held-out second half have `H = ceil(N / 2)`. The pool has `H × number of systems × number of seeds` pairs before failed decodes are excluded. Thus TD plus BU gives approximately `N` pairs with one seed and `3N` with three seeds. For odd `N`, the latter is `3N + 3`. All completed predictions are retained, including those with incorrect heads. Failed predictions have no source tree and are excluded. The prepared metadata reports expected and actual counts; rows are not duplicated to fill gaps.

The default editor uses T5-base for at most 20 epochs, early stopping after three epochs without improved mean dev LAS, batch size 2, eight gradient-accumulation steps, learning rate `5e-5`, and editor seed 1111. Use `--editor-model`, `--editor-epochs`, and `--editor-seed` to override the exposed settings. The editor seed is separate from the parser seeds.

To prepare pairs directly from existing beam outputs, run `python -m pipeline.ud_tree_editor --help` and supply its paths with `--prepare-only`. Despite the module name, it supports UD, PTB, and CTB. Add `--corpus <name>` for the server layout `<beam>/<corpus>/<system>_constrained/seed_<seed>/`; omit it for the repository workflow's layout.

Prepared `train.jsonl`, `dev.jsonl`, and `test.jsonl` files contain the exact source and target strings. `PREPARED.json` records the format, per-run counts, and missing predictions. `STARTED.json` records the training configuration and software versions. `history.json` records loss and dev scores by epoch. `COMPLETE.json` reports the selected epoch and individual and aggregate before/after scores; `final/` contains edited trees and CoNLL-U predictions.

The previous relation-only editor is available explicitly through `--editor-format relations`. Its targets and training filters differ from the tree editor described above.

## Checks

With the patched Stanza checkout and requirements installed, run

```sh
python -m unittest discover -s tests -v
```

The checks cover the UD, PTB, and CTB formats, word restoration, retention of predictions with incorrect heads, pooling across systems and seeds, and T5 copying, gradients, and model saving. The neural check creates a tiny local model and needs no downloaded T5 checkpoint.

## Third-party code

The Stanza patch changes files from Stanza, distributed under the [Apache License 2.0](licenses/Stanza.txt). The bundled CoNLL 2018 evaluator retains its original Mozilla Public License 2.0 notice.
