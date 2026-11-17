# Recasting dependency parsing as constituency parsing

This repository runs canonical top-down (TD) and bottom-up (BU) parsers on dependencies recast as constituency trees. It includes data conversion, parser training, decoding, dependency recovery and evaluation, and T5 post-editing. Supply your own CoNLL-U splits and model resources.

## Setup

Use Python 3.11 or newer, Git, Java, and a [Stanford CoreNLP distribution](https://stanfordnlp.github.io/CoreNLP/download.html). CoreNLP 4.5.10 is suitable. For CUDA, use a PyTorch build compatible with your GPU. The default device is `cuda:0`. Pass `--device cpu` for a small CPU run.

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

# Post-editor trained on pooled TD and BU predictions from two seeds
python -m pipeline postedit --lang en --systems td bu --seeds 1111 2222 \
  --train data/train.conllu --dev data/dev.conllu --test data/test.conllu --out runs/example

# Unconstrained BU with automated repair and all three default seeds
python -m pipeline unconstrained --lang en --systems bu \
  --train data/train.conllu --dev data/dev.conllu --test data/test.conllu --out runs/example
```

Run `python -m pipeline --help` for model and training options. Use `--prepare-only` to inspect the recast data without running Stanza. For a GPU other than the first visible one, pass its PyTorch index with `--device`. Models run sequentially. Rerunning the same command reuses completed parser stages and resumes interrupted parser training from the latest saved optimizer checkpoint. An interrupted T5 training stage restarts from the base model.

## Workflows and outputs

- **Constrained.** Apply PATH pseudo-projectivization where needed and recast dependencies as surface-order constituency trees. Train with static-oracle actions and use dependency constraints during greedy decoding. Recover dependency arcs from completed predictions and reverse PATH encoding where possible.
- **Unconstrained.** Train on the same recast targets and decode with ordinary constituency transition legality. Run the deterministic `fix_illformed` rules before dependency recovery. The experiments call this step “manual fixing.” It runs automatically.
- **Post-editing.** Split the training data in corpus order. Train an auxiliary constrained parser on the first half for each chosen system and seed, select on the original dev split, and decode the second half with beam width four. Pool the held-out predictions to train one T5-base editor. Give each system–seed group equal total weight. Train on KEEP and replacement labels for non-root arcs with matching predicted and reference heads. The editor preserves all predicted heads. Select it by mean LAS on the full-data parsers' beam-4 dev predictions, then report its effect on their dev and test predictions. Use `--editor-model` to point to a local T5 checkpoint or select a different T5 initialization.

Look in `full/<condition>/<system>/seed_<seed>/` for model weights, run logs, bracketed predictions, recovered CoNLL-U, and UAS/LAS. A summary reports all selected runs, the mean, and sample standard deviation for each system and split. For a single seed, the sample standard deviation is undefined. Constrained beam-4 outputs are under each run's `beam4/` directory. `postedit/` contains auxiliary runs and the editor's weights, predictions, and before/after scores for each selection. The recovered CoNLL-U replaces only basic HEAD and DEPREL and carries over the other input fields. Decoding reports failed sentence indices and includes missed sentences in the attachment-score denominator.

## Third-party code

The Stanza patch changes files from Stanza, distributed under the [Apache License 2.0](licenses/Stanza.txt). The bundled CoNLL 2018 evaluator retains its original Mozilla Public License 2.0 notice.
