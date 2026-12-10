# Recasting dependency parsing as constituency parsing

This repository runs canonical top-down (TD) and bottom-up (BU) parsers on dependencies recast as constituency trees. It includes data conversion, parser training, decoding, dependency recovery and evaluation, and T5 DEPREL post-editing with fixed structures. The documented comparison covers nine UD treebanks and PTB. Supply your own CoNLL-U splits and model resources; no datasets or weights are distributed in Git.

## Approach and reproduction

The parser recasts dependency trees as non-binary constituency trees, predicts them
with canonical top-down or bottom-up actions, and recovers dependency arcs. The
constrained and unconstrained variants share data, predicted POS, neural settings
and training conditions. Constrained decoding enforces headedness; unconstrained
outputs can be evaluated raw or after deterministic repair. Optional T5 models
correct relation labels or label only previously unlabeled arcs, keeping structure
fixed. See [Approach](docs/approach.md).

Reproduction has three stages: prepare one shared upstream dataset/POS bundle per
treebank, train the syntactic parsers, then optionally train relation editors from
held-out parser predictions. See [Shared dataset preparation](docs/shared-data.md)
and [Workflow layout](docs/workflows.md). All paths are supplied by the caller.
Git contains method code, settings, commands and synthetic tests; datasets, weights,
predictions, caches and execution records are excluded.

For an existing shared bundle, create a fresh parser workspace without retraining
or rerunning POS:

```sh
python -m pipeline.shared_data attach \
  --bundle shared/nine-u-dependencies --corpus en_ewt \
  --spec runs/en_ewt.json --out runs/en_ewt
python -m pipeline.shared_data attach \
  --bundle shared/penn-treebanks/ptb --corpus en_penn \
  --spec runs/en_penn.json --out runs/en_penn
```

The default parser condition is full transformer fine-tuning, seed 1111 and ten
complete passes. Keep each editor comparison attached to its matching initial
parser predictions, POS settings and decoding/repair condition.

## Direct discontinuous dependency parsing

A separate [direct discontinuous pipeline](docs/discontinuous-dependencies.md)
provides constrained SR-GAP, ML-GAP and set-based parsing on dependency
projections with indexed yields. All three enforce one direct lexical anchor per
projection and preserve non-projective arcs, shared predicted POS and the same
PTB dependency splits. SR-GAP's constraints also enforce head direction and valid
temporary nodes before debinarization. Unconstrained decoding remains available
as a separate condition.
It includes exact conversion/oracle checks and full-split dependency evaluation.
Worked examples and reproduction commands are in the
[SR-GAP notebook](notebooks/constrained_sr_gap.ipynb),
[ML-GAP notebook](notebooks/constrained_ml_gap.ipynb) and
[set-based notebook](notebooks/constrained_set_based.ipynb).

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

For an existing checkout at that revision, apply the patch once and pass `--stanza /path/to/stanza` if it is elsewhere. The pipeline resolves the language's Stanza vector and character models and uses Stanza's POS tagger by default. Use `--resources` for a different model cache, `--pretrain` for a local Stanza embedding file, and `--gold-pos` to keep the input tags. The default transformer is BERT large cased for English, BERT base Chinese for Simplified Chinese, and XLM-R base for other languages. Full transformer fine-tuning is enabled by default, with transformer learning rate `2e-5`. Override the encoder with `--bert-model`. The language code follows Stanza, for example `en` or `zh-hans`.

The verified experiment environment used Python 3.10.12, PyTorch 2.14.1+cu130, Transformers 4.57.6, and the patched Stanza 1.14.0 checkout above. The code declares compatible minimum requirements in `requirements.txt`; use these recorded versions when matching the experiment environment. The pretrained model snapshots were:

| Role | Hugging Face model | Revision |
| --- | --- | --- |
| Nine UD parser encoders and newly trained POS encoders | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| PTB parser encoder | `google-bert/bert-large-cased` | `06fa25dc1b6e034e91607fd67c247051ccaeff65` |
| PTB frozen POS encoder | `google/electra-large-discriminator` | `c13c3df7efadc2162f42588bd28eb4e187d602a5` |
| UA labeler | `t5-base` | `a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1` |

Download these revisions with `huggingface_hub.snapshot_download(repo_id=..., revision=...)` and pass the returned local directories to `--bert-model` or `--model`. This also supports offline runs without depending on a model-name alias in the cache. PTB reuses the frozen POS checkpoint and predictions from the shared Penn POS experiment through `--shared-pos-cache`; its POS encoder is independent of its parser encoder.

## Prepare the data

If shared folders are already prepared, use `pipeline.shared_data attach` above.
The following steps build a fresh POS-first workspace from supplied source splits.
After its POS stage, `pipeline.shared_data export` packages it for reuse;
see the [shared-data guide](docs/shared-data.md) for both UD and PTB commands.

Provide the original train, development, and test splits as UTF-8, ten-column CoNLL-U files. Keep their sentence order and supplied word boundaries. Parsing uses integer-ID basic dependency words; multiword-token and empty-node rows are not parser tokens. Each sentence must have contiguous word IDs, valid basic HEAD/DEPREL annotations, and exactly one root. PTB likewise enters this pipeline as dependency CoNLL-U. Obtaining the licensed corpora is separate from this repository.

The preparation command below validates the trees, applies PATH pseudo-projectivization where necessary, and recasts each dependency tree as a surface-order constituency tree with one POS-tagged lexical head per projection. It uses XPOS, falling back to UPOS and then `X` if the tag is missing. It preserves duplicate sentences and does not shuffle, filter by length, or merge the supplied splits.

```sh
python -m pipeline.wordpos --stage prepare --spec runs/en_ewt.json \
  --dataset en_ewt --lang en --train data/train.conllu \
  --dev data/dev.conllu --test data/test.conllu --out runs/en_ewt \
  --bert-model /path/to/xlm-roberta-base-snapshot \
  --pretrain /path/to/stanza_resources/en/pretrain/conll17.pt \
  --charlm-forward /path/to/stanza_resources/en/forward_charlm/1billion.pt \
  --charlm-backward /path/to/stanza_resources/en/backward_charlm/1billion.pt
```

This writes the shared specification `runs/en_ewt.json` and `runs/en_ewt/gold_data/{train,dev,test}.mrg`, the corresponding `*.projective.conllu` files, dependency constraints, and preparation counts/checksums. The POS stage then produces one frozen checkpoint and cached predictions, and `data/{train,dev,test}.mrg` contains the predicted-POS inputs shared by every parser condition. Preparation code, settings, and commands are versioned; corpus files, generated splits/pairs, caches, and weights are ignored by Git.

Repeat preparation with the appropriate dataset identifier, language code, split paths, and pretrained resources. The current comparison uses the following Stanza resource packages; a dash means to omit both character-model arguments. Forward and backward models use their respective resource directories.

| Dataset | Language | Pretrain package | Forward/backward character package |
| --- | --- | --- | --- |
| `grc_perseus` | `grc` | `conll17` | — |
| `en_ewt` | `en` | `conll17` | `1billion` |
| `fi_tdt` | `fi` | `conll17` | `conll17` |
| `fr_gsd` | `fr` | `conll17` | `newswiki` |
| `he_htb` | `he` | `conll17` | `oscar` |
| `ru_gsd` | `ru` | `conll17` | `newswiki` |
| `ta_ttb` | `ta` | `fasttextwiki` | — |
| `ug_udt` | `ug` | `conll17` | — |
| `wo_wtb` | `wo` | `fasttextwiki` | — |
| `en_penn` | `en` | `conll17` | `1billion` |

For PTB, replace the encoder with the pinned BERT-large-cased snapshot and add `--shared-pos-cache /path/to/completed/penn-pos-cache`. The active comparison contains these nine UD treebanks and PTB; CTB support belongs to earlier experiments.

## POS-first fine-tuned parsing

For new controlled runs, train a separate Stanza POS tagger first. Its selected checkpoint retags train, dev and test from words only; training-set retagging is in-sample. BU and TD share that frozen tagger and the exact cached tagged trees. SHIFT carries the supplied `(word, predicted POS)` preterminal. The parser action inventory contains phrase/dependency labels and ROOT, with no POS-prediction actions. Unknown supplied tags retain their labels and use the unknown tag embedding.

To reuse a POS tagger from another syntactic representation of the same corpus, add `--shared-pos-cache /path/to/completed/cache` during preparation. The POS stage verifies the train/dev/test words and gold POS labels against that cache before importing its frozen predictions and checkpoint. It accounts for PTB round-bracket notation and escaped labels, preserves the recasting word sequence, and records the source cache checksum. No second POS model is trained. The parser encoder is configured independently of the POS encoder.

The POS stage uses seed 1111, at most 50,000 updates, evaluation every 100 updates, and checkpoint selection by development XPOS accuracy. After 3,000 updates without improvement, it switches from Adam to AMSGrad; another 3,000 updates without improvement stops training. Its transformer features are frozen. Gold targets use the recast preterminal inventory, including the existing UPOS fallback for treebanks without XPOS.

The fresh parser comparison uses seed 1111 and ten complete passes per system, including duplicate training sentences. Both parsers independently fine-tune the same pretrained encoder. Parser learning rate is `0.001`, transformer learning rate is `0.00002`, batch size is four, hidden size is 256, and dynamic-oracle sampling and multistage training are disabled. Development bracket F1 selects the parser checkpoint. Use XLM-R base for the UD comparison and BERT-large-cased for PTB; supply the corresponding cached transformer directory to reproduce an exact model revision.

```sh
python -m pipeline.wordpos --stage pos --spec runs/en_ewt.json --stanza /path/to/stanza
python -m pipeline.wordpos --stage bu --spec runs/en_ewt.json --stanza /path/to/stanza
python -m pipeline.wordpos --stage td --spec runs/en_ewt.json --stanza /path/to/stanza
```

`--stage all` runs the POS stage followed by BU and TD. The parser refuses smoke-test taggers, checks the shared cache hashes, and records a finite nonzero transformer-gradient check during actual training. The tagged-Shift models require fresh parser training; checkpoints from the earlier bare-word/POS-action experiments remain a separate condition.

## Run an aligned parser comparison

Prepare and train POS once with the commands above, then use exactly the same specification for both conditions:

```sh
python -m pipeline constrained --spec runs/en_ewt.json --systems td bu
python -m pipeline unconstrained --spec runs/en_ewt.json --systems td bu
```

For a single traversal, pass `--systems td` or `--systems bu`. The equivalent lower-level command is `python -m pipeline.wordpos --spec runs/en_ewt.json --condition unconstrained --stage bu`. Parser seeds default to 1111; pass `--seeds 1111 2222 3333` only for an explicitly requested three-seed comparison. All parser seeds and both conditions reuse the same frozen POS tagger and tagged train/dev/test files. Each SHIFT preserves its supplied word and predicted POS preterminal; no parsing action predicts POS.

Both conditions use the specification's identical encoder, word vectors, character models, model dimensions, full transformer fine-tuning, learning rates, training and evaluation batches, static gold actions, teacher forcing, duplicate-sentence policy, seed, and complete-pass budget. The pinned Stanza version supplies the same optimizer, scheduler and dropout defaults. The standard setting is ten complete passes, training batch size four and evaluation batch size sixteen. The selected checkpoint maximizes development bracket F1. Test data do not select checkpoints.

For a given traversal, the canonical action classes and static oracle are shared. Constrained decoding adds dependency head constraints; unconstrained decoding uses ordinary constituency transition legality. Both use greedy decoding with the same predicted-POS inputs and export settings. They share dependency recovery's PATH reversal and the official CoNLL-2018 UAS/LAS scorer, include punctuation, and count every failed sentence in the same full-split denominator. Unconstrained trees receive the original `fix_illformed` repair before dependency recovery; it establishes exactly one direct POS-tagged head per constituent. The original repair rules are retained, and raw outputs and repaired outputs are saved separately.

With `--spec`, per-run data and model overrides are rejected: change the one shared specification if a controlled setting changes. The two conditions have separate checkpoint, log and prediction directories under `<spec.out>/constrained/` and `<spec.out>/unconstrained/`. Their completion records contain the same specification and POS-input checksums. Previously trained baselines using another POS setup or training protocol need fresh training for this comparison.

Set `CORENLP_HOME` as in Setup, or pass `--corenlp` to the top-level command. Use `--stanza` for the external patched checkout and `--device cpu` for a small CPU diagnostic. The default device is `cuda:0`; physical GPU selection belongs in the execution environment. Rerunning a condition reuses its completed stages or compatible saved training state. Separate per-model locks permit the conditions and traversals to run in parallel without writing to the same checkpoint.

The existing held-out post-editing workflow accepts raw CoNLL-U inputs:

```sh
python -m pipeline postedit --lang en --systems td bu --seeds 1111 \
  --train data/train.conllu --dev data/dev.conllu --test data/test.conllu --out runs/editor
```

That historical workflow has its own half-split preparation and tagging settings. It is separate from the matched full-data parser comparison above. Raw-data constrained/unconstrained invocation is reserved for explicitly selected `--gold-pos` diagnostics; ordinary comparisons require the shared specification. For post-editing, choose UPOS for UD and XPOS for PTB/CTB with `--editor-pos`.

## Workflows and outputs

- **Constrained.** Apply PATH pseudo-projectivization where needed and recast dependencies as surface-order constituency trees. Train with static-oracle actions and use dependency constraints during greedy decoding. Recover dependency arcs from completed predictions and reverse PATH encoding where possible.
- **Unconstrained.** Train on the same recast targets and decode with ordinary constituency transition legality. Run the original deterministic `fix_illformed` rules before dependency recovery. The experiments call this step “manual fixing.” It runs automatically.
- **Post-editing.** Split the training data in corpus order. Train an auxiliary constrained parser on the first half for each chosen system and seed, select on the original dev split, and decode the second half with beam width four. Pool all completed predictions to train one T5-base tree editor, with equal total weight for each system–seed group. Sources are predicted trees. Targets keep the source structure and POS sequence and replace DEPREL labels only on correct-head arcs; wrong-head arcs retain their source labels. Select the editor by mean dev LAS across the full-data parsers' beam-4 predictions, then evaluate their dev and test predictions.

Matched parser runs are stored in `<spec.out>/<condition>/<system>/seed_<seed>/`, with model weights, run logs, raw bracketed predictions, repaired trees, recovered CoNLL-U, and UAS/LAS. The historical post-editing workflow retains its `full/<condition>/<system>/seed_<seed>/` layout. A summary reports all selected runs, the mean, and sample standard deviation for each system and split. For a single seed, the sample standard deviation is undefined. Constrained beam-4 outputs are under each run's `beam4/` directory. `postedit/auxiliary/` contains first-half parser runs and second-half predictions. Tree-editor datasets, weights, and scores are under `postedit/tree_editor/<systems>__<seeds>/`.

The recovered CoNLL-U replaces basic HEAD and DEPREL and carries over the other input fields. Failed sentence indices are reported and missed sentences remain in the attachment-score denominator.

Beam-4 test decoding reuses the selected model and cached predicted POS inputs; it does not retrain either component. With the patched Stanza installation from Setup, run, for example:

```sh
python -m pipeline.beam --condition constrained --pretagged \
  --checkpoint runs/en_ewt/constrained/bu/seed_1111/models/best.pt \
  --prepared runs/en_ewt/data \
  --output runs/en_ewt/constrained/bu/seed_1111/beam4 \
  --splits test --gold-files data/test.conllu -- \
  --lang en --shorthand en_recast_bu --transition_scheme CANONICAL_BOTTOM_UP \
  --seed 1111 --device cuda:0 --eval_batch_size 16 --no_retag \
  --wordvec_pretrain_file /path/to/stanza_resources/en/pretrain/conll17.pt \
  --charlm_forward_file /path/to/stanza_resources/en/forward_charlm/1billion.pt \
  --charlm_backward_file /path/to/stanza_resources/en/backward_charlm/1billion.pt
```

Use `CANONICAL_TOP_DOWN` and the `td` model/output directories for TD. For unconstrained parsing, change `--condition` and both model/output directories to `unconstrained`. Use the same resources declared in the shared specification. Beam outputs retain the original, unrepaired trees as `test.pred.mrg`; unconstrained dependency metrics from this decoding command apply the original fixing rules. The commands below obtain both unrepaired and repaired scores from those same trees.

To score saved unconstrained trees before and after repair, use the same raw predictions for both commands:

```sh
python -m pipeline.evaluate --mode unconstrained-raw --split test \
  --gold data/test.conllu \
  --predictions runs/en_ewt/unconstrained/bu/seed_1111/beam4/test.pred.mrg \
  --output runs/en_ewt/unconstrained/bu/seed_1111/beam4_raw
python -m pipeline.evaluate --mode unconstrained-fixed --split test \
  --gold data/test.conllu \
  --predictions runs/en_ewt/unconstrained/bu/seed_1111/beam4/test.pred.mrg \
  --output runs/en_ewt/unconstrained/bu/seed_1111/beam4_fixed
```

Raw evaluation applies strict dependency-tree validation and no repair. Malformed trees are discarded from recovered outputs, and every token in a discarded or failed sentence contributes zero correct attachments in the full test denominator. The fixed condition applies the original deterministic `fix_illformed` function before recovery. Both include punctuation. Use `--mode constrained` for strict evaluation of constrained outputs without repair; an invalid completed constrained tree raises an error. These are initial parser scores and do not apply T5, selectors, or edit penalties.

## DEPREL post-editing

The paired-bracket label editor is the default for UD, PTB, and CTB; `--editor-format trees` selects it explicitly. Use UPOS for UD and XPOS for PTB/CTB. Both sides contain only POS tags and matching opening and closing dependency labels. The lowercase `root` projection is the outer node. There are no words, position tokens, or uppercase `ROOT` wrapper in T5 inputs or targets.

For example, the source is

```text
(root (compound (compound PROPN )compound PROPN )compound PROPN )root
```

and the target is

```text
(root (compound (amod PROPN )amod PROPN )compound PROPN )root
```

Datasets and generated training pairs stay outside Git. Each line of a training JSONL file is one example with these fields:

```json
{"group": "td/seed_1111", "sentence": 1, "source": "(root (compound (compound PROPN )compound PROPN )compound PROPN )root", "target": "(root (compound (amod PROPN )amod PROPN )compound PROPN )root", "pos": ["PROPN", "PROPN", "PROPN"]}
```

`group` identifies the parser and seed. `sentence` is the one-based index in the corresponding gold split; training examples refer to the held-out second half. `source` and `target` are whitespace-delimited tree strings, and `pos` is their shared, ordered POS sequence. The inline example documents the format; the repository contains no corpus files or generated training datasets.

The target retains the source's bracketing, child order, POS sequence, and dependency heads. A correct-head arc receives its gold DEPREL; an incorrect-head arc keeps its source label. The source root and PATH markers are fixed. All completed prediction pairs are kept. Every POS tag is copied exactly once in source order, including repeated tags. The model generates dependency brackets and copies POS tags through an ordered source pointer. Generation and copying scores share a softmax normalizer, following the prediction principle of [CopyNet](https://arxiv.org/abs/1603.06393), adapted to T5 and ordered POS copying. The preserved bibliography key is `gu-EtAl:2016:ACL`.

Decoding fixes the positions of all opening brackets, POS tags, and closing brackets. At each opening, only the DEPREL can change; the closing label must match it. The single lowercase `root` and any PATH markers stay fixed, so deprojectivization cannot change heads. Words are restored from the original predicted tree in surface order. Relation labels keep their treebank's spelling and case, including CTB labels such as `ADV` and `NMOD`. Evaluation checks that every dependency head is unchanged and that UAS equals its initial value. Only LAS can change.

Let the original training set have `N` sentences and its held-out second half have `H = ceil(N / 2)`. The pool has `H × number of systems × number of seeds` pairs before failed decodes are excluded. Thus TD plus BU gives approximately `N` pairs with one seed and `3N` with three seeds. For odd `N`, the latter is `3N + 3`. All completed predictions are retained, including those with incorrect heads. Failed predictions have no source tree and are excluded. The prepared metadata reports expected and actual counts; rows are not duplicated to fill gaps.

UPOS is predicted by the existing Stanza POS tagger from sentence words only. The target copies those predicted tags; gold dev/test POS annotations are not supplied to T5. UPOS caches are saved under the editor's `upos/` directory. PTB/CTB keep the XPOS tags in their predicted trees. Label inventories come from training trees and source predictions, never gold dev/test targets.

The default editor uses T5-base for at most 20 epochs, early stopping after three epochs without improved mean dev LAS, batch size 2, eight gradient-accumulation steps, learning rate `5e-5`, and editor seed 1111. Use `--editor-model`, `--editor-epochs`, and `--editor-seed` to override the exposed settings. The editor seed is separate from the parser seeds.

To prepare pairs directly from existing beam outputs, run `python -m pipeline.ud_tree_editor --help` and supply its paths with `--prepare-only`. For UD, pass `--pos upos --lang <language>`; for PTB/CTB, use `--pos xpos`. Despite the module name, it supports UD, PTB, and CTB. Add `--corpus <name>` for the server layout `<beam>/<corpus>/<system>_constrained/seed_<seed>/`; omit it for the repository workflow's layout.

Prepared `train.jsonl`, `dev.jsonl`, and `test.jsonl` files contain the exact source and target strings. `PREPARED.json` records the format, per-run counts, and missing predictions. `STARTED.json` records the training configuration and software versions. `history.json` records loss and dev scores by epoch. `COMPLETE.json` reports the selected epoch and individual and aggregate before/after scores; `final/` contains edited trees and CoNLL-U predictions.

The previous query/KEEP editor is available explicitly through `--editor-format relations`. Its targets and training filters differ from the tree editor described above.

## Original/new T5, penalties and selectors

The original editor keeps every source/target occurrence. The new editor keeps
each exact identity pair once while retaining every nonidentity occurrence. Generic
UD training retains equal total weight per language. Edit penalties adjust frozen
T5 decoding scores; KEEP/REPLACE selectors learn to accept or reject its proposals.
They all preserve brackets, POS and dependency heads. PTB has its own XPOS/UPOS
experiments, without a generic PTB model. The original/new editor and all alternative
commands are in [Constrained editor variants](docs/constrained-editors.md).

## Unconstrained UA labeler

The UA labeler uses the same POS-only paired-bracket format and T5-base settings as the relation editor. It can replace only a source `UA` label. Every other relation, every bracket, every word and POS position, the root, and PATH markers are fixed. UD uses predicted UPOS in the encoder; PTB uses XPOS. Original parser POS tags are restored in saved output trees. No words or position-ID tokens enter T5. The active comparison covers the nine UD treebanks and PTB.

```text
source: (root (UA NOUN )UA VERB (dep NOUN )dep )root
target: (root (nsubj NOUN )nsubj VERB (dep NOUN )dep )root
```

The known `dep` label remains unchanged even if another gold label would be preferable. Only UA opening/closing positions receive training loss. Sentences without UA receive an exact copy and do not update the UA model. Supervised UA slots use their dependent token's gold DEPREL even when the predicted head is wrong. Root-incompatible training rows are counted and excluded from optimizer updates. Evaluation retains all available predictions and checks unchanged dependency heads, UAS, existing labels, words, and POS. Failed parser sentences retain the full-split scoring denominator.

Wait for a dataset's full-data unconstrained BU and TD models to finish. Split its training sentences in their original order. Train fresh seed-1111 BU and TD models on the first half for ten complete passes, and obtain beam-4 predictions on the second half. Both half parsers reuse the same frozen full-data POS checkpoint and cached tags. Thus the second half is held out from syntactic-parser training; upstream POS supervision is reused. Apply the unchanged original fixing rules, pool the two held-out prediction groups, and train one dataset-specific UA model. With one seed the pool contains `2 * ceil(N/2)` available pairs before failed predictions; only root-compatible UA-bearing rows update T5. Full-model beam-4 development/test predictions supply model selection and final evaluation. Compare UA labeling against these same repaired beam-4 baselines.

```sh
for ua_stage in prepare aux-bu aux-td full-bu full-td editor-prepare editor; do
  python -m pipeline.ua_pipeline --spec runs/en_ewt.json --output runs/ua/en_ewt \
    --stanza /path/to/patched/stanza --resources /path/to/stanza_resources \
    --model /path/to/t5-base-snapshot --stage "$ua_stage" || break
done
```

`prepare` writes the ordered first/second-half dependency splits and matching gold and frozen predicted-POS trees. `aux-bu` and `aux-td` train on the first half and decode the second half. `full-bu` and `full-td` reuse the completed full-data models to decode development/test; they do not retrain them. `editor-prepare` creates `editor-manifest.json`, `editor/{train,dev,test}.jsonl`, and the filtered UA training pairs. Inspect these files before the final `editor` command if desired. The UA source/target example above is synthetic; actual pairs are generated locally from predictions and gold annotations. For UD, the editor reuses matching cached predicted UPOS when supplied through `--old-upos`, or obtains them from Stanza's pretrained default POS package using words only. These UPOS predictions are shared by BU/TD. PTB keeps its supplied predicted XPOS.

The editor uses seed 1111, at most 20 epochs, patience three, batch size two, eight accumulation steps, and learning rate `5e-5`. The earliest highest mean development LAS across BU/TD selects the model. Data manifests record actual counts, UA slots and exclusions. A zero-supervision dataset receives an explicit `NO_UA_SUPERVISION.json` record. An interrupted editor is preserved rather than overwritten. Parser training resumes from compatible saved state.

For a generic UA labeler, save the following JSON list as `nine-ud-ua-manifests.json` after preparing the nine datasets:

```json
[
  "runs/ua/grc_perseus/editor-manifest.json",
  "runs/ua/en_ewt/editor-manifest.json",
  "runs/ua/fi_tdt/editor-manifest.json",
  "runs/ua/fr_gsd/editor-manifest.json",
  "runs/ua/he_htb/editor-manifest.json",
  "runs/ua/ru_gsd/editor-manifest.json",
  "runs/ua/ta_ttb/editor-manifest.json",
  "runs/ua/ug_udt/editor-manifest.json",
  "runs/ua/wo_wtb/editor-manifest.json"
]
```

Then run:

```sh
python -m pipeline.ua_editor --generic nine-ud-ua-manifests.json \
  --output runs/ua/generic_upos/editor --model /path/to/t5-base-snapshot
```

This pools the same nine UPOS datasets with equal loss weight per language and equal weight across its available parser groups. Selection uses equally weighted mean development LAS across languages and BU/TD. Generic training can begin as soon as all nine datasets are prepared; it does not require completed dataset-specific T5 models. PTB is kept separate. Generic training inputs are saved as `train.jsonl`; corpora and generated datasets stay outside Git.

## Generic UD editor

Prepare the language-specific UPOS datasets first. A manifest lists their editor directories; the nine-treebank experiment uses English EWT, Finnish TDT, Ancient Greek Perseus, French GSD, Hebrew HTB, Russian GSD, Tamil TTB, Uyghur UDT, and Wolof WTB.

```json
{
  "datasets": [
    {"corpus": "en_ewt", "editor": "runs/en_ewt/postedit/tree_editor/td_bu__1111"},
    {"corpus": "fi_tdt", "editor": "runs/fi_tdt/postedit/tree_editor/td_bu__1111"},
    {"corpus": "grc_perseus", "editor": "runs/grc_perseus/postedit/tree_editor/td_bu__1111"},
    {"corpus": "fr_gsd", "editor": "runs/fr_gsd/postedit/tree_editor/td_bu__1111"},
    {"corpus": "he_htb", "editor": "runs/he_htb/postedit/tree_editor/td_bu__1111"},
    {"corpus": "ru_gsd", "editor": "runs/ru_gsd/postedit/tree_editor/td_bu__1111"},
    {"corpus": "ta_ttb", "editor": "runs/ta_ttb/postedit/tree_editor/td_bu__1111"},
    {"corpus": "ug_udt", "editor": "runs/ug_udt/postedit/tree_editor/td_bu__1111"},
    {"corpus": "wo_wtb", "editor": "runs/wo_wtb/postedit/tree_editor/td_bu__1111"}
  ]
}
```

Save the manifest locally, for example as `ud-editors.json`, then run

```sh
python -m pipeline.generic_tree_editor \
  --datasets ud-editors.json --output runs/generic_upos/editor \
  --systems td bu --seeds 1111 --device cuda:0
```

The generic editor merges all training pairs into one `train.jsonl` and uses equal loss weight per language and parser group. It receives the same UPOS and dependency-bracket inputs as the individual editors, with no language ID added to the model input. It uses one shared T5-base model and selects an epoch by equally weighted mean dev LAS across treebanks and parsers. Dev and test data retain their original splits.

The generic `COMPLETE.json` reports each treebank and macro averages. `comparison.json` and `comparison.tsv` compare initial, language-specific, and generic test LAS on the same parser predictions. UAS stays fixed. Missing language-specific results are marked pending. Refresh the comparison after those editors finish with

```sh
python -m pipeline.generic_tree_editor --datasets ud-editors.json \
  --output runs/generic_upos/editor --compare-only
```

Use `--prepare-only` to inspect the merged UPOS pairs before training. Dataset files, generated pairs, and weights stay outside Git.

## Checks

With the patched Stanza checkout and requirements installed, run

```sh
python -m unittest discover -s tests -v
```

The checks cover shared parser commands and scoring denominators, supplied-POS SHIFT in both traversals, the original one-head repair, and matched neural losses, gradients and first optimizer updates with and without dependency masks. They also cover UD/Penn POS handling, fixed bracketing, unchanged heads including PATH recovery, word restoration, retention of wrong-head predictions, pooling, training-only vocabularies, and T5 copying, gradients, and model saving. The neural check creates a tiny local model and needs no downloaded T5 checkpoint. Shared-data checks cover alignment, masking, immutable gold files, reusable POS inputs, and artifact hashes; editor checks cover identity-once weighting and penalty/selector invariants.

## Third-party code

The Stanza patch changes files from Stanza, distributed under the [Apache License 2.0](licenses/Stanza.txt). The bundled CoNLL 2018 evaluator retains its original Mozilla Public License 2.0 notice.
