# Workflow layout

All paths are configurable. One possible layout separates reusable upstream inputs
from parser/editor workspaces:

```text
shared/
  nine-u-dependencies/              reusable UD references, predicted POS and assets
  penn-treebanks/ptb/               reusable PTB references, predicted POS and assets
runs/
  CORPUS.json                      shared parser specification
  CORPUS/
    gold_data/                     recast reference supervision
    pos/                           one frozen tagger and cached predictions
    data/                          recast inputs with predicted POS
    constrained/{bu,td}/seed_1111/
    unconstrained/{bu,td}/seed_1111/
  ua/CORPUS/                       half-parser predictions and UA-labeling workflow
  editors/CORPUS/                  optional relation editor and alternatives
```

The shared bundle is prepared once. `pipeline.shared_data attach` creates the
parser specification and cached inputs in a fresh workspace without training POS.
Both parser conditions consume that same specification. The ordinary budget is
seed 1111 and ten complete passes; extra seeds must be selected explicitly.

Each parser run writes `models/best.pt`, complete training settings, predictions,
recovered CoNLL-U and attachment scores. Beam decoding adds `beam4/`. For an
unconstrained comparison, evaluate its same raw trees under both
`unconstrained-raw` and `unconstrained-fixed`; malformed sentences count as zero
attachments in the raw condition's full-split denominator. These are distinct
conditions, not different parser checkpoints.

The post-editing workspace preserves ordered first/second-half splits, beam-4
held-out predictions, cached editor POS and preparation manifests. The UA workflow
uses `auxiliary/` for half-parser artifacts and `editor/` for pairs and T5 outputs.
Language-specific and generic relation editors have separate directories, as do
original/new training data, penalty comparisons and selector models. Keep each
score with its parser, traversal, seed, POS view, beam width and repair/editor
condition. Keep dev/test splits unchanged across these comparisons.

A completed editor writes preparation counts, its configuration, history, selected
checkpoint/epoch and final development/test predictions. Penalties/selectors write
selected development settings and before/after scores. See
[Constrained editor variants](constrained-editors.md) and the README's UA-labeler
section for their commands. These artifacts are generated locally and ignored by
Git. A fresh reproduction run needs its own trained checkpoints; none are bundled
with the repository.

Stanza is an external checkout at the revision in Setup. If a parser checkpoint is
moved with an identical copy of its original encoder/tokenizer snapshot, supply
`pipeline.beam --bert-model /new/snapshot/path`. The path is relocated in memory;
trained weights and parser structure are unchanged. Supply the matching vector and
character resources through the existing native flags. Use a new output directory
for each reproduction condition.
