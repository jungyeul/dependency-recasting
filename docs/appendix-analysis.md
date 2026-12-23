# Appendix analyses from saved parsers

The appendix analysis uses saved model predictions and gold reference oracles.
It does not train a model or select another checkpoint. Generate greedy and
beam-4 predictions with the same selected weights and final constraint version;
keep their output directories separate. Re-decode older SWAP or SR-GAP outputs
when their masks differ from the final comparison masks. Previously saved
ML-GAP and set-based greedy evaluations may be retained when their selected
weights, inputs, masks and decoder semantics are unchanged. The reported
analysis independently verifies every completed projection and reproduces all
integer attachment counts; evaluation origin is recorded in the provenance CSV.

## Evaluation definitions

Projective and non-projective sentence subsets are defined from the gold tree.
Every original token in a selected sentence remains in its denominator.
The gold non-projective arc subset contains an arc `h -> d` when a token strictly
between its endpoints is not dominated by `h`. The artificial root dominates all
words. This is the same dominance definition used by `is_projective`, rather
than a crossing-only test over drawn word arcs.

UAS and LAS include punctuation. LAS removes relation subtypes as in the main
scorer. A failed sentence receives zero credit on every selected gold token;
it is never removed from the denominator. The analysis reproduces each report's
integer counts of correct heads and labeled arcs before writing subset scores.

The independent output audit parses the saved indexed hierarchy without sorting
children or fixing structure. It verifies words, supplied POS, canonical order,
coverage, anchors, root labels and dependency validity. It then compares recovered
heads and labels with the saved dependency record. Incomplete searches and invalid
completed projections have separate counts.

## Analysis manifest

Run commands from the repository root. Supply a JSON manifest with `backend`,
`corpora` and `jobs`. The paper has one job for every pairing of the five parser
variants and ten datasets. Each job supplies the following fields; paths are
relative to the current directory or absolute paths in your own workspace.

```json
{
  "id": "en_ewt/swap",
  "corpus": "en_ewt",
  "method": "swap",
  "checkpoint": "work/en_ewt/models/swap/seed_1111/best.pt",
  "cache": "work/en_ewt/swap",
  "resources": "work/en_ewt/resources.json",
  "beam_output": "work/en_ewt/predictions/swap/beam4",
  "greedy_output": "work/en_ewt/predictions/swap/greedy",
  "expected_checkpoint_sha256": "COPY_FROM_THE_BEAM4_RESULT_REPORT",
  "selected_epoch": 1,
  "selection_constraints": "dependency-anchors-swap-v1",
  "constraint_version": "dependency-anchors-swap-v3"
}
```

Copy the actual selected epoch and checkpoint fingerprint from the saved report;
the example epoch is not an experimental setting. Read the checkpoint-selection
mask from the training protocol and the final mask from the prediction report.
The paper's fixed SWAP and SR-GAP checkpoints were selected under earlier masks
and subsequently re-decoded with corrected masks, without retraining or
retrospective selection. Record that distinction explicitly. SWAP v3 certifies
completion at every admitted action; the former bounded v2 checks could retain
inconclusive prefixes. Re-decode both search widths when changing this policy.

For LaTeX rendering, the manifest additionally names `gold_prefix_audit` and
`swap_regression_log`, generated below. A fresh experiment selected under the
final mask has a different selection protocol from the paper's fixed-checkpoint
comparison; do not relabel one as the other.

The training-prefix audit checks fixed-inventory membership, all local constraints,
and the final reference tree along each complete static-oracle replay. Every
remaining suffix supplies a completion witness for its prefix.

## Run the analyses

```sh
python -m pipeline.discontinuous.analysis \
  --manifest work/appendix-manifest.json --output work/appendix-results \
  --stage beam4

python -m pipeline.discontinuous.analysis \
  --manifest work/appendix-manifest.json --output work/appendix-results \
  --stage workload

python -m pipeline.discontinuous.analysis \
  --manifest work/appendix-manifest.json --output work/appendix-results \
  --stage verification

python -m unittest discover -s tests -p test_swap_constraints.py -v \
  > work/appendix-results/swap-regression.log 2>&1

python -m pipeline.discontinuous.analysis \
  --manifest work/appendix-manifest.json --output work/appendix-results \
  --stage greedy

python -m pipeline.discontinuous.appendix \
  --manifest work/appendix-manifest.json --results work/appendix-results \
  --output work/appendix-latex --stage final
```

Set `DISCONTINUOUS_REPO` for the structural tests as in the main README.
The verification stage reproduces the seed-1111 sample of 1,000 PTB training
sentences for each SWAP variant. It reads gold oracle prefixes and learned
inventories without loading a neural model. Point `gold_prefix_audit` at the
resulting `gold-prefix-audit.json` and `swap_regression_log` at the test log.

Workload statistics use all gold test sentences and native static oracles.
They verify the five exact action identities and the equality of lexical-return
counts for single and compound SWAP. Oracle counts describe the reference
derivations, including any actions outside a learned classifier inventory;
they do not measure predicted-tree lengths or elapsed decoding time.
The CSV action-count percentile uses the nearest-rank 95th percentile.

The renderer writes four individual additions and one combined
`appendix-additions.tex`, with no input files or new macros. The combined source
is intended for pasting after the manuscript's appendix command and uses its
existing labels and standard packages. Portable CSVs contain aggregate scores,
workload statistics and checkpoint provenance. Datasets, checkpoints, cached POS
inputs, machine addresses, scheduling records and GPU assignments belong outside
Git.

The completed paper additions and tables are saved in
[results/appendix/appendix-additions.tex](../results/appendix/appendix-additions.tex).
