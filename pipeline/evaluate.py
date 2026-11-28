"""Score saved constituency predictions before or after dependency repair."""
import argparse
from pathlib import Path

from .common import write_json
from .constraints import recover_without_fixing
from .data import evaluate_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--mode', choices=['constrained', 'unconstrained-raw', 'unconstrained-fixed'], required=True)
    args = parser.parse_args()
    fixed = args.mode == 'unconstrained-fixed'
    result = evaluate_predictions(args.gold, args.predictions, args.output, args.split,
                                  None if fixed else recover_without_fixing,
                                  allow_incomplete=True,
                                  discard_malformed=args.mode == 'unconstrained-raw')
    write_json(args.output / (args.split + '.evaluation.json'),
               dict(mode=args.mode, predictions=str(args.predictions), gold=str(args.gold),
                    repair='original deterministic fix_illformed' if fixed else 'none',
                    failed_sentence_scoring='zero correct attachments; full gold split denominator',
                    metrics=result))
    print(f"{args.mode}: UAS {result['uas']:.6f}; LAS {result['las']:.6f}; "
          f"completed {result['completed_sentences']}/{result['sentences']}")


if __name__ == '__main__':
    main()
