"""Run the discontinuous dependency parsing pipeline."""
import argparse
import runpy
import sys

COMMANDS = {
    'inputs': 'pipeline.inputs', 'pos': 'pipeline.shared_pos',
    'import-pos': 'pipeline.import_pos', 'bundle': 'pipeline.shared_data',
    'prepare': 'pipeline.discontinuous.prepare', 'train': 'pipeline.discontinuous.train',
    'predict': 'pipeline.discontinuous.predict',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, usage='python -m pipeline COMMAND [options]')
    parser.add_argument('command', choices=COMMANDS)
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        parser.print_help()
        return
    args = parser.parse_args(sys.argv[1:2])
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    runpy.run_module(COMMANDS[args.command], run_name='__main__')


if __name__ == '__main__':
    main()
