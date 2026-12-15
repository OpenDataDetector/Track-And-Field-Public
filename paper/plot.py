"""Run a paper figure/table generator or export report counts."""

import argparse
import runpy
import sys
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    figures = sorted(p.stem for p in (directory / 'figscripts/figures').glob('*.py') if p.stem != '__init__')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generator', choices=[*figures, 'export_reports'])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.path.insert(0, str(directory.parents[0] / 'packages/tracking_core/src'))
    module = (
        'figscripts.utils.report_snapshot'
        if args.generator == 'export_reports'
        else f'figscripts.figures.{args.generator}'
    )
    sys.argv = [f'{parser.prog} {args.generator}', *args.arguments]
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
