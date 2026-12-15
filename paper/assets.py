"""Regenerate every paper figure, table and macro from the committed condensed results (no ACTS, no events).

    python paper/assets.py --out .artifacts/paper                  # all generators
    python paper/assets.py --out .artifacts/paper --only tables    # tables and macros only (about a minute)
    python paper/assets.py --list

Each generator is one `paper/plot.py NAME ...` call. `paper/paper-assets.json` maps the outputs to the manuscript
files in `paper/expected/`; `paper/figscripts/utils/paper_asset_identity.py` compares them.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
RESULTS = 'paper/results'
PATTERN = f'{RESULTS}/pattern-recognition'
FITTING = f'{RESULTS}/track-fitting'
SAMPLE = r'ColliderML $t\bar{t}$, PU200'

# (name, kind, plot.py arguments); "{out}" is the output directory. kind: "tables" (tables and macros, fast)
# or "figures" (PDF/JPG, slower). A generator that writes both is listed under "tables".
GENERATORS = [
    ('track_builders', 'tables', ['track_builders', '{out}']),
    ('pid_efficiency', 'figures', ['pid_efficiency', '{out}/pid_prefit_efficiency.pdf']),
    ('d0_z0_efficiency', 'figures', ['d0_z0_efficiency', '{out}/eff_vs_d0_z0_pu200.pdf']),
    ('calibration_panels', 'figures', ['calibration_panels', '{out}']),
    ('training_history_updates', 'figures', ['training_history', '{out}/training_histories_updates.pdf']),
    (
        'training_history_gpuh',
        'figures',
        ['training_history', '--x-axis', 'gpu-hours', '{out}/training_histories_gpuh.pdf'],
    ),
    ('vanilla_decay_length', 'figures', ['vanilla_decay_length', '{out}/vanilla_decay_length.pdf']),
    ('dataset_comparison', 'figures', ['dataset_comparison', '--output', '{out}/dataset_comparison.pdf']),
    ('hit_fractions', 'tables', ['hit_fractions', '--output', '{out}/macros/hit_fractions.tex']),
    ('compute_headline', 'tables', ['compute_headline', '{out}']),
    ('software_macros', 'tables', ['software_macros', '--output', '{out}/macros/software.tex']),
    (
        'paper_review_assets',
        'tables',
        [
            'paper_review_assets',
            '--snapshot',
            f'{PATTERN}/detailed-pu200.json.zst',
            '--controls',
            f'{PATTERN}/counts.json.zst',
            '--requirements',
            f'{PATTERN}/requirements.yaml',
            '--output',
            '{out}',
        ],
    ),
    ('selection_tables', 'tables', ['selection_tables', '--output-dir', '{out}']),
    ('text_macros', 'tables', ['text_macros', '--output-dir', '{out}']),
    (
        'training_macros',
        'tables',
        [
            'training_macros',
            '--snapshot',
            f'{PATTERN}/counts.json.zst',
            '--requirements',
            f'{PATTERN}/requirements.yaml',
            '--output-dir',
            '{out}',
        ],
    ),
    (
        'filter_comparison',
        'figures',
        [
            'filter_comparison',
            '--graph',
            f'{RESULTS}/hit-filter/graph-calibration.json.zst',
            '--published',
            f'{RESULTS}/hit-filter/published-calibration.json.zst',
            '--output',
            '{out}/hit_filters.pdf',
            '--paper-style',
        ],
    ),
    (
        'kf_paper_assets',
        'tables',
        ['kf_paper_assets', '--inputs', f'{FITTING}/selected-pu200.json.zst', '--output', '{out}'],
    ),
    ('pu200_swap_macros', 'tables', ['pu200_swap_macros', '--output-dir', '{out}']),
    ('highpt_9881', 'tables', ['highpt_9881', '--out', '{out}']),
    ('matching_tolerance', 'tables', ['matching_tolerance', '--out', '{out}']),
    ('gnn_builders_table', 'tables', ['gnn_builders_table', '--out', '{out}']),
    ('frontpage_event', 'figures', ['frontpage_event', '--out', '{out}/fig']),
    ('emulation_gpuh_macros', 'tables', ['emulation_gpuh_macros', '--out', '{out}']),
    (
        'module_map_pt',
        'figures',
        [
            'module_map_plots',
            'pt',
            '--input',
            f'{RESULTS}/module-maps/pt-test9998/summary.json',
            '--output',
            '{out}/module_map_pt.pdf',
            '--sample',
            SAMPLE,
        ],
    ),
    (
        'module_map_pareto',
        'figures',
        [
            'module_map_plots',
            'pareto',
            '--input',
            f'{RESULTS}/module-maps/inputs/pareto_counts.json.zst',
            '--output',
            '{out}/module_map_pareto.pdf',
            '--sample',
            SAMPLE,
        ],
    ),
    ('pu0_ablation_forest', 'figures', ['pu0_ablation_forest', '--out', '{out}']),
    ('pu0_emulations', 'tables', ['pu0_emulations', '--out', '{out}']),
    ('pu0_money', 'figures', ['pu0_money', '--out', '{out}']),
    ('pu0_cluster_shape', 'figures', ['pu0_cluster_shape', '--out', '{out}']),
    ('pu0_differential', 'figures', ['pu0_differential', '--out', '{out}']),
    ('pu0_macros', 'tables', ['pu0_macros', '--out', '{out}']),
    ('pu0_histories', 'tables', ['pu0_histories', '--out', '{out}']),
    ('study_gpuh_macros', 'tables', ['study_gpuh_macros', '--out', '{out}']),
    ('gpu_norm', 'tables', ['gpu_norm', '--output-dir', '{out}']),
    ('appendix_supporting_macros', 'tables', ['appendix_supporting_macros', '--out', '{out}']),
    # Generators that write into $PAPER_OUTPUT (set to the output directory by run()).
    ('config_macros', 'tables', ['config_macros']),
    ('rope_diagram', 'figures', ['rope_diagram']),
]


def environment(out=None):
    env = dict(os.environ)
    if out is not None:
        env['PAPER_OUTPUT'] = str(out)
    env['PYTHONPATH'] = os.pathsep.join(
        filter(None, [str(REPO / 'packages/tracking_core/src'), str(PAPER), env.get('PYTHONPATH')])
    )
    env.setdefault('MPLBACKEND', 'Agg')
    return env


def command(arguments, out):
    return [sys.executable, str(PAPER / 'plot.py'), *[a.replace('{out}', str(out)) for a in arguments]]


def run(name, out, capture=False):
    arguments = {n: a for n, _, a in GENERATORS}[name]
    Path(out).mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        command(arguments, Path(out).resolve()),
        cwd=REPO,
        env=environment(Path(out).resolve()),
        check=True,
        capture_output=capture,
        text=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=REPO / '.artifacts/paper')
    parser.add_argument('--only', choices=['tables', 'figures'])
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    selected = [(n, k) for n, k, _ in GENERATORS if args.only in (None, k)]
    if args.list:
        for name, kind in selected:
            print(f'{kind:7s} {name}')
        return 0
    for name, _ in selected:
        started = time.monotonic()
        run(name, args.out)
        print(f'{name}: {time.monotonic() - started:.1f} s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
