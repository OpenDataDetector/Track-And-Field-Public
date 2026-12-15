"""Plain paper artifacts from explicitly supplied evaluation or timing reports."""

import argparse
import json
from pathlib import Path

import numpy as np

from figscripts.utils import diffeff
from figscripts.utils.model_names import GRAPH_MF, ROPE_MF
from figscripts.utils.plot_helpers import POLICIES, SELECTIONS, latency_plot, metrics_table, plt
from figscripts.utils.report_data import check_comparable, extract_values, summary, timing_summary


def load_reports(reports, *, histograms=True, reference=False):
    records = [summary.load(path / 'summary.json') for _, _, path in reports]
    check_comparable(records)
    models = []
    data = {'events': records[0]['events'], 'models': models}
    for (family, label, path), record in zip(reports, records, strict=True):
        if histograms:
            bundle = summary.load_bundle(path / 'histograms.pkl')
            if bundle.get('provenance', {}).get('evaluated_event_ids', record['events']) != record['events']:
                raise ValueError('Histogram and summary event cohorts differ')
            values = extract_values(record, bundle)
            if reference and 'baseline_reference' not in data:
                data['baseline_reference'] = dict(
                    family='reference',
                    label='Published Parquet tracks',
                    values=extract_values(record, bundle, sample='reference'),
                )
            del bundle
        else:
            values = {
                selection: {
                    point: {'rates': summary.rates(record, f'proto@{point}', selection=selection)}
                    for point, _ in POLICIES
                }
                for selection in SELECTIONS
            }
        models.append(dict(family=family, label=label, values=values))
    for selection in SELECTIONS:
        for point, _ in POLICIES:
            totals = {m['values'][selection][point]['rates']['efficiency']['total'] for m in models}
            if len(totals) != 1:
                raise ValueError(f'Inconsistent truth denominator: {selection}/{point}')
    return data


def read_latency(path):
    latency = json.loads(path.read_text())
    cohort = None
    for points in latency['highlight'].values():
        for point in points:
            checked = timing_summary(point['event_ids'], point['event_medians_ms'])
            for key in ('median_ms', 'p16_ms', 'p84_ms'):
                if not np.isclose(checked[key], point[key]):
                    raise ValueError(f'Inconsistent timing: {key}')
            ids = sorted(point['event_ids'])
            if cohort is not None and ids != cohort:
                raise ValueError('Inconsistent timing event cohorts')
            cohort = ids
    if not cohort:
        raise ValueError('Empty timing cohort')
    return {'latency': latency, 'events': cohort}


def write_plot(kind, data, output, *, sample):
    if output.suffix.lower() != '.pdf':
        raise ValueError('Plot output must end in .pdf')
    if kind == 'compute':
        fig = latency_plot(data, sample, len(data['events']))
    else:
        models = data['models']
        if kind == 'baseline':
            models = [model for model in models if model['family'] in ('acorn', 'window')]
            models = [*models, data['baseline_reference']]
        series = [
            dict(
                label=model['label'],
                fam=model['family'],
                bins={
                    row: model['values']['physics'][point]['bins']
                    for row, (point, _) in zip(diffeff.ROWS, POLICIES, strict=True)
                },
            )
            for model in models
        ]
        fig = diffeff.render(series, annotation=f"ColliderML {sample}, {len(data['events']):,} events")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['baseline', 'variations', 'compute', 'metrics'])
    parser.add_argument('--acorn-report', type=Path, help='Directory containing summary.json and histograms.pkl')
    parser.add_argument('--edgegeo-report', type=Path)
    parser.add_argument('--flexgeo-report', type=Path)
    parser.add_argument('--maskformer-report', type=Path, help='Optional published-filter MaskFormer baseline report')
    parser.add_argument('--maskformer-label', default='MaskFormer', help='Legend label for the optional baseline')
    parser.add_argument('--latency', type=Path, help='Component timing plot-data.json')
    parser.add_argument('--output', type=Path, required=True, help='Output PDF or bare table .tex file')
    parser.add_argument(
        '--sample', help="Plot label for the evaluated sample, e.g. 'ttbar, PU200' (required for plots)"
    )
    args = parser.parse_args()
    if args.maskformer_report is not None and args.kind != 'baseline':
        parser.error('--maskformer-report is only supported for baseline')
    if args.kind != 'metrics' and not args.sample:
        parser.error('--sample is required for plots')
    if args.kind == 'compute':
        if args.latency is None:
            parser.error('--latency is required for compute')
        data = read_latency(args.latency)
    else:
        reports = [('acorn', 'GNN + FastWalk', args.acorn_report)]
        if args.kind == 'baseline' and args.maskformer_report is not None:
            reports.append(('window', args.maskformer_label, args.maskformer_report))
        if args.kind != 'baseline':
            reports += [('edgegeo', GRAPH_MF, args.edgegeo_report), ('box', ROPE_MF, args.flexgeo_report)]
        if any(path is None for _, _, path in reports):
            parser.error('Supply --acorn-report and, for variations/metrics, --edgegeo-report and --flexgeo-report')
        data = load_reports(reports, histograms=args.kind != 'metrics', reference=args.kind == 'baseline')
    if args.kind == 'metrics':
        if args.output.suffix.lower() != '.tex':
            parser.error('Table output must end in .tex')
        content = metrics_table(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    else:
        write_plot(args.kind, data, args.output, sample=args.sample)
    print(args.output)


if __name__ == '__main__':
    main()
