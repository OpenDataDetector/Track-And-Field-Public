"""Regenerate the selected KF figure, two bare tables and numerical macros."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figscripts.figures.kf_paper_draft import COLORS, curve, render
from figscripts.utils import style
from figscripts.utils.kf_paper import INPUT, MODEL_NAMES, MODEL_TAGS, PARAMETERS, WINDOWS, load_inputs
from figscripts.utils.model_names import table_header
from figscripts.utils.report_data import duplicate_rate

PARAM_TAGS = ('DZero', 'ZZero', 'Phi', 'Theta', 'QOverP', 'RelativeQOverPt')
LABELS = (
    r'$d_0$ [$\mu$m]',
    r'$z_0$ [$\mu$m]',
    r'$\phi$ [mrad]',
    r'$\theta$ [mrad]',
    r'$q/p$ [$10^{-3}$ GeV$^{-1}$]',
    r'Relative $q/p_T$ [\%]',
)
SCALES = (1000, 1000, 1000, 1000, 1000, 100)


def make_tables(data, output):
    output.mkdir(parents=True, exist_ok=True)
    settings = data['settings']
    cuts, point = settings['truth_cuts'], settings['fit_selection']
    clipping, profile = settings['resolution_fit'], settings['profile_selection']
    macros = dict(
        KFNumEvents=len(data['events']),
        KFNumTruthParticles=data['models'][0]['integrated_metrics']['fit']['efficiency']['total'],
        KFPileup=200,
        KFFitChiSquaredCut=settings['chi2_cut'],
        KFFitPtMinGeV=point['pt_min'],
        KFMinMeasurements=point['min_measurements'],
        KFProtoMinHits=point['min_measurements'],
        KFMaxHoles=point['max_holes'],
        KFMaxOutliers=point['max_outliers'],
        KFMatchingFraction=settings['matching']['ratio'],
        KFMatchingPercent=100 * settings['matching']['ratio'],
        KFTruthPtMinGeV=cuts['ptMin'],
        KFTruthAbsEtaMax=cuts['absEtaMax'],
        KFTruthRadiusMaxMM=cuts['rhoMax'],
        KFTruthAbsZMaxMM=cuts['absZMax'],
        KFTruthMinMeasurements=cuts['measurementsMin'],
        KFTruthChargedOnly=int(cuts['removeNeutral']),
        KFTruthPrimaryOnly=int(cuts['removeSecondaries']),
        KFDoubleMatching=int(settings['matching']['double_matching']),
        KFCoreNSigma=clipping['nsigma'],
        KFGaussianFits=clipping['iterations'],
        KFCoreSubdivision=1,
        KFFieldTesla=settings['bfield_tesla'],
        KFMultipleScattering=1,
        KFEnergyLoss=1,
        KFReverseFilteringMomentumGeV=0,
        KFReverseFilteringCovarianceScale=100,
        KFFreeToBoundCorrection=0,
        KFJosephFormulation=0,
        KFProfilePtMinGeV=profile['pt_min'],
        KFProfileMaxHoles='unlimited',
        KFProfileMaxOutliers='unlimited',
        KFProfileCoordinate='fitted',
        KFResolutionCoordinate='truth',
        KFResolutionMaxRelativeError=1,
        KFPooledMaxRelativeError=0.2,
        KFMultiplicityBinWidth=50,
        KFActsVersion=settings['pyacts'],
    )
    for parameter, tag in zip(PARAMETERS, PARAM_TAGS, strict=True):
        axis = data['residual_axes'][parameter]
        bins, minimum, maximum = axis['bins'], axis['minimum'], axis['maximum']
        macros['KF' + tag + 'ResidualBins'] = bins
        macros['KF' + tag + 'ResidualMin'] = minimum
        macros['KF' + tag + 'ResidualMax'] = maximum
    rows, effects = [], []
    headers = [table_header(MODEL_NAMES[m['family']]) for m in data['models']]
    resolution_lines = [
        r'\begin{tabular}{@{}ll' + 'r' * len(headers) + r'@{}}',
        r'\toprule',
        r'Parameter & Truth $p_T$ [GeV] & ' + ' & '.join(headers) + r' \\',
        r'\midrule',
    ]
    for wi, window in enumerate(WINDOWS):
        tag = ('Low', 'High')[wi]
        macros['KF' + tag + 'PtMinGeV'], macros['KF' + tag + 'PtMaxGeV'] = settings['windows'][window]
    for parameter, ptag, label, scale in zip(PARAMETERS, PARAM_TAGS, LABELS, SCALES, strict=True):
        for wi, window in enumerate(WINDOWS):
            wtag = ('Low', 'High')[wi]
            cells = [label if wi == 0 else '', rf'\KF{wtag}PtMinGeV--\KF{wtag}PtMaxGeV']
            for model in data['models']:
                family = model['family']
                mtag = MODEL_TAGS[family]
                result = model['windows'][window]['pooled'][parameter]
                mean, sigma, error = result['mean'], result['sigma'], result['sigma_error']
                lo, hi = 100 * result['core_fraction_min'], 100 * result['core_fraction_max']
                core = (lo + hi) / 2
                prefix = 'KF' + mtag + ptag + wtag
                macros[prefix + 'Resolution'] = f'{sigma * scale:.3g}'
                macros[prefix + 'CorePercent'] = f'{core:.1f}'
                cells.append(rf'\{prefix}Resolution\ (\{prefix}CorePercent)')
                rows.append(
                    dict(
                        model=family,
                        window=window,
                        parameter=parameter,
                        mean=mean,
                        sigma=sigma,
                        sigma_error=error,
                        display_width=sigma * scale,
                        core_percent=core,
                        core_min_percent=lo,
                        core_max_percent=hi,
                    )
                )
            resolution_lines.append(' & '.join(cells) + r' \\')
        resolution_lines.append(r'\midrule')
    resolution_lines[-1:] = [r'\bottomrule', r'\end{tabular}']
    effect_lines = [
        r'\begin{tabular}{l*{6}{>{\raggedleft\arraybackslash}p{14mm}}}',
        r'\toprule',
        r'Model & \multicolumn{2}{c}{Efficiency [\%]} & \multicolumn{2}{c}{Duplicate rate [\%]} & \multicolumn{2}{c}{Fake rate [\%]} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
        r' & Pre-fit & Post-fit & Pre-fit & Post-fit & Pre-fit & Post-fit \\',
        r'\midrule',
    ]
    table = []
    for model in data['models']:
        tag, label = MODEL_TAGS[model['family']], MODEL_NAMES[model['family']]
        cells = [label]
        for metric, field in [('Efficiency', 'efficiency'), ('Duplicate', 'duplication_ratio'), ('Fake', 'fake_ratio')]:
            digits = 3 if metric == 'Duplicate' else 2  # all in percent
            effect = dict(model=model['family'], metric=metric)
            for stage, name, column in [('proto', 'Proto', 'proto_percent'), ('fit', 'Fit', 'fitted_percent')]:
                metrics = model['integrated_metrics'][stage]
                if field == 'duplication_ratio':
                    value, _ = duplicate_rate(metrics['efficiency']['accepted'], metrics[field]['accepted'])
                else:
                    value = metrics[field]['value']
                key = 'KF' + tag + name + metric
                macros[key] = f'{100 * value:.{digits}f}' if value is not None else '--'
                effect[column] = 100 * value if value is not None else None
                cells.append('\\' + key)
            effects.append(effect)
        table.append((model['family'], cells))
    for column, best in enumerate((max, max, min, min, min, min), start=1):
        # Bold the best ML model of each column at printed precision (ties all bold); truth tracks are not a model.
        printed = {family: macros[cells[column][1:]] for family, cells in table if family != 'truth'}
        values = {family: float(value) for family, value in printed.items() if value != '--'}
        target = best(values.values())
        for family, cells in table:
            if values.get(family) == target:
                cells[column] = rf'\textbf{{{cells[column]}}}'
    effect_lines += [' & '.join(cells) + r' \\' for _, cells in table]
    effect_lines += [r'\bottomrule', r'\end{tabular}']
    effect_lines.insert(
        0,
        '% Generated by paper/figscripts/figures/kf_paper_assets.py; bold: the best ML model '
        'of each column (highest efficiency, lowest duplicate and fake rates); do not edit.',
    )
    for name, lines in [('kf_resolutions.tex', resolution_lines), ('kf_fitting_effects.tex', effect_lines)]:
        (output / name).write_text('\n'.join(lines) + '\n')
    (output / 'kf_macros.tex').write_text(
        '\n'.join(
            rf'\newcommand{{\{name}}}{{{value:g}}}'
            if isinstance(value, (int, float))
            else rf'\newcommand{{\{name}}}{{{value}}}'
            for name, value in macros.items()
        )
        + '\n'
    )
    for name, records in [('pooled_resolutions.csv', rows), ('fitting_effects.csv', effects)]:
        with (output / name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return rows, effects


def render_appendix(data, out):
    style.setup()
    models = {m['family']: m for m in data['models']}
    families = ('acorn', 'edgegeo', 'box', 'edgegeo_dynknn', 'published')
    for window in WINDOWS:
        chart, axes = plt.subplots(3, 2, figsize=(8.25, 8), sharex=True)
        for ax, param, title, scale in zip(axes.flat, PARAMETERS, LABELS, SCALES, strict=True):
            for family in families:
                if family == 'published':
                    h = data['published_resolutions'][window][param]
                else:
                    h = models[family]['windows'][window]['histograms'][f'reswidth_{param}_vs_eta']
                curve(ax, h, COLORS[family], scale=scale, linestyle=style.LINESTYLES.get(family, '-'))
            ax.set(ylabel=title, ylim=(0, None))
        for ax in axes[-1]:
            ax.set_xlabel(r'Truth $\eta$')
        chart.legend(
            handles=[
                Line2D([], [], color=COLORS[f], ls=style.LINESTYLES.get(f, '-'), label=MODEL_NAMES[f]) for f in families
            ],
            ncol=3,
            loc='upper center',
            frameon=False,
        )
        chart.tight_layout(rect=(0, 0, 1, 0.93))
        chart.savefig(out / f'resolution-eta-{window}.pdf')
        plt.close(chart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=INPUT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = load_inputs(args.inputs)
    make_tables(data, args.output)
    render_appendix(data, args.output)
    render({**data, 'models': [m for m in data['models'] if m['family'] != 'window']}, args.output)
    (args.output / 'reproduction.json').write_text(
        json.dumps(
            dict(
                input_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
                packages={p: importlib.metadata.version(p) for p in ('numpy', 'matplotlib', 'boost-histogram')},
                provenance=data['cohort_sha256'],
                models={m['family']: m['batch_receipts_sha256'] for m in data['models']},
            ),
            indent=2,
        )
        + '\n'
    )


if __name__ == '__main__':
    main()
