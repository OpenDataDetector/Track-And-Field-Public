import importlib
import json
import subprocess
from pathlib import Path

import fitz
import pytest
from figscripts.figures.paper_artifacts import load_reports, read_latency, write_plot
from figscripts.utils import plot_helpers, style
from figscripts.utils.plot_helpers import POLICIES, SELECTIONS
from figscripts.utils.report_data import timing_summary

ROOT = Path(__file__).resolve().parents[2]


def synthetic_data():
    bins = dict(lo=[1, 2], hi=[2, 4], accepted=[3, 1], total=[4, 2], eff=[0.75, 0.5], err=[0.2, 0.35])
    rate = {'accepted': 1, 'total': 2}

    def model(family):
        values = {
            selection: {
                point: {
                    'rates': {m: rate for m in ('efficiency', 'fake_rate', 'duplicate_rate')},
                    'bins': {'trackeff_vs_LogPt': bins, 'trackeff_vs_eta': bins},
                }
                for point, _ in POLICIES
            }
            for selection in SELECTIONS
        }
        return dict(family=family, label=f'Synthetic {family}', values=values)

    return {
        'events': [1, 2, 3],
        'models': [model('acorn'), model('edgegeo'), model('box')],
        'baseline_reference': model('reference'),
    }


def synthetic_latency():
    point = timing_summary([1, 2, 3], [10.0, 20.0, 30.0])
    return {'events': [1, 2, 3], 'latency': {'highlight': {f'Synthetic {i}': [point] * 3 for i in range(4)}}}


def pdf_text(path):
    with fitz.open(path) as pdf:
        return ''.join(page.get_text() for page in pdf)


@pytest.mark.parametrize('kind,data', [('baseline', synthetic_data()), ('compute', synthetic_latency())])
def test_plot_only_pdf_with_supplied_sample_and_actual_cohort(kind, data, tmp_path):
    write_plot(kind, data, tmp_path / 'plot.pdf', sample='Synthetic sample, PU7')
    assert [p.name for p in tmp_path.iterdir()] == ['plot.pdf']
    text = pdf_text(tmp_path / 'plot.pdf')
    assert 'Synthetic sample, PU7' in text
    assert '3 events' in text
    assert 'PU200' not in text


@pytest.mark.parametrize('kind,data', [('variations', synthetic_data()), ('compute', synthetic_latency())])
def test_plots_are_drawn_at_printed_text_width(kind, data, tmp_path):
    write_plot(kind, data, tmp_path / 'plot.pdf', sample='Synthetic')
    with fitz.open(tmp_path / 'plot.pdf') as pdf:
        width = pdf[0].rect.width / 72
    assert 0.9 * style.PAGE < width <= style.PAGE + 0.05


def test_importing_plot_helpers_keeps_shared_font_sizes():
    plt = style.setup()
    expected = dict(plt.rcParams)
    importlib.reload(plot_helpers)
    assert {k: plt.rcParams[k] for k in expected if 'size' in k} == {k: v for k, v in expected.items() if 'size' in k}


def test_baseline_includes_optional_maskformer(tmp_path):
    data = synthetic_data()
    maskformer = data['models'][1]
    maskformer.update(family='window', label='MaskFormer (step 27000)')
    data['models'] = [data['models'][0], maskformer]
    output = tmp_path / 'baseline.pdf'
    write_plot('baseline', data, output, sample='Synthetic')
    text = pdf_text(output)
    assert 'MaskFormer (step 27000)' in text
    assert 'Synthetic acorn' in text
    assert 'Synthetic reference' in text


def test_plots_require_sample_label(tmp_path):
    result = subprocess.run(
        ['bash', str(ROOT / 'paper/make_baseline_plots.sh'), '--acorn-report', 'absent', '--output', 'plot.pdf'],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert '--sample' in result.stderr
    assert not list(tmp_path.iterdir())


def test_latency_rejects_wrong_quantiles(tmp_path):
    point = timing_summary([1, 2, 3], [10.0, 20.0, 30.0])
    point['median_ms'] += 1
    path = tmp_path / 'timing.json'
    path.write_text(json.dumps({'highlight': {'Synthetic component': [point]}}))
    with pytest.raises(ValueError, match='timing'):
        read_latency(path)


def test_mismatched_report_cohorts_rejected(tmp_path):
    reports = []
    for index in range(2):
        report = tmp_path / str(index)
        report.mkdir()
        (report / 'summary.json').write_text(
            json.dumps(
                {
                    'events': [index],
                    'num_events': 1,
                    'selections': {},
                    'working_points': {},
                    'default_working_point': 'very_loose',
                }
            )
        )
        reports.append(('acorn', 'Acorn', report))
    with pytest.raises(ValueError, match='events'):
        load_reports(reports, histograms=False)


@pytest.mark.parametrize(
    'script', ['make_baseline_plots.sh', 'make_variation_plots.sh', 'make_compute_plots.sh', 'make_metrics_table.sh']
)
def test_bash_help_from_other_directory(script, tmp_path):
    result = subprocess.run(
        ['bash', str(ROOT / 'paper' / script), '--help'], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert '--output' in result.stdout
