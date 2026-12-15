import hashlib
import subprocess
from pathlib import Path

import pytest


@pytest.mark.slow
def test_paper_entrypoint_generates_assets_and_diagnostics(tmp_path):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ['bash', str(root / 'paper/make_paper_assets.sh'), str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert {str(path.relative_to(tmp_path)) for path in tmp_path.rglob('*') if path.is_file()} == {
        'variations_physics.pdf',
        'pu200_comparison.pdf',
        'pu200_quality.pdf',
        'matching_tolerances.pdf',
        'selection_comparison.pdf',
        'hit_filters.pdf',
        'fitted_physics_tight.pdf',
        'resolution-eta-1-2.pdf',
        'resolution-eta-5-15.pdf',
        'baseline_metrics.tabular.tex',
        'selection_metrics_technical.tex',
        'selection_metrics_appendix.tex',
        'highpt_hardscatter.tex',
        'highpt_technical.tex',
        'macros/detailed.tex',
        'macros/results.tex',
        'evaluation_particles.tex',
        'macros/selections.tex',
        'macros/training.tex',
        'macros/text_numbers.tex',
        'hit_filters.json',
        'kf-paper-draft.pdf',
        'kf-paper-draft.png',
        'kf_resolutions.tex',
        'kf_fitting_effects.tex',
        'kf-quality-profiles.pdf',
        'kf-resolutions.pdf',
        'kf_macros.tex',
        'pooled_resolutions.csv',
        'fitting_effects.csv',
        'reproduction.json',
        'module_map_pt.pdf',
        'module_map_pareto.pdf',
        'dataset_comparison.pdf',
        'macros/hit_fractions.tex',
        'compute_headline_h100.pdf',
        'refresh_compute.tex',
        'macros/software.tex',
        'calibration_main.pdf',
        'calibration_appendix.pdf',
        'eff_vs_d0_z0_pu200.pdf',
        'pid_prefit_efficiency.pdf',
        'training_histories_gpuh.pdf',
        'training_histories_updates.pdf',
        'vanilla_decay_length.pdf',
        'gnn_track_builders.pdf',
        'gnn_track_builders.tex',
        'gnn_track_builders_prefit.pdf',
        'fig/ablation_forest.pdf',
        'fig/pu0_money.pdf',
        'fig/pu0_litemu_forest.pdf',
        'fig/pu0_cluster_shape_pt.pdf',
        'fig/pu0_differential.pdf',
        'macros/appendix_supporting.tex',
        'tables/ablation_table.tex',
        'tables/litemu_final.tex',
        'tables/ablation_wave1.tex',
        'macros/pu0_ablation.tex',
        'macros/pu200_final.tex',
        'filter_swap.tex',
        'fig/highpt_eff_vs_pt.pdf',
        'fig/highpt_eff_vs_pt.png',
        'fig/highpt_eff_vs_pt.json',
        'macros/highpt.tex',
        'tables/highpt.tex',
        'tables/matching_tolerance.tex',
        'tables/gnn_track_builders.tex',
        'fig/frontpage_event6709.jpg',
        'fig/frontpage_event6709.json',
        'macros/emulation_gpuh.tex',
        'tables/gpu_norm.tex',
        'macros/architecture.tex',
        'fig/rope_diagram.pdf',
        'fig/rope_diagram.json',
        'fig/pu0_histories.pdf',
        'macros/pu0_histories.tex',
        'macros/study_gpuh.tex',
    }
    baseline = (tmp_path / 'baseline_metrics.tabular.tex').read_text()
    technical = (tmp_path / 'selection_metrics_technical.tex').read_text()
    assert 'VanillaMF &' in technical
    assert r'GNN & $\mathbf{99.558}\pm0.002$' in technical  # best value of each column in bold
    assert r'\newtext' not in technical
    assert r'\multicolumn{3}{c}{Loose DM [\%]} & \multicolumn{1}{c}{Tight DM [\%]}' in baseline
    assert 'Model & Efficiency & Fake rate & Duplicate rate & Efficiency & Tracks/event' in baseline
    assert r'GNN & $99.558\pm0.002$ & $1.288\pm0.003$ & $0.0180\pm0.0005$ & $92.73\pm0.01$ & 1{,}422.5' in baseline
    assert r'VanillaMF & $93.457' in baseline and 'window' not in baseline and 'train events' not in baseline
    assert r'CKF tracks & $96.378\pm0.007$ & $3.284\pm0.005$ & $0.0087\pm0.0003$ & $82.92\pm0.01$' in baseline
    assert r'$0.0087}\pm0.0003$' not in technical and r'$\mathbf{0.0087}\pm0.0003$' in technical
    training = (tmp_path / 'macros/training.tex').read_text()
    hit_fractions = (tmp_path / 'macros/hit_fractions.tex').read_text()
    assert r'\newcommand{\ColliderMLHitFractionEvents}{100}' in hit_fractions
    assert r'\ColliderMLTechnicalLongStripHitPercent' in hit_fractions
    results = (tmp_path / 'macros/results.tex').read_text()
    assert r'\newcommand{\NumEvaluationEventsFullPileup}{1{,}000}' in results
    assert r'\AcornTrainSteps' in training
    assert r'\AcornTrainEvents' in training
    assert r'\newcommand{\NumTrainEventsFullPileup}{80{,}000}' in training
    assert r'\newcommand{\NumValidationEventsPileupLadder}{128}' in training
    assert r'\AcornTechnicalTightEfficiency' in results
    assert results.count(r'\newcommand') == 2
    assert 'NewGNN' not in training + results


def test_current_collections_have_complete_binary_checksums():
    results = Path(__file__).resolve().parents[1] / 'results'
    studies = {p.name for p in results.iterdir() if p.is_dir()}
    assert studies == {
        'pattern-recognition',
        'track-fitting',
        'hit-filter',
        'module-maps',
        'dataset-comparison',
        'compute-performance',
        'calibration',
        'appendix',
        'pu0-ablation',
        'window-cost',
        'training-cost',
        'dynknn',
        'gpu-profile',
        'shared-hits',
        'neighbourhoods',
        'filter-swap',
        'highpt',
        'highpt-9881',
        'matching-tolerance',
        'gnn-builders-9881',
        'frontpage',
        'emulation-gpuh',
        'calibration-rescore',
        'study-gpuh',
        'pu0-histories',
    }
    for study in studies:
        directory = results / study
        listed = set()
        for line in (directory / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            listed.add(name)
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
        assert {str(p.relative_to(directory)) for p in directory.rglob('*.zst')} <= listed
