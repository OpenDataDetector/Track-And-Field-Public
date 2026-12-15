import copy

import pytest
from test_report_overlays import bundle, write_bundle
from tracking_core import report


@pytest.mark.parametrize(
    ('profile', 'caps', 'expected'),
    [
        (True, (2, 2), 17),
        (False, (None, None), 10),
        (False, (None, 2), None),
        (False, (), None),
    ],
)
def test_detector_pages_only_use_pre_cut_tracks(tmp_path, monkeypatch, profile, caps, expected):
    data = bundle()
    if caps:
        data['provenance']['fit_selection'] = dict(zip(('max_holes', 'max_outliers'), caps, strict=True))
    for levels in data['hists'].values():
        if profile:
            levels['kf_profile'] = copy.deepcopy(levels['kf'])
            levels['kf_profile']['nHoles_vs_eta'].view().value[:] = 17
    seen = []
    for name in ('_add_title_page', '_add_ratio_page', '_add_residual_page', '_add_resolution_page'):
        monkeypatch.setattr(report, name, lambda *args, **kwargs: None)

    def collect(pdf, profiles, samples, region, labels, colors, caption):
        assert 'before hole and outlier cuts' in caption
        assert 'Matching:' not in caption
        seen.append((region, profiles['input']['nHoles_vs_eta'].values()[0]))

    monkeypatch.setattr(report, '_add_quality_page', collect)
    report.render_report(write_bundle(tmp_path, 'precut', data), tmp_path / 'precut.pdf')
    assert seen == ([] if expected is None else [(region, expected) for region in report._SUBREGIONS])


def test_prototrack_counts_caption_describes_unmatched_collection(tmp_path, monkeypatch):
    data = bundle()
    for stats in data['track_stats'].values():
        stats['per_event'] = [{'event_id': 1, 'n_prototracks': 10, 'n_kf_tracks': 8}]
    captions = []
    monkeypatch.setattr(report, '_add_ratio_page', lambda *a, **kw: captions.append(kw['multiplicity'][2]))
    path = write_bundle(tmp_path, 'counts', data)
    report.render_report(path, tmp_path / 'counts.pdf')
    assert len(captions) == 2
    assert report._proto_track_caption(data) in captions[0]
    assert 'no truth-match requirement' in captions[0]
    assert 'Matching:' not in captions[0]


def test_tight_report_uses_same_keys_for_efficiency_and_resolutions(tmp_path, monkeypatch):
    data = bundle()
    data['working_points'] = {'tight': [0.9, True]}
    for levels in data['hists'].values():
        for base in ('proto', 'kf', 'fit'):
            levels[f'{base}[physics]@tight'] = copy.deepcopy(levels[base])
        # Non-default working points only have the full-detector summary.
        tight_kf = levels['kf[physics]@tight']
        for key in list(tight_kf):
            if key.startswith(('pixel_', 'innermost_pixel_', 'shortstrip_', 'longstrip_')):
                del tight_kf[key]
        for base in ('proto', 'kf'):
            levels[f'{base}[physics]@tight']['trackeff_vs_eta']['accepted'].view().value[:] = 3
        levels['fit[physics]@tight']['reswidth_d0_vs_eta'].view().value[:] = 23
    selected, fit_seen = [], []
    monkeypatch.setattr(
        report,
        '_add_ratio_page',
        lambda pdf, hists, *a, **kw: selected.append(hists['input']['trackeff_vs_eta']['accepted'].values()[0]),
    )
    monkeypatch.setattr(report, '_add_residual_page', lambda *a, **kw: fit_seen.append('residual'))
    monkeypatch.setattr(
        report,
        '_add_resolution_page',
        lambda pdf, hists, *a, **kw: fit_seen.append(hists['input']['reswidth_d0_vs_eta'].values()[0]),
    )
    path = write_bundle(tmp_path, 'tight', data)
    report.render_report(path, tmp_path / 'tight.pdf', selection='physics', working_point='tight')
    assert selected == [3, 3]
    assert fit_seen == ['residual', 23]


@pytest.mark.parametrize('recorded', ['prompt', 'legacy', 'missing'])
def test_technical_caption_respects_recorded_definition(recorded):
    from tracking_core.eval import selection_cuts

    data = {'eval_kwargs': {'pt_min_gev': 1.0, 'eta_max': 3.0, 'min_measurements': 7}}
    if recorded != 'missing':
        cuts = (
            selection_cuts('technical')
            if recorded == 'prompt'
            else {'ptMin': 1.0, 'absEtaMax': 3.0, 'measurementsMin': 7}
        )
        data['selections'] = {'technical': cuts}
    caption = report._particle_caption(data, 'technical')
    assert ('Charged primary' in caption) == (recorded == 'prompt')
    assert (r'\rho < 2' in caption) == (recorded == 'prompt')
    assert caption.startswith('Particles: technical;')
    assert r'nHits $\geq 7$' in caption


def test_seed_caption_is_short_and_uses_recorded_cut():
    data = {
        'provenance': {
            'proto_seed_selection': {
                'algorithm': 'SpreadTriplet',
                'min_transverse_distance_mm': 5,
                'min_measurements': 9,
            }
        }
    }
    assert report._proto_track_caption(data) == r'Tracks: seeded, nHits $\geq 9$'
    data['provenance']['proto_seed_selection']['required_for_prefit'] = False
    assert report._proto_track_caption(data) == r'Tracks: prototracks, nHits $\geq 9$'
    assert report._proto_track_caption({}) == 'Tracks: prototracks; no additional track cuts'


def test_report_intro_uses_recorded_seed_configuration():
    from types import SimpleNamespace

    data = bundle()
    data['provenance']['quality_coordinates'] = 'truth'
    data['provenance']['proto_seed_selection'] = {
        'algorithm': 'SpreadTriplet',
        'min_transverse_distance_mm': 5,
        'min_measurements': 9,
        'shared_with_kf': False,
        'required_for_prefit': False,
    }
    text = []
    pdf = SimpleNamespace(savefig=lambda fig: text.extend(t.get_text() for ax in fig.axes for t in ax.texts))
    report._add_title_page(
        pdf, data['meta'], data['eval_kwargs'], data['samples'], data['track_stats'], {}, provenance=data['provenance']
    )
    intro = '\n'.join(text)
    assert 'SpreadTriplet' in intro and '5 mm' in intro
    assert 'InnermostTriplet' not in intro and '10 mm' not in intro
    assert 'Seed parameters used only for Kalman fitting.' in intro
    assert 'measurement entries' in intro
    assert 'Quality coordinates: truth eta and pT' in intro


def test_proto_efficiency_and_quality_share_two_by_two_page(monkeypatch):
    from types import SimpleNamespace

    from test_report_overlays import histogram

    data = bundle()['hists']
    hists = {s: levels['proto'] for s, levels in data.items()}
    quality = {s: {f'{metric}_vs_eta': histogram(0.98) for metric in ('completeness', 'purity')} for s in hists}
    captured = []

    def capture(pdf, fig, pairs, captions):
        assert len(pairs) == 4
        assert [ax.get_ylabel() for ax, _ in pairs] == ['Efficiency', 'Efficiency', 'Mean completeness', 'Mean purity']
        positions = [ax.get_position() for ax, _ in pairs]
        assert positions[0].x0 == positions[2].x0 < positions[1].x0 == positions[3].x0
        assert positions[0].y0 == positions[1].y0 > positions[2].y0 == positions[3].y0
        assert pairs[1][0].get_xscale() == 'log'
        assert pairs[1][0].get_xlim()[0] == 1
        assert captions == ['Selection'] * 2 + ['Selection\nMatched tracks, including duplicates'] * 2
        captured.append(True)

    monkeypatch.setattr(report, '_save_plot_page', capture)
    report._add_ratio_page(
        SimpleNamespace(),
        hists,
        list(hists),
        'proto',
        'Prototrack performance',
        {s: s for s in hists},
        metrics=report._RATIO_METRICS[:1],
        caption='Selection',
        efficiency_pt_min=1,
        matching_quality=quality,
    )
    assert captured == [True]


@pytest.mark.parametrize('selection', ['physics', 'physics_hs'])
def test_selected_histograms_and_captions(tmp_path, monkeypatch, selection):
    data = bundle()
    data['selections'] = {'technical': {}, selection: {}}
    for levels in data['hists'].values():
        for level in ('proto', 'kf'):
            levels[f'{level}[{selection}]'] = copy.deepcopy(levels[level])
            levels[f'{level}[{selection}]']['trackeff_vs_eta']['accepted'].view().value[:] = 3
    path = write_bundle(tmp_path, 'selections', data)
    seen = []
    import atlasify

    monkeypatch.setattr(atlasify, 'atlasify', lambda *args, **kwargs: seen.append((args, kwargs)))
    selected = []
    original = report._add_ratio_page

    def capture(pdf, hists, *args, **kwargs):
        selected.append(hists['input']['trackeff_vs_eta']['accepted'].values()[0])
        return original(pdf, hists, *args, **kwargs)

    monkeypatch.setattr(report, '_add_ratio_page', capture)
    monkeypatch.setattr(report, '_add_residual_page', lambda *a, **kw: pytest.fail('Technical fit leaked'))
    monkeypatch.setattr(report, '_add_resolution_page', lambda *a, **kw: pytest.fail('Technical fit leaked'))
    report.render_report(path, tmp_path / 'selected.pdf', selection=selection)
    assert selected == [3, 3]
    assert seen
    assert all(args == ('Internal',) and kw['brand'] == 'ColliderML' for args, kw in seen)
    assert all(kw['outside'] is False for _, kw in seen)
    assert all(selection.replace('_', '-') in kw['subtext'] for _, kw in seen)
    assert any('Tracks: fitted' in kw['subtext'] for _, kw in seen)
    assert any('Tracks: prototracks' in kw['subtext'] for _, kw in seen)


def test_missing_selection_fails_before_creating_pdf(tmp_path):
    path = write_bundle(tmp_path, 'technical', bundle())
    output = tmp_path / 'missing.pdf'
    with pytest.raises(ValueError, match='physics'):
        report.render_report(path, output, selection='physics')
    assert not output.exists()


def test_report_includes_proto_and_fitted_tracks_vs_pileup(tmp_path, monkeypatch):
    import matplotlib.axes

    data = bundle()
    for stats in data['track_stats'].values():
        stats['per_event'] = [
            {'event_id': 101, 'n_pileup': 0, 'n_prototracks': 0, 'n_selected_fitted_tracks': 0},
            {'event_id': 205, 'n_pileup': 200, 'n_prototracks': 7, 'n_selected_fitted_tracks': 3},
        ]
    seen = []
    original = matplotlib.axes.Axes.errorbar

    def profile(self, x, y, **kwargs):
        if self.get_xlabel() == 'Pile-up interactions per event':
            seen.append((list(x), list(y)))
        return original(self, x, y, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, 'errorbar', profile)
    monkeypatch.setattr(matplotlib.axes.Axes, 'scatter', lambda *a, **kw: pytest.fail('Scatter used'))
    path = write_bundle(tmp_path, 'pileup', data)
    report.render_report(path, tmp_path / 'report.pdf')
    assert seen == [([2, 202], [0, 7])] * 3 + [([2, 202], [0, 3])] * 3


def test_pileup_profiles_average_events_in_common_bins():
    from tracking_core.report import _pileup_profile

    h = _pileup_profile(
        [{'n_pileup': 200, 'n': 2}, {'n_pileup': 201, 'n': 6}, {'n_pileup': 207, 'n': 0}], 'n', [199.5, 204.5, 209.5]
    )
    assert list(h.values()) == [4, 0]
    assert list(h.counts()) == [2, 1]
    assert h.variances()[0] == pytest.approx(4)


def test_measurement_overflow_bin_preserves_all_tracks():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    stats = {'input': {'proto_measurements': {'total': {7: 1000, 8: 1000, 100: 1}}}}
    limit = report._plot_measurement_histogram(ax, stats, ['input'], {'input': 'Input'}, {'input': 'blue'}, 'total')
    values = ax.patches[0].get_data().values
    assert limit == 9
    assert values.sum() == 2001
    assert values[-1] == 1
    assert 'geq' in ax.get_xticklabels()[-1].get_text()
    plt.close(fig)


def test_large_ratio_labels_fit_inside_page():
    import matplotlib.pyplot as plt
    from test_report_overlays import histogram

    with plt.rc_context(report._RCPARAMS):
        fig, pairs = report._grid_axes(6)
        ax, ratio = pairs[4]
        report._plot_ratio_panel(
            ratio,
            {'input': histogram(15000), 'reference': histogram(1)},
            {'input': 'Input', 'reference': 'Reference'},
            'eta',
            main_ax=ax,
        )
        fig.canvas.draw()
        assert ratio.yaxis.label.get_window_extent(fig.canvas.get_renderer()).x0 >= 0
        assert ratio.yaxis.get_major_formatter()(1.01, 0) == '1.01'
        plt.close(fig)


def test_title_preserves_particle_caption_lines():
    from types import SimpleNamespace

    captured = []
    caption = report._particle_caption(
        {
            'eval_kwargs': {
                'pt_min_gev': 1.0,
                'eta_max': 3.0,
                'min_measurements': 7,
            }
        },
        'physics_hs',
    )
    pdf = SimpleNamespace(savefig=lambda fig: captured.extend(fig.axes[0].texts[0].get_text().splitlines()))
    report._add_title_page(
        pdf,
        {'implementation': 'test', 'run_id': 'test', 'wrote_at': 'now'},
        {'num_events': 1000, 'min_measurements': 7},
        [],
        {},
        {},
        selection='physics_hs',
        particle_caption=caption,
    )
    assert all(line in captured for line in caption.splitlines())
    assert all(line.count('$') % 2 == 0 for line in captured)


def test_measurement_overflow_tick_does_not_overlap_neighbor():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    stats = {'input': {'proto_measurements': {'total': {40: 2000, 100: 1}}}}
    report._plot_measurement_histogram(ax, stats, ['input'], {'input': 'Input'}, {'input': 'blue'}, 'total')
    fig.canvas.draw()
    boxes = [label.get_window_extent(fig.canvas.get_renderer()) for label in ax.get_xticklabels()]
    assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:], strict=False))
    plt.close(fig)


@pytest.mark.parametrize('level,variables', [('proto', ('eta',)), ('kf', ('eta', 'pT'))])
def test_matching_quality_uses_only_supported_coordinates(monkeypatch, level, variables):
    from types import SimpleNamespace

    from test_report_overlays import histogram

    captured = []
    hists = {
        'input': {
            f'{metric}_vs_{variable}': histogram(0.9) for metric in ('completeness', 'purity') for variable in variables
        }
    }
    monkeypatch.setattr(
        report, '_save_plot_page', lambda pdf, fig, pairs, caption: captured.append((len(pairs), caption))
    )
    report._add_matching_quality_page(
        SimpleNamespace(), hists, ['input'], {'input': 'Input'}, {'input': 'blue'}, level, 'Selection'
    )
    assert captured == [(2 * len(variables), 'Selection\nMatched tracks, including duplicates')]


def test_matching_quality_autoscales_above_zero():
    from types import SimpleNamespace

    from test_report_overlays import histogram

    h = histogram(0.98)
    h.view().variance[:] = 0.0001
    hists = {'input': {f'{metric}_vs_eta': h for metric in ('completeness', 'purity')}}
    limits = []
    pdf = SimpleNamespace(
        savefig=lambda fig: limits.extend(ax.get_ylim() for ax in fig.axes if ax.get_ylabel().startswith('Mean '))
    )
    report._add_matching_quality_page(
        pdf, hists, ['input'], {'input': 'Input'}, {'input': 'blue'}, 'proto', 'Selection'
    )
    assert len(limits) == 2
    assert all(0.8 < low < 0.97 and high > 0.99 for low, high in limits)


def test_native_report_uses_truth_quality_and_measurement_counts(tmp_path, monkeypatch):
    from test_report_overlays import histogram

    data = bundle()
    data['provenance']['quality_coordinates'] = 'truth'
    for sample in data['samples']:
        for level in ('proto', 'kf'):
            for metric in ('completeness', 'purity'):
                for axis in ('eta', 'pT'):
                    data['hists'][sample][level][f'{metric}_vs_{axis}'] = histogram(0.9)
        data['track_stats'][sample]['proto_measurements'] = {'total': {7: 10}}
    seen = []
    for name in ('_add_title_page', '_add_residual_page', '_add_resolution_page', '_add_quality_page'):
        monkeypatch.setattr(report, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        report, '_add_ratio_page', lambda *args, **kwargs: seen.append(('ratio', kwargs.get('matching_quality')))
    )
    monkeypatch.setattr(report, '_add_measurement_page', lambda *args, **kwargs: seen.append('measurements'))
    original = report._add_matching_quality_page

    def quality(*args, **kwargs):
        seen.append(('quality', args[5], kwargs.get('variables')))
        return original(*args, **kwargs)

    monkeypatch.setattr(report, '_add_matching_quality_page', quality)
    monkeypatch.setattr(
        report, '_save_plot_page', lambda pdf, fig, pairs, captions: seen.append(('panels', len(pairs)))
    )
    report.render_report(write_bundle(tmp_path, 'native', data), tmp_path / 'native.pdf')
    assert ('quality', 'proto', ('eta', 'pT')) in seen
    assert ('quality', 'kf', None) in seen
    assert seen.count(('panels', 4)) == 2
    assert seen.count(('ratio', None)) == 2
    assert 'measurements' in seen


def test_windowed_report_draws_each_interval_instead_of_the_integrated_width(tmp_path, monkeypatch):
    data = bundle()
    windows = {'1-2': (1, 2), '5-15': (5, 15)}
    data['provenance']['resolution_windows'] = windows
    data['resolution_windows'] = {
        s: {name: {'hists': data['hists'][s]['fit']} for name in windows} for s in data['samples']
    }
    seen = []
    for name in ('_add_title_page', '_add_ratio_page', '_add_quality_page'):
        monkeypatch.setattr(report, name, lambda *a, **kw: None)
    monkeypatch.setattr(report, '_add_residual_page', lambda *a, **kw: pytest.fail('integrated residuals'))
    monkeypatch.setattr(
        report,
        '_add_resolution_page',
        lambda pdf, hists, samples, title, *a, **kw: seen.append((title, len(hists[samples[0]]))),
    )
    report.render_report(write_bundle(tmp_path, 'windows', data), tmp_path / 'windows.pdf')
    assert seen == [('Resolutions, truth pT 1–2 GeV', 6), ('Resolutions, truth pT 5–15 GeV', 6)]


def test_two_plots_stack_on_a4():
    import matplotlib.pyplot as plt

    fig, pairs = report._grid_axes(2)
    width, height = fig.get_size_inches()
    for main, _ in pairs:
        bounds = main.get_position()
        assert bounds.height * height < 1.2 * bounds.width * width
    assert (width, height) == report._PAGE_SIZE
    assert pairs[0][0].get_position().y0 > pairs[1][0].get_position().y0
    assert pairs[0][0].get_position().x0 == pairs[1][0].get_position().x0
    plt.close(fig)


def test_metrics_with_multiplicity_share_a4_page(monkeypatch):
    from types import SimpleNamespace

    data = bundle()['hists']['input']['proto']
    stats = {'input': {'per_event': [{'n_prototracks': 3}]}}

    def save(pdf, fig, pairs, caption):
        assert tuple(fig.get_size_inches()) == report._PAGE_SIZE
        assert len(pairs) == 4
        assert pairs[3] is None
        assert pairs[0][1] is None
        assert pairs[0][0].get_xlabel() == 'Prototracks per event'
        assert pairs[0][0].get_position().y1 == pairs[1][0].get_position().y1
        assert pairs[0][0].get_position().x1 < pairs[1][0].get_position().x0
        assert pairs[0][0].get_position().x0 == pairs[2][0].get_position().x0
        assert pairs[1][0].get_position().y0 > pairs[2][0].get_position().y0
        assert pairs[2][0].get_xlim()[0] == 1.0
        assert pairs[2][1].get_xlim()[0] == 1.0

    monkeypatch.setattr(report, '_save_plot_page', save)
    report._add_ratio_page(
        SimpleNamespace(),
        {'input': data},
        ['input'],
        'proto',
        'Test',
        {'input': 'Input'},
        {'input': 'blue'},
        metrics=report._RATIO_METRICS[:1],
        multiplicity=(stats, ['input'], 'Counts'),
        efficiency_pt_min=1.0,
    )


def test_pt_panels_use_log_axis_and_available_log_bins(monkeypatch):
    from types import SimpleNamespace

    data = bundle()['hists']['input']['proto']
    data['trackeff_vs_LogPt'] = copy.deepcopy(data['trackeff_vs_pT'])
    data['trackeff_vs_LogPt']['accepted'].view().value[:] = 3
    seen = []
    original = report._plot_efficiency_overlay

    def capture(ax, ratio, effs, *args, **kwargs):
        seen.append(effs['input']['accepted'].values()[0])
        return original(ax, ratio, effs, *args, **kwargs)

    monkeypatch.setattr(report, '_plot_efficiency_overlay', capture)

    def save(pdf, fig, pairs, caption):
        assert pairs[0][0].get_xscale() == 'linear'
        assert pairs[1][0].get_xscale() == pairs[1][1].get_xscale() == 'log'
        assert pairs[1][0].get_xlim()[0] > 0

    monkeypatch.setattr(report, '_save_plot_page', save)
    report._add_ratio_page(
        SimpleNamespace(),
        {'input': data},
        ['input'],
        'proto',
        'Test',
        {'input': 'Input'},
        metrics=report._RATIO_METRICS[:1],
    )
    assert seen == [8, 3]


def test_multiplicity_page_includes_zero_events(monkeypatch):
    import matplotlib.axes
    import matplotlib.pyplot as plt

    seen = []
    original = matplotlib.axes.Axes.stairs

    def capture(self, values, edges, **kwargs):
        seen.append((values.copy(), edges.copy()))
        return original(self, values, edges, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, 'stairs', capture)
    stats = {
        'input': {
            'per_event': [
                {'event_id': 101, 'n_prototracks': 0, 'n_selected_fitted_tracks': 0},
                {'event_id': 305, 'n_prototracks': 3, 'n_selected_fitted_tracks': 2},
            ]
        }
    }
    fig, axes = plt.subplots(2)
    for ax, field in zip(axes, ('n_prototracks', 'n_selected_fitted_tracks'), strict=True):
        report._plot_multiplicity(ax, stats, ['input'], {'input': 'Input'}, {'input': 'blue'}, field, 'Counts')
    plt.close(fig)
    assert len(seen) == 2
    for values, edges in seen:
        assert values.sum() == 2
        assert edges[0] < 0 < edges[1]
        assert values[0] == 1


def test_measurement_histogram_uses_integer_bins_and_keeps_zero(monkeypatch):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    seen = []
    monkeypatch.setattr(ax, 'stairs', lambda values, edges, **kw: seen.append((list(values), list(edges))))
    monkeypatch.setattr(ax, 'legend', lambda: None)
    stats = {'input': {'proto_measurements': {'pixel': {0: 2, 2: 1}}}}
    report._plot_measurement_histogram(ax, stats, ['input'], {'input': 'Input'}, {'input': 'blue'}, 'pixel')
    assert seen == [([2, 0, 1], [-0.5, 0.5, 1.5, 2.5])]
    assert ax.get_ylabel() == 'Prototracks'
    plt.close(fig)


def test_report_adds_all_proto_measurement_distributions(tmp_path, monkeypatch):
    data = bundle()
    for stats in data['track_stats'].values():
        stats['proto_measurements'] = {group: {0: 1, 2: 3} for group in report._MEASUREMENT_LABELS}
    path = write_bundle(tmp_path, 'measurements', data)
    original = report._save_plot_page
    seen = []

    def save(pdf, fig, pairs, caption):
        if fig._suptitle.get_text() == 'Measurements per prototrack':
            seen.extend(pair[0].get_xlabel() for pair in pairs)
            captions = [caption] if isinstance(caption, str) else caption
            assert all('no truth-match requirement' in item for item in captions)
            assert all('Truth baseline particles:' in item for item in captions)
        return original(pdf, fig, pairs, caption)

    monkeypatch.setattr(report, '_save_plot_page', save)
    report.render_report(path, tmp_path / 'report.pdf')
    assert seen == list(report._MEASUREMENT_LABELS.values())
