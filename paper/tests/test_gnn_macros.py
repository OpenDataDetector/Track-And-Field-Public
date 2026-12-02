import copy

import pytest
from figscripts.figures.gnn_macros import checkpoint_macros, cut_macros, schedule_macros


def test_schedule_macros_use_saved_optimizer_rate_and_step_settings():
    params = dict(lr=0.0008, factor=0.85, patience=9000, warmup_steps=2000,
                  scheduler='StepLR', scheduler_interval='step')
    checkpoint = dict(hyper_parameters=params, optimizer_states=[{'param_groups': [{'lr': 0.000061234}]}])
    text = schedule_macros(checkpoint)
    assert r'\newcommand{\AcornPeakLR}{8\times10^{-4}}' in text
    assert r'\newcommand{\AcornCheckpointLR}{6.12\times10^{-5}}' in text
    assert r'\newcommand{\AcornWarmupUpdates}{2{,}000}' in text
    assert r'\newcommand{\AcornDecayInterval}{9{,}000}' in text
    assert r'\newcommand{\AcornDecayPercent}{15}' in text


def hparams():
    return dict(model='InteractionGNN2', hidden=64, n_graph_iters=8,
                node_features=['hit_r', 'hit_cosphi', 'hit_sinphi', 'hit_z'],
                node_scales=[1000., 1., 1., 3000.],
                edge_features=['edge_dr', 'edge_dphi', 'edge_dz', 'edge_deta',
                               'edge_phislope', 'edge_rphislope'],
                n_node_encoder_layers=3, n_edge_encoder_layers=3,
                n_node_net_layers=3, n_edge_net_layers=3,
                hidden_activation='ReLU', layernorm=True, batchnorm=False,
                node_net_recurrent=False, edge_net_recurrent=False, in_out_diff_agg=True)


def test_checkpoint_values_and_distinct_coordinate_scales_are_preserved():
    params = hparams()
    text = checkpoint_macros(params, 'checkpoint.test', 'abc')
    assert r'\newcommand{\AcornHidden}{64}' in text
    assert r'\newcommand{\AcornNodeCount}{4}' in text
    assert r'\newcommand{\AcornEdgeCount}{6}' in text
    assert r'z/(3000\,\mathrm{mm})' in text
    assert r'r/(1000\,\mathrm{mm})' in text
    assert r'\cos\phi' in text
    changed = copy.deepcopy(params)
    changed.update(hidden=128, n_graph_iters=12)
    updated = checkpoint_macros(changed, 'checkpoint.next', 'def')
    assert r'\newcommand{\AcornHidden}{128}' in updated
    assert r'\newcommand{\AcornIters}{12}' in updated
    assert 'checkpoint.next' in updated and 'def' in updated


def test_unknown_features_and_inconsistent_scaling_fail():
    params = hparams()
    params['node_features'][0] = 'unknown'
    with pytest.raises(ValueError, match='feature'):
        checkpoint_macros(params, 'test', 'abc')
    params = hparams()
    params['node_scales'].pop()
    with pytest.raises(ValueError, match='scales'):
        checkpoint_macros(params, 'test', 'abc')


def test_missing_edge_feature_cannot_silently_invalidate_prose():
    params = hparams()
    params['edge_features'].pop()
    with pytest.raises(ValueError, match='feature'):
        checkpoint_macros(params, 'test', 'abc')


@pytest.mark.parametrize('change', [dict(n_edge_net_layers=4), dict(node_net_recurrent=True),
                                   dict(in_out_diff_agg=False), dict(batchnorm=True)])
def test_architecture_changes_cannot_silently_invalidate_prose(change):
    params = hparams()
    params.update(change)
    with pytest.raises(ValueError):
        checkpoint_macros(params, 'test', 'abc')


def test_cut_macros_preserve_independent_settings_and_pooling():
    cuts = {'z0_12': dict(enabled=True, estimator='rms', n_sigma=4, pooling='combined', expansion_cap_sigma=1),
            'circle_d0': dict(enabled=True, estimator='rms', n_sigma=6, pooling='none', expansion_cap_sigma=None)}
    text = cut_macros({'cuts': cuts})
    assert r'\newcommand{\MapCutZZeroTwelveWidth}{4}' in text
    assert r'\newcommand{\MapCutCircleDZeroWidth}{6}' in text
    assert r'\newcommand{\MapCutZZeroTwelvePooling}{Yes}' in text
    assert r'\newcommand{\MapCutCircleDZeroPooling}{No}' in text


def test_different_pair_settings_require_separate_table_rows():
    settings = dict(enabled=True, estimator='rms', n_sigma=4, pooling='none', expansion_cap_sigma=None)
    with pytest.raises(ValueError, match='Pair settings differ'):
        cut_macros({'cuts': {'z0_12': settings, 'z0_23': dict(settings, n_sigma=6)}})
