import pytest
from figscripts.utils.training_labels import display_label, training_label


@pytest.mark.parametrize(
    'label,steps,events',
    [
        ('GNN, MeanRMS4 (80k)', '1.8M', '80k'),
        ('GNN new cuts, step 2,768,000', '2.8M', '8k'),
        ('GNN hidden128, step 1,616,000', '1.6M', '80k'),
        ('GNN hidden128, step 2,424,000', '2.4M', '80k'),
        ('MaskFormer (step 27000)', '27k', '80k'),
        ('MaskFormer, step 57,500', '57.5k', '80k'),
        ('MaskFormer, step 69,000', '69k', '80k'),
        ('EdgeGeo, step 35,000', '35k', '80k'),
        ('EdgeGeo, step 15,000', '15k', '10k'),
        ('FlexGeo, step 15,000', '15k', '10k'),
        ('EdgeGeo, step 69,000', '69k', '80k'),
        ('FlexGeo, step 69,250', '69.25k', '80k'),
        ('FlexGeo, step 69,000', '69k', '80k'),
    ],
)
def test_checkpoint_labels_include_both_training_quantities(label, steps, events):
    result = training_label(label)
    assert f'{steps} updates' in result
    assert f'{events} train events' in result


def test_reference_is_not_assigned_training_metadata():
    assert training_label('Published tracks') == 'CKF tracks'


def test_widened_checkpoint_accepts_existing_legend_text():
    expected = 'VanillaMF\n84k updates; 80k train events'
    assert training_label('MaskFormer, step 84,000') == expected
    assert training_label('MaskFormer\n84k steps; 80k train events') == expected
    assert training_label('Default MaskFormer\n84k steps; 80k train events') == expected
    assert training_label(expected) == expected
    assert display_label('MaskFormer') == 'VanillaMF'
    assert display_label('EdgeGeo\n84k steps') == 'GraphMF\n84k steps'
    assert display_label('FlexGeo, edge-aware filter') == 'RopeMF, GraphMF filter'
    assert training_label('GNN hidden128, step 2,424,000') == 'GNN\n2.4M updates; 80k train events'


def test_unknown_checkpoint_is_not_given_guessed_metadata():
    with pytest.raises(ValueError, match='training metadata'):
        training_label('EdgeGeo, step 99,000')
