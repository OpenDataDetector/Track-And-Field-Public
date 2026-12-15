"""Supporting numbers of the appendix text (results/appendix/supporting-numbers.json)."""

from figscripts.figures import appendix_supporting_macros as a


def test_supporting_macros():
    m = a.collect()
    assert m['TokOraclePredPred'] == '52.2' and m['TokOracleTrueTrue'] == '89.3' and m['VanillaScratchTight'] == '25.5'
    assert not [k for k in m if k.startswith(('EncCla', 'TokExactQpt')) or k == 'TokOracleResidual']
    assert m['VanillaLossWindowFiveTwelve'] == '0.452' and m['VanillaLossGraphMF'] == '0.107'
    assert (m['PuZeroExtGainVanillaMF'], m['PuZeroExtGainRopeMF'], m['PuZeroExtGainGraphMF']) == ('7.1', '4.1', '2.0')
    assert (m['PuZeroExtTightVanillaMF'], m['PuZeroExtTightRopeMF'], m['PuZeroExtTightGraphMF']) == (
        '79.4',
        '92.6',
        '94.0',
    )
    assert (m['LrScreenRopeHalf'], m['LrScreenRopePeak']) == ('64.3', '73.9')
    assert (m['VanillaPreDecayGain'], m['LateGainVanillaMF'], m['LateGainGraphMF']) == ('2.3', '16.5', '6.8')


def test_species_macros():
    # fig:pid_prefit_efficiency, tight DM: the claims of the species paragraph are asserted in species()
    assert a.species() == {
        'PidGnnElectronGain': '18.7',
        'PidGnnSigmaPlusLoss': '29.8',
        'PidSigmaPlusTargets': '1{,}568',
    }
