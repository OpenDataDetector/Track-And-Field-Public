"""Supporting numbers of the appendix text (results/appendix/supporting-numbers.json)."""
from figscripts.figures import appendix_supporting_macros as a


def test_supporting_macros():
    m = a.collect()
    assert m['TokOraclePredPred'] == '52.2' and m['TokOracleTrueTrue'] == '89.3' and m['TokExactQpt'] == '84.1'
    assert m['EncClaTrackMLScore'] == '84.1' and m['VanillaScratchTight'] == '25.5'
    assert m['VanillaLossWindowFiveTwelve'] == '0.452' and m['VanillaLossGraphMF'] == '0.107'
    assert (m['PuZeroExtGainVanillaMF'], m['PuZeroExtGainRopeMF'], m['PuZeroExtGainGraphMF']) == ('7.1', '4.1', '2.0')
    assert (m['LrScreenRopeHalf'], m['LrScreenRopePeak']) == ('64.3', '73.9')
    assert (m['VanillaPreDecayGain'], m['LateGainVanillaMF'], m['LateGainGraphMF']) == ('2.3', '16.5', '6.8')
