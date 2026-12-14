"""Rates of the main PU200 comparison (tab:selection_metrics, from results/pattern-recognition/detailed-pu200) for the
tables on the 9,881-event cohorts (filter swap, matching tolerance, high-pT appendix). Where the same model and hit filter
appear in both, those tables print the main-table value, so that one model has one number in the paper (Daniel,
2026-12-08). The other cells keep their own cohort.

Keys: the snapshot tags (Acorn, EdgeGeo, FlexGeo, DynKnn, MaskFormer, Published). Values in percent: technical
efficiency at tight DM ('tight') and loose DM ('loose'), and the loose-DM fake rate ('fake').
"""
from pathlib import Path

from figscripts.utils.plot_helpers import ratio
from figscripts.utils.report_data import load_snapshot

SNAPSHOT = Path(__file__).resolve().parents[2]/'results/pattern-recognition/detailed-pu200.json.zst'


def main_rates(path=SNAPSHOT):
    out = {}
    for model in load_snapshot(path)['models']:
        r = model['rates']
        out[model['tag']] = {'tight': ratio(r['proto/technical/tight']['efficiency'])[0],
                             'loose': ratio(r['proto/technical/very_loose']['efficiency'])[0],
                             'fake': ratio(r['proto/technical/very_loose']['fake_rate'])[0]}
    return out


if __name__ == '__main__':
    for tag, v in main_rates().items():
        print(tag, {k: round(x, 2) for k, x in v.items()})
