"""Pre-registered sample-size rule of PROTOCOL.md section 3.1 (revision 3.1).

Inputs, measured after the recipe lock and before any arm runs: two intake manifests (section 3.1, intake), one for the
EdgeGeo default and one for the FlexGeo default D-F, each holding 10 dev1000 tight values of development seeds.

Per backbone:
    sigma_run = sample sd of the 10 values (9 df); sigma_U = 1.293 sigma_run (one-sided 80% upper bound)
    s_pair    = sqrt(2) sigma_U      WORKING VARIANCE SCENARIO for a paired difference of two independent runs
Per hypothesis h (arm vs default, family C contrast, family L contrast) with Holm family size m_h:
    power(p, m) = P(|T| > t_{1 - 0.025/m, p-1}), T ~ noncentral t(p - 1, 1.5 / sqrt(s_pair^2 / p + 0.12^2))
    required pairs r_h = smallest p in 6..14 with power >= 0.80, else 14
Allocation: every condition gets the largest r_h of the hypotheses it is in (so a contrast between two arms has at
least r_h common seeds; seeds are nested). The defaults get the largest allocation on their backbone. Planned pairs
of h = min(allocation of its two conditions); its minimum successful pairs = max(5, planned - 2).

Usage:
    pilot_python.sh -I sample_size.py                          planning table for s_pair 0.6 .. 1.8 (both backbones equal)
    pilot_python.sh -I sample_size.py edge.json flex.json      apply the rule to the intake manifests; writes design.json
Intake manifest: {"backbone": "edgegeo" | "flexgeo", "recipe_sha256", "seeds": [10 ints], "values": [10 floats],
"replacements": [...], "exclusions": [...]}.
"""
import json
import math
import sys

import numpy as np
from scipy import stats

DELTA, TARGET, FLOOR, CEIL, SE_EV, GPUH = 1.5, 0.80, 6, 14, 0.12, 7.7
UCB = math.sqrt(9 / stats.chi2.ppf(0.20, 9))

ARMS = {
    "F0": ["no_edge_features", "no_mask_attention", "no_hit_update", "null_weight_1"],
    "F1": ["feat_size", "feat_meas_unc", "feat_meas_frame", "feat_charge", "feat_time", "feat_layer"],
    "F2": ["ls_encoder", "ls_encoder_side", "ls_spacepoint", "ls_weight", "pt_weight"],
    "F3": ["no_dice", "no_matched_focal", "lovasz", "final_only", "obj_norm", "hard_example", "ce_loss_only"],
    "F3T": ["exclude_secondaries", "ignore_nontarget"],
    "F4": ["shared_cost", "sinkhorn", "quality_target", "ddq", "one_to_many", "group_detr"],
    "F5": ["denoise", "dec4", "tied_decoder", "own_attention", "own_decoding"],
    "F6": ["infonce", "hinge", "oc_aux", "influencer_aux", "bg_head", "firsthit_head"],
    "F7E": ["isab", "dyn_knn"],
    "F7F": ["gauss_kernel", "geo_bias", "mixed_rope", "head_windows", "gravnet_bias", "stratified", "vertex_eta",
            "window_1024"],
    "F8": ["lr_half", "lr_double", "no_guard"],
    "B": ["feat_meas", "feat_d1nc", "feat_d1", "no_dice_rescaled", "softmax_full", "ce_tracknorm", "pairwise",
          "hit_seeded", "hit_params", "optimizer_swap", "symmetry_aug"],
}
CONTRASTS = {
    "C": [("feat_d1", "shuffle_d1"), ("feat_d1", "feat_d1nc"), ("no_dice_rescaled", "no_dice"),
          ("softmax_full", "ce_loss_only"), ("hit_seeded", "firsthit_head"), ("ls_encoder_side", "ls_encoder"),
          ("infonce", "hinge")],
    "L": [("composite", "feat_d1nc"), ("composite", "denoise")],
}
NOT_TRAINED = {"own_decoding"}          # inference on the default checkpoints
FLEX = set(ARMS["F7F"])


def power(pairs, m, s_pair):
    se = math.sqrt(s_pair ** 2 / pairs + SE_EV ** 2)
    df, nc = pairs - 1, DELTA / se
    tc = stats.t.ppf(1 - 0.025 / m, df)
    return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def required(m, s_pair):
    for p in range(FLOOR, CEIL + 1):
        if power(p, m, s_pair) >= TARGET:
            return p
    return CEIL


def hypotheses():
    out = []
    for fam, arms in ARMS.items():
        for a in arms:
            ref = "default_flex" if a in FLEX else "default"
            out.append({"id": a, "family": fam, "conditions": [a, ref], "m": len(arms)})
    for fam, pairs in CONTRASTS.items():
        for a, b in pairs:
            out.append({"id": f"{a} - {b}", "family": fam, "conditions": [a, b], "m": len(pairs)})
    return out


def design(s_edge, s_flex):
    hyps = hypotheses()
    alloc = {}
    for h in hyps:
        s = s_flex if h["family"] == "F7F" else s_edge
        h["required"] = required(h["m"], s)
        for c in h["conditions"]:
            if not c.startswith("default"):
                alloc[c] = max(alloc.get(c, 0), h["required"])
    alloc["truth_residual"] = alloc["feat_d1"]  # diagnostic, paired with the default
    alloc["default"] = max(v for k, v in alloc.items() if k not in FLEX)
    alloc["default_repeat"] = alloc["default"]
    alloc["default_flex"] = max(alloc[a] for a in FLEX)
    for h in hyps:
        s = s_flex if h["family"] == "F7F" else s_edge
        h["planned_pairs"] = min(alloc[c] for c in h["conditions"])
        h["min_pairs"] = max(5, h["planned_pairs"] - 2)
        h["power_family"] = round(power(h["planned_pairs"], h["m"], s), 3)
        h["power_study"] = round(power(h["planned_pairs"], len(hyps), s), 3)
    runs = sum(v for k, v in alloc.items() if k not in NOT_TRAINED)
    dev_runs = 20 + 6  # development defaults (EdgeGeo, FlexGeo) and the optimizer grid
    gpuh = runs * GPUH * 1.05 + dev_runs * GPUH + 50
    return hyps, alloc, runs, gpuh


def sensitivity(hyps, s_edge, s_flex):
    """Family power at planned pairs if an arm's single-run sd is k times the default's, with correlation rho."""
    out = {}
    for k, rho in ((1.0, 0.0), (1.5, 0.0), (1.0, -0.3), (1.5, -0.3)):
        vals = []
        for h in hyps:
            s0 = (s_flex if h["family"] == "F7F" else s_edge) / math.sqrt(2)
            s = math.sqrt(s0 ** 2 + (k * s0) ** 2 - 2 * rho * k * s0 * s0)
            vals.append(power(h["planned_pairs"], h["m"], s))
        out[f"arm sd x{k}, corr {rho}"] = (round(min(vals), 2), round(float(np.median(vals)), 2))
    return out


def read_intake(path):
    data = json.load(open(path))
    seeds, values = data["seeds"], [float(v) for v in data["values"]]
    assert len(seeds) == 10 and len(values) == 10, "intake needs 10 seeds and 10 values"
    assert all(math.isfinite(v) and 0 <= v <= 100 for v in values), "values must be finite percentages"
    assert seeds == sorted(seeds) and len(set(seeds)) == 10, "seeds must be unique and in order"
    assert data.get("recipe_sha256"), "intake must name the locked recipe"
    return data["backbone"], float(np.std(values, ddof=1)), data


def report(s_edge, s_flex, write=None):
    hyps, alloc, runs, gpuh = design(s_edge, s_flex)
    fam_pow = [h["power_family"] for h in hyps]
    study_pow = [h["power_study"] for h in hyps]
    print(f"s_pair edge {s_edge:.3f} flex {s_flex:.3f}: default n {alloc['default']}, D-F n {alloc['default_flex']}, "
          f"runs {runs}, GPU-h about {gpuh:,.0f}, waves {math.ceil(runs / 112)}")
    print(f"  family power at 1.5 pt over {len(hyps)} hypotheses: min {min(fam_pow):.2f} median "
          f"{np.median(fam_pow):.2f}; study-scope power at 1.5 pt: min {min(study_pow):.2f} max {max(study_pow):.2f}")
    print(f"  sensitivity (min, median family power): {sensitivity(hyps, s_edge, s_flex)}")
    short = [h for h in hyps if h["power_family"] < TARGET]
    if short:
        print("  below 0.80 at planned pairs: " + ", ".join(f"{h['id']} ({h['planned_pairs']}, {h['power_family']})"
                                                          for h in short))
    if write:
        json.dump({"s_pair_edge": s_edge, "s_pair_flex": s_flex, "allocation": alloc, "runs": runs, "gpu_h": gpuh,
                   "hypotheses": hyps}, open(write, "w"), indent=1)


if len(sys.argv) == 3:
    s = {}
    for path in sys.argv[1:]:
        backbone, sd, _ = read_intake(path)
        s[backbone] = math.sqrt(2) * UCB * sd
        print(f"{backbone}: sigma_run {sd:.3f}, s_pair {s[backbone]:.3f}")
    report(s["edgegeo"], s["flexgeo"], write="design.json")
else:
    print(f"80% upper-bound factor, 9 df: {UCB:.4f}")
    for sp in (0.6, 0.8, 1.0, 1.2, 1.5, 1.8):
        report(sp, sp)
