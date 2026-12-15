"""Generate macros/text_numbers.tex: the numbers quoted in the paper text from the window-cost, training-cost,
dynamic-kNN, GPU-profile, CKF shared-hit and neighbourhood results under paper/results.

  python paper/plot.py text_macros --output-dir .artifacts/paper

Reads only committed files (collect_paper_numbers.py condenses them from the run root). Every macro is preceded by
a comment naming its file and the quantity.
"""

import argparse
import csv
import json
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / 'results'
GPUS_PER_TRAINING = 4
LOG_EVERY = 50  # updates between timing rows in metrics.jsonl


def fixed(value, digits=0):
    """Half-up rounding, so 204.5 GPU-hours read 205 and 82.504 ms reads 83."""
    quantum = Decimal(1).scaleb(-digits)
    text = str(Decimal(repr(value)).quantize(quantum, rounding=ROUND_HALF_UP))
    whole, _, frac = text.partition('.')
    whole = f'{int(whole):,}'.replace(',', '{,}') if abs(int(whole)) >= 10000 else whole
    return whole + (f'.{frac}' if frac else '')


def about(value):
    """Two significant figures, for "about" GPU-hours (562.9 -> 560, 277.4 -> 280)."""
    number = Decimal(repr(value))
    exponent = number.adjusted() - 1
    rounded = number.scaleb(-exponent).quantize(Decimal(1), rounding=ROUND_HALF_UP).scaleb(exponent)
    if rounded.adjusted() > number.adjusted():  # 0.995 -> 1.0, 99.5 -> 100
        exponent += 1
    return fixed(float(rounded), max(0, -exponent))


def read_csv(path):
    with open(path) as stream:
        return list(csv.DictReader(stream))


def median_seconds(rows, config, mode='train'):
    values = [float(r['seconds']) for r in rows if r['config'] == config and r['mode'] == mode]
    if not values:
        raise ValueError(f'No {mode} rows for {config}')
    return statistics.median(values)


def peak(rows, config, mode='train'):
    return max(float(r['peak_gb']) for r in rows if r['config'] == config and r['mode'] == mode)


def percent_more(a, b):
    return 100 * (a / b - 1)


def window_cost(results):
    folder = results / 'window-cost'
    steps = read_csv(folder / 'tracker-steps.csv')
    default = percent_more(median_seconds(steps, 'va_pub_w16384'), median_seconds(steps, 'va_pub_w512'))
    contiguous = percent_more(
        median_seconds(steps, 'va_pub_w16384_contig'), median_seconds(steps, 'va_pub_w512_contig')
    )
    memory = max(
        abs(percent_more(peak(steps, f'va_pub_w16384{s}'), peak(steps, f'va_pub_w512{s}'))) for s in ('', '_contig')
    )
    filters = {r['config']: r for r in read_csv(folder / 'filter-steps.csv')}
    filter_step = percent_more(
        float(filters['f_pub_w4096']['train_step_s']), float(filters['f_pub_w1024']['train_step_s'])
    )
    reach = {(r['filter'], int(r['window'])): r for r in read_csv(folder / 'reach.csv') if r['layers'] == '1'}
    out = [
        (
            'tracker-steps.csv: median one-A100 training step, published filter, window 16,384 vs 512, default masks',
            'WindowStepIncreaseDefaultPercent',
            fixed(default),
        ),
        (
            'tracker-steps.csv: the same with contiguous decoder masks',
            'WindowStepIncreaseContiguousPercent',
            fixed(contiguous),
        ),
        (
            'tracker-steps.csv: larger of the two increases ("at most")',
            'WindowStepIncreaseMaxPercent',
            fixed(max(default, contiguous)),
        ),
        (
            'tracker-steps.csv: largest change of the peak training memory, window 16,384 vs 512 (both mask layouts)',
            'WindowPeakMemoryChangePercent',
            fixed(memory, 1),
        ),
        (
            'filter-steps.csv: median hit-filter training step, window 4,096 vs the published 1,024',
            'FilterWindowStepIncreasePercent',
            fixed(filter_step),
        ),
    ]
    for (name, window), macro in (
        (('published', 512), 'ReachPublishedNarrow'),
        (('published', 2048), 'ReachPublishedWide'),
        (('published', 4096), 'ReachPublishedWider'),
        (('edge', 4096), 'ReachEdgeWider'),
    ):
        row = reach[(name, window)]
        out.append(
            (
                f"reach.csv: mean one-layer reach, {name} filter, window {window}, {row['events']} dev events",
                f'{macro}Percent',
                fixed(100 * float(row['mean'])),
            )
        )
    return out


def chain_hours(rows, chain):
    """GPU-hours of a chain of run segments: sum of step_seconds x updates since the previous logged step x 4 GPUs."""
    total, previous = 0.0, 0
    for run, lo, hi in chain:
        if previous != lo:
            raise ValueError(f'Segment {run} starts after {lo}, but the previous timing row is at {previous}')
        for r in rows:
            step = int(r['step'])
            if r['run'] == run and lo < step <= hi and step > previous:
                if step - previous != LOG_EVERY:
                    raise ValueError(f'{run}: timing rows {previous} and {step} are not {LOG_EVERY} updates apart')
                total += float(r['step_seconds']) * (step - previous)
                previous = step
        if previous != hi:
            raise ValueError(f'Segment {run} ends at {previous}, expected {hi}')
    return total * GPUS_PER_TRAINING / 3600


CHAINS = {
    'EdgeGeo': [('pl_eg_pu200_bg2_s42', 0, 63000), ('pl_eg_pu200_ext84k', 63000, 84000)],
    'FlexGeo': [('pl_fg_pu200_bg2_s42', 0, 63000), ('pl_fg_pu200_ext84k', 63000, 84000)],
    'FlexGeoEdgeFilter': [('pl_fg_pu200_bg2_s42', 0, 63000), ('pl_fg_pu200_ft_edgefilter', 63000, 84000)],
    'MaskFormerNarrow': [('pl_va_pu200_bg2_s42', 0, 69000)],
    'MaskFormer': [
        ('pl_va_pu200_bg2_s42', 0, 49000),
        ('pl_va_pu200_bg2_s42_w2048', 49000, 63000),
        ('pl_va_pu200_w2048_ft_published', 63000, 84000),
    ],
}


def training_cost(results):
    folder = results / 'training-cost'
    rows = read_csv(folder / 'logged-step-seconds.csv')
    out = []
    for tag, chain in CHAINS.items():
        hours = chain_hours(rows, chain)
        lineage = ' + '.join(f'{run} ({lo}, {hi}]' for run, lo, hi in chain)
        out.append(
            (
                f'logged-step-seconds.csv: summed logged update time x 4 A100, {lineage}',
                f'{tag}LoggedGPUHours',
                fixed(hours, 1),
            )
        )
        out.append(
            (
                f'logged-step-seconds.csv: {tag} summed logged update time, two significant figures',
                f'{tag}LoggedGPUHoursAbout',
                about(hours),
            )
        )
    jobs = read_csv(folder / 'w2048-84k-ledger-jobs.csv')
    total = 0.0
    for key, macro in (
        ('parent_0_49000', 'MaskFormerLedgerGPUHoursNarrowPart'),
        ('w2048_49000_63000', 'MaskFormerLedgerGPUHoursWidePart'),
        ('ft_published_63000_84000', 'MaskFormerLedgerGPUHoursContinuation'),
    ):
        seconds = [float(j['allocation_seconds']) for j in jobs if j['segment'] == key]
        hours = GPUS_PER_TRAINING * sum(seconds) / 3600
        total += hours
        out.append(
            (
                f'w2048-84k-ledger-jobs.csv: {key}, {len(seconds)} jobs, 4 GPUs x sacct allocation time',
                macro,
                fixed(hours),
            )
        )
    out.append(
        (
            'w2048-84k-ledger-jobs.csv: sum of the three segments (compute.gpu_hours of the lock record)',
            'MaskFormerLedgerGPUHours',
            fixed(total, 1),
        )
    )
    return out


def dynknn(results):
    folder = results / 'dynknn'
    steps = read_csv(folder / 'cost-steps.csv')

    def per_event(config):
        rows = [r for r in steps if r['config'] == config and r['mode'] == 'train']
        events = {r['event_id']: float(r['seconds']) for r in rows}
        if not rows or len(events) != len(rows):
            raise ValueError(f'{config}: missing or repeated events')
        return events

    def paired(a, b):
        ea, eb = per_event(a), per_event(b)
        if set(ea) != set(eb):
            raise ValueError(f'{a} and {b} cover different events')
        return 100 * statistics.median(ea[e] / eb[e] - 1 for e in sorted(ea)), len(ea)

    (default, n_events), (contiguous, _) = (
        paired('dynknn_default', 'plain_default'),
        paired('dynknn_contig', 'plain_contig'),
    )
    latency = json.loads((folder / 'cost-latency.json').read_text())
    knn = latency['infer_dynknn_contiguous']['summary_ms']['median_ms']
    plain = latency['infer_plain_contiguous']['summary_ms']['median_ms']
    pairs = json.loads((folder / 'knn-pairs.json').read_text())
    added = {k: v for k, v in pairs['layers'].items() if k != '0'}
    shares = {k: 100 * v['same_particle'] / v['pairs'] for k, v in added.items()}
    last = max(added, key=int)
    mm = pairs['module_map_consecutive_target_hits']
    swaps = json.loads((folder / 'knn-swaps.json').read_text())

    def tight(tag):
        row = swaps[tag]['technical/tight/efficiency']
        return 100 * row['accepted'] / row['total']

    blocks = json.loads((folder / 'knn-search-blocks.json').read_text())
    volume = sum(sum(n * n for n in e['volume_hits']) for e in blocks.values()) / sum(
        e['hits'] ** 2 for e in blocks.values()
    )
    gain = tight('knn') - tight('plain25k_none')
    same_share = (tight('knn') - tight('knn_diff')) / gain
    last_share = (tight('knn') - tight('knn_no10')) / gain
    return [
        (
            f'cost-steps.csv: median paired training-step increase with the kNN, default decoder masks ({n_events} events)',
            'DynKnnStepIncreaseDefaultPercent',
            fixed(default),
        ),
        (
            'cost-steps.csv: the same with contiguous decoder masks',
            'DynKnnStepIncreaseContiguousPercent',
            fixed(contiguous),
        ),
        (
            'cost-latency.json: compiled A100 tracker median, EdgeGeo + dynamic kNN, contiguous masks',
            'DynKnnTrackerLatencyMs',
            fixed(knn),
        ),
        ('cost-latency.json: the same run, EdgeGeo without the kNN', 'DynKnnPlainTrackerLatencyMs', fixed(plain)),
        ('cost-latency.json: ratio of the two medians', 'DynKnnTrackerLatencyRatio', fixed(knn / plain, 1)),
        ('knn-pairs.json: development events of the kNN inspection', 'KnnInspectionEvents', str(pairs['events'])),
        (
            'knn-pairs.json: smallest share of added pairs joining different particles (over searches)',
            'KnnAddedDifferentMinPercent',
            fixed(100 - max(shares.values()), 1),
        ),
        (
            'knn-pairs.json: largest share of added pairs joining different particles',
            'KnnAddedDifferentMaxPercent',
            fixed(100 - min(shares.values()), 1),
        ),
        (
            f'knn-pairs.json: same-particle share of the added pairs in the last search (layer {last})',
            'KnnLastSearchSamePercent',
            fixed(shares[last], 1),
        ),
        (
            f"knn-pairs.json: consecutive kept hits of target particles joined by the module map ({mm['events']} events)",
            'ModuleMapConsecutivePercent',
            fixed(100 * mm['joined'] / mm['pairs'], 1),
        ),
        ('knn-swaps.json: technical tight efficiency, kNN as trained', 'KnnSwapAllTightEff', fixed(tight('knn'), 1)),
        ('knn-swaps.json: same-particle kNN pairs removed', 'KnnSwapNoSameTightEff', fixed(tight('knn_diff'), 1)),
        ('knn-swaps.json: only the same-particle kNN pairs', 'KnnSwapOnlySameTightEff', fixed(tight('knn_same'))),
        (
            'knn-swaps.json: share of the kNN gain over the model without kNN that is lost without the same-particle pairs',
            'KnnSameParticleGainSharePercent',
            fixed(100 * same_share),
        ),
        (
            'knn-swaps.json: share of the same gain lost when the layer-10 search is skipped (changes other pairs too)',
            'KnnNoLastSearchGainSharePercent',
            fixed(100 * last_share),
        ),
        (
            'knn-search-blocks.json: pairwise comparisons of a search within each detector volume, relative to dense',
            'KnnVolumeSearchComparisonsPercent',
            fixed(100 * volume),
        ),
        (
            'knn-swaps.json: technical tight efficiency with the search restricted to the detector volume',
            'KnnVolumeSearchTightEff',
            fixed(tight('knn_within_vol'), 1),
        ),
    ]


def gpu_profile(results):
    record = json.loads((results / 'gpu-profile/gnn-a100-profile.json').read_text())
    bf16 = record['modes']['bf16']
    forwards = bf16['measured_forwards']
    scatter = [k for k in bf16['kernels'] if 'scatter_gather' in k['name'] and 'BFloat16' in k['name']]
    if len(scatter) != 1:
        raise ValueError('Expected one bf16 ATen scatter kernel')
    return [
        (
            'gnn-a100-profile.json: bf16 ATen scatter-add kernel time per forward (nsys NVTX ranges: 6 events x 3 forwards)',
            'GNNScatterKernelMs',
            fixed(scatter[0]['total_ns'] / forwards / 1e6),
        ),
        (
            'gnn-a100-profile.json: all kernel time per forward under bf16 autocast',
            'GNNBfKernelMs',
            fixed(sum(k['total_ns'] for k in bf16['kernels']) / forwards / 1e6),
        ),
        (
            'gnn-a100-profile.json: latency-suite median without autocast (TF32, 32 events)',
            'GNNNoAutocastMs',
            fixed(record['modes']['tf32']['suite_summary_ms']['median_ms']),
        ),
    ]


def shared_hits(results):
    record = json.loads((results / 'shared-hits/ckf-shared-hits.json').read_text())
    out = []
    for cohort, tag in (('detailed', 'CKF'), ('paper1000', 'CKFPaperThousand')):
        rows = list(record['cohorts'][cohort].values())
        hits, shared, _, tracks, with_shared = (sum(r[i] for r in rows) for i in range(5))
        out.append(
            (
                f'ckf-shared-hits.json: {cohort} cohort ({len(rows)} events), shared share of hits on tracks',
                f'{tag}SharedHitPercent',
                fixed(100 * shared / hits, 2),
            )
        )
        out.append(
            (
                f'ckf-shared-hits.json: {cohort} cohort, share of tracks with a shared hit',
                f'{tag}TracksWithSharedHitPercent',
                fixed(100 * with_shared / tracks),
            )
        )
    return out


def neighbourhoods(results):
    record = json.loads((results / 'neighbourhoods/neighbourhoods.json').read_text())
    n = record['neighbourhoods']
    # keys and track_hits_inside include the query hit (Fig. neighbourhoods caption).
    return [
        ('neighbourhoods.json: hits of the query particle', 'NbhdTrackHits', str(record['track_hits'])),
        (
            'neighbourhoods.json: hits in the rank window (including the query hit)',
            'NbhdWindowHits',
            str(n['window']['keys']),
        ),
        ('neighbourhoods.json: hits in the band', 'NbhdBandHits', str(n['band']['keys'])),
        (
            'neighbourhoods.json: other hits of the particle in the rank window',
            'NbhdWindowOther',
            str(n['window']['track_hits_inside'] - 1),
        ),
        (
            'neighbourhoods.json: other hits of the particle in the band',
            'NbhdBandOther',
            str(n['band']['track_hits_inside'] - 1),
        ),
        (
            'neighbourhoods.json: hits in the FlexGeo box (including the query hit)',
            'NbhdBoxHits',
            str(n['box']['keys']),
        ),
        (
            'neighbourhoods.json: other hits of the particle in the box',
            'NbhdBoxOther',
            str(n['box']['track_hits_inside'] - 1),
        ),
        (
            'neighbourhoods.json: module-map neighbours of the query hit',
            'NbhdGraphNeighbours',
            str(n['graph']['keys'] - 1),
        ),
        (
            'neighbourhoods.json: module-map neighbours from the query particle',
            'NbhdGraphOther',
            str(n['graph']['track_hits_inside'] - 1),
        ),
    ]


SECTIONS = (window_cost, training_cost, dynknn, gpu_profile, shared_hits, neighbourhoods)


def macros(results=RESULTS):
    """[(comment, name, value)] of every section, in file order."""
    return [entry for section in SECTIONS for entry in section(results)]


def render(entries):
    lines = ['% Generated by text_macros.py from paper/results; do not edit.']
    for comment, name, value in entries:
        lines.append(f'% {comment}')
        lines.append(rf'\newcommand{{\{name}}}{{{value}}}')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir / 'macros'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'text_numbers.tex').write_text(render(macros(args.results)))
    print('wrote', output / 'text_numbers.tex')


if __name__ == '__main__':
    main()
