"""Task file: direct re-scores of the five chosen points (paper predictions), the contiguous-mask EdgeGeo point, then
the 45-point grids of the four MaskFormer models whose shared-scan pairs exist."""
from pathlib import Path

SPLIT = '$SCRATCH/scratch/sprint_1202/numbers/split'
OBJ = ('0.01', '0.03', '0.05', '0.1', '0.2', '0.3', '0.5', '0.7', '0.9')
MASK = ('0.3', '0.4', '0.5', '0.6', '0.7')
CELLS = [('inclusive', 0)] + [('highpt', c) for c in range(4)]
lines = []
for model in ('edgegeo', 'flexgeo', 'edgegeo_dynknn', 'window2048_continued', 'acorn'):
    for cohort, c in CELLS:
        lines.append(f'direct_{model} dir:{SPLIT}/{model}/paper chosen chosen {cohort} {c}')
for cohort, c in CELLS:
    lines.append(f'EG_ext84k_contig tag:EG_ext84k_contig 0.2 0.5 {cohort} {c}')
for tag in ('EG_ext84k', 'FG_ext84k', 'A_va_w2048_published', 'VA_69k'):
    pts = [(o, m) for o in OBJ for m in MASK]
    pts.sort(key=lambda p: (p != ('0.2', '0.5'),))
    for o, m in pts:
        for cohort, c in CELLS:
            lines.append(f'{tag} tag:{tag} {o} {m} {cohort} {c}')
Path(__file__).resolve().parents[1].joinpath('tasks.txt').write_text('\n'.join(lines) + '\n')
print(len(lines))
