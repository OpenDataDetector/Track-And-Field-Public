"""Compare generated assets with the manuscript's installed copies in paper/expected/.

`paper/expected/` holds the figures, tables and macros of the manuscript revision named in
`paper/expected/REVISION`. Every generated asset mapped in `paper/paper-assets.json` must equal its manuscript
copy: PDFs by page size and pixels at 144 dpi (metadata ignored), tables and macros byte for byte, or, for the
`normalized` comparison, after removing comments and the manuscript's `\\newtext{}`/`\\textbf{}` mark-up. The
front-page JPEG uses the `image` comparison (same size, mean pixel difference of at most 1 of 255 levels), because
JPEG bytes depend on the machine. An asset with a `known_gap` is reported but does not fail the check.

    python paper/figscripts/utils/paper_asset_identity.py --generated .artifacts/paper
"""

import argparse
import difflib
import json
import os
import re
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image


def tabular(path):
    text = Path(path).read_text()
    if text.count(r'\begin{tabular}') != 1 or text.count(r'\end{tabular}') != 1:
        raise ValueError(f'Expected exactly one tabular in {path}')
    return text[text.index(r'\begin{tabular}') : text.index(r'\end{tabular}') + len(r'\end{tabular}')]


def unwrap(text, command):
    """Remove `\\command{...}` but keep its argument (balanced braces)."""
    marker = '\\' + command + '{'
    while (start := text.find(marker)) >= 0:
        depth, end = 1, start + len(marker)
        while depth:
            depth += {'{': 1, '}': -1}.get(text[end], 0)
            end += 1
        text = text[:start] + text[start + len(marker) : end - 1] + text[end:]
    return text


def normalized(path):
    text = re.sub(r'(?<!\\)%.*', '', Path(path).read_text())
    for command in ('newtext', 'textbf'):
        text = unwrap(text, command)
    return [line.rstrip() for line in text.splitlines() if line.strip()]


def compare_file(generated, pinned, comparison):
    if comparison == 'bytes':
        return generated.read_bytes() == pinned.read_bytes()
    if comparison == 'tabular':
        return tabular(generated) == tabular(pinned)
    if comparison == 'normalized':
        return normalized(generated) == normalized(pinned)
    if comparison == 'image':  # JPEG bytes depend on the machine: same size and at most 1 of 255 levels mean difference
        a, b = (np.asarray(Image.open(path).convert('RGB'), dtype=float) for path in (generated, pinned))
        return a.shape == b.shape and np.abs(a - b).mean() <= 1
    if comparison != 'pdf':
        raise ValueError(f'Unknown comparison: {comparison}')
    with pymupdf.open(generated) as first, pymupdf.open(pinned) as second:
        if len(first) != len(second):
            return False
        for left, right in zip(first, second, strict=True):
            if left.rect != right.rect:
                return False
            a, b = left.get_pixmap(dpi=144), right.get_pixmap(dpi=144)
            if (a.width, a.height, a.samples) != (b.width, b.height, b.samples):
                return False
    return True


def relative(value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Expected relative asset path: {value}')
    return path


def verify_assets(generated, expected, manifest, output, revision='unknown'):
    output.mkdir(parents=True, exist_ok=True)
    mapped = [item['generated'] for item in manifest['assets']]
    if len(mapped) != len(set(mapped)) or set(mapped) & manifest['excluded'].keys():
        raise ValueError('Duplicate asset mappings or overlapping exclusions')
    actual = {str(p.relative_to(generated)) for p in generated.rglob('*') if p.is_file()}
    result = dict(
        paper_revision=revision,
        pdf_dpi=144,
        assets=[],
        unmapped_outputs=sorted(actual - set(mapped) - manifest['excluded'].keys()),
        excluded=manifest['excluded'],
    )
    for item in manifest['assets']:
        row = dict(item)
        source = generated / relative(item['generated'])
        target = expected / relative(item['paper'])
        try:
            if not source.is_file():
                raise ValueError('Generated asset is missing')
            if not target.is_file():
                raise ValueError('Manuscript copy is missing from paper/expected')
            equal = compare_file(source, target, item['comparison'])
            row['status'] = 'identical' if equal else ('known gap' if item.get('known_gap') else 'different')
            if not equal:
                evidence = output / 'differences' / relative(item['generated'])
                evidence.parent.mkdir(parents=True, exist_ok=True)
                if item['comparison'] == 'pdf':
                    for label, path in [('generated', source), ('expected', target)]:
                        with pymupdf.open(path) as document:
                            for number, page in enumerate(document):
                                page.get_pixmap(dpi=144).save(f'{evidence}.{label}.{number + 1}.png')
                elif item['comparison'] != 'image':
                    old, new = target.read_text(), source.read_text()
                    evidence.with_suffix('.diff').write_text(
                        ''.join(
                            difflib.unified_diff(
                                old.splitlines(keepends=True),
                                new.splitlines(keepends=True),
                                fromfile=f'expected/{item["paper"]}',
                                tofile=f'generated/{item["generated"]}',
                            )
                        )
                    )
        except (OSError, ValueError, RuntimeError) as error:
            row.update(status='error', detail=str(error))
        result['assets'].append(row)
    result['identical'] = (
        bool(result['assets'])
        and not result['unmapped_outputs']
        and all(row['status'] in ('identical', 'known gap') for row in result['assets'])
    )
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = [
        '# Paper asset identity',
        '',
        f'Manuscript revision: `{revision}`',
        '',
        f'Result: {"PASS" if result["identical"] else "FAIL"}',
        '',
        'PDFs: exact page dimensions and pixels at 144 dpi; PDF metadata ignored. Photos: pixels within a tolerance.',
        'Tables and macros: exact bytes, or exact lines after removing comments and mark-up (normalized).',
        '',
        '| Generated asset | Manuscript asset | Status |',
        '|---|---|---|',
    ]
    lines.extend(f'| {row["generated"]} | {row["paper"]} | {row["status"]} |' for row in result['assets'])
    lines.extend(['', f'Unmapped outputs: {result["unmapped_outputs"]}'])
    gaps = [row for row in result['assets'] if row['status'] == 'known gap']
    if gaps:
        lines.extend(['', 'Known gaps:'] + [f'- {row["paper"]}: {row["known_gap"]}' for row in gaps])
    summary = '\n'.join(lines) + '\n'
    (output / 'report.md').write_text(summary)
    return result


def main():
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--generated', type=Path, default=Path('.artifacts/paper'))
    parser.add_argument('--expected', type=Path, default=root / 'paper/expected')
    parser.add_argument('--output', type=Path, default=Path('.artifacts/paper-identity'))
    args = parser.parse_args()
    manifest = json.loads((root / 'paper/paper-assets.json').read_text())
    revision_file = args.expected / 'REVISION'
    revision = revision_file.read_text().strip() if revision_file.is_file() else 'unknown'
    result = verify_assets(args.generated, args.expected, manifest, args.output, revision)
    summary = (args.output / 'report.md').read_text()
    print(summary)
    if path := os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(path).open('a') as handle:
            handle.write(summary)
    return int(not result['identical'])


if __name__ == '__main__':
    raise SystemExit(main())
