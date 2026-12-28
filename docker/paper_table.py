#!/usr/bin/env python3
"""Print the scores of campaign roots next to each other: one line per cell, and per method the mean over the
roots given.

    python docker/paper_table.py ROOT [ROOT ...]

ROOT is a campaign root (it holds report/results.csv, written by `campaign-ros --resume --execute`). The columns
are the ones the paper reports: `psnr`, `ssim`, `lpips` of the common reconstruction on the cube views and
`coverage_observed_frac` (printed in percent). The paper's per-scene values are the mean over the four levels of
a scene and over three flights per cell; with the four roots of one scene, the last block of this table is the
same mean for one flight per cell. Standard library only.
"""
import csv
from pathlib import Path
import sys

COLUMNS = (('psnr', 'PSNR (dB)', 1.0, '%9.2f'), ('ssim', 'SSIM', 1.0, '%7.3f'), ('lpips', 'LPIPS', 1.0, '%7.3f'),
           ('coverage_observed_frac', 'Coverage (%)', 100.0, '%12.1f'))


def number(row, key, scale):
    try:
        return float(row[key]) * scale
    except (KeyError, TypeError, ValueError):
        return None


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    csv.field_size_limit(1 << 30)   # a row keeps long paths and messages
    rows = []
    for root in argv:
        path = Path(root) / 'report' / 'results.csv'
        if not path.is_file():
            print('%s: no report/results.csv yet (the scoring stage writes it)' % root, file=sys.stderr)
            continue
        with path.open(newline='') as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        return 1
    header = '%-18s %-5s %-28s %-11s %-11s' % ('scene', 'level', 'method', 'flight', 'scoring')
    header += ''.join(' ' + ('%' + str(len(pattern % 0.0)) + 's') % title for _, title, _, pattern in COLUMNS)
    print(header)
    per_method = {}
    for row in rows:
        values = [number(row, key, scale) for key, _, scale, _ in COLUMNS]
        line = '%-18s %-5s %-28s %-11s %-11s' % (row.get('scene', ''), row.get('condition', ''), row.get('method', ''),
                                                row.get('acquisition', ''), row.get('offline_reconstruction', ''))
        for value, (_, _, _, pattern) in zip(values, COLUMNS):
            line += ' ' + (pattern % value if value is not None else ' ' * (len(pattern % 0.0) - 1) + '-')
        print(line)
        per_method.setdefault(row.get('method', ''), []).append(values)
    if len(rows) > len(per_method):
        print('\nmean over the cells above with a value (a cell without a valid flight has none):')
        for method, cells in per_method.items():
            line = '%-18s %-5s %-28s %-23s' % ('', '', method, '%d cells' % len(cells))
            for index, (_, _, _, pattern) in enumerate(COLUMNS):
                present = [cell[index] for cell in cells if cell[index] is not None]
                line += ' ' + (pattern % (sum(present) / len(present)) if present
                               else ' ' * (len(pattern % 0.0) - 1) + '-')
            print(line)
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
