"""Audit signed components and paired reruns using CSVs only, without inference.

The saved marginals determine weighted hits and the minimum possible TV.
They do not determine the two sets' intersection. We check feasibility of
the recorded TV and derive its bound, without claiming to reconstruct it.
"""
import argparse
import csv
import math
import re
from collections import Counter
from itertools import product
from pathlib import Path

ARMS = ('discovery', 'checkpoint')
PANELS = ('cifar10', 'eurosat', 'stl10')
DRAWS = range(-1, 19)
EPS = 1e-10


def close(x, y):
    assert abs(float(x) - y) < EPS, (x, y)


def score(row, prefix, k, total, n, m):
    """Derive TP, FP and J from class counts in all three cutoff regions."""
    def value(key):
        return row[prefix + key]
    top, hit, tied, tiedhit, slots = map(lambda key: int(value(key)),
                                       ('above', 'above_tp', 'ties', 'tied_tp', 'tie_slots'))
    low, lowhit = n - top - tied, m - hit - tiedhit
    assert 0 <= hit <= top and 0 <= tiedhit <= tied and 0 <= lowhit <= low
    assert 0 <= slots == k - top <= tied and k <= total <= n
    if not prefix and row['metric'] == 'j':
        assert top == total and low == 0 and float(value('cutoff')) == 0
    elif k:
        assert slots and math.isfinite(float(value('cutoff')))
    else:
        assert value('cutoff') in ('', None) and tied == 0
    frac = slots / tied if tied else 0
    pool = (total-k) / (n-k) if k != n else 0
    close(value('tie_weight'), frac)
    close(value('fill_weight'), pool)
    weight = frac + (1-frac)*pool
    tp = hit + tiedhit * weight + lowhit * pool
    fp = top-hit + (tied-tiedhit)*weight + (low-lowhit)*pool
    close(value('tp'), tp)
    close(value('fp'), fp)
    close(tp + fp, total)
    return tp/m - fp/(n-m)


def measure(row, m):
    n = 10*m
    assert (int(row['n']), int(row['m'])) == (n, m)
    r, tp = int(row['positives']), int(row['positive_tp'])
    assert 0 <= tp <= m and 0 <= r-tp <= n-m
    total = r if row['metric'] == 'j' else m
    k = min(total, r)
    assert (int(row['budget']), int(row['raw_k'])) == (total, k)
    actual = score(row, '', total, total, n, m)
    shadow = score(row, 'raw_', k, total, n, m)
    if r < total or row['metric'] == 'j':
        assert int(row['above']) == r and int(row['above_tp']) == tp
    else:
        assert float(row['cutoff']) > 0
        remaining = r - int(row['above']) - int(row['ties'])
        assert 0 <= tp - int(row['above_tp']) - int(row['tied_tp']) <= remaining
    if r <= total:
        expected = tp / m - (r - tp)/(n-m)
        if r < total:
            expected *= (n-m)/(n-r)
        close(actual, expected)
    tv = float(row['tv'])
    assert 0 <= tv <= min(total, n-total) + EPS
    bound = tv*n/(m*(n-m))
    assert abs(actual-shadow) <= bound + EPS
    for field, val in zip(('actual','reference','gap','bound'),
                          (actual,shadow,actual-shadow,bound)):
        close(row[field], val)
    return actual, shadow, bound


def group(s, details, m):
    a, b = map(int, (s['a'], s['b']))
    assert 0 <= a < 49152 and 0 <= b < 49152 and int(s['replaced']) == int(a != b)
    for i, d in enumerate(details):
        assert (int(d['a']), int(d['b']), int(d['feature'])) == (a,b,(a,b)[i%2])
    aa, ab, ba, bb = [measure(d, m) for d in details]
    for i, j in [(0,2), (1,3)]:
        if details[i]['raw_k'] == details[j]['raw_k'] and details[i]['budget'] == details[j]['budget']:
            close(float(details[i]['reference']), float(details[j]['reference']))
    if a == b:
        for i in (0, 2):
            for f in ('actual','reference','positives','tv'):
                close(details[i][f], float(details[i+1][f]))
    delta = bb[0] - aa[0]
    within = ((bb[0] + ba[0]) - (ab[0] + aa[0])) / 2
    rate = ((bb[1] + ba[1]) - (ab[1] + aa[1])) / 2
    parts = delta-within, rate, within-rate
    limit = sum(x[2] for x in (aa,ab,ba,bb))/2
    assert abs(parts[2]) <= limit + EPS
    cancel = min(sum(max(t,0) for t in parts), sum(max(-t,0) for t in parts))
    for f, z in zip(('score_a','score_b','delta','replacement','rate','residual',
                     'residual_bound','cancellation'), (aa[0],bb[0],delta,*parts,limit,cancel)):
        close(s[f], z)


def audit(root, token, panel, layer):
    old, new = root/('rev'+token), root/('switch'+token)
    m = 250 if panel == 'stl10' else 500
    assert (new/(panel+'_split.csv')).read_bytes() == (old/(panel+'_split.csv')).read_bytes()
    def read(base, suffix, fields):
        index = {}
        with (base/f'{panel}_{layer}_{suffix}.csv').open(newline='') as stream:
            for r in csv.DictReader(stream):
                i = int(r['draw'])
                seed = 20480300 + 100000*(token=='patch') + 1000*layer + 100*PANELS.index(panel) + i
                assert (r['token'],r['panel'],int(r['layer'])) == (token,panel,layer)
                assert i in DRAWS and int(r['seed']) == (seed if i >= 0 else -1)
                key = (i,) + tuple(r[f] for f in fields.split())
                assert key not in index, key
                index[key] = r
        return index
    hashes = read(new, 'recheck', '')
    banks = read(old, 'banks', 'arm')
    original = read(old, 'scores', 'metric target arm')
    summary = read(new, 'contrast', 'metric target')
    details = read(new, 'detail', 'metric target arm origin')
    assert (len(hashes), len(summary), len(details)) == (20, 400, 1600)
    stats = Counter()
    drift = set()
    for i, arm in product(DRAWS, ARMS):
        for suffix, name in [('indices','ids_hash'),('values','values_hash')]:
            value = hashes[i,][arm+'_'+suffix]
            assert re.fullmatch('[a-f0-9]{64}', value)
            if value != banks[i,arm][name]:
                stats[suffix+'_mismatches'] += 1
                drift.add((i,arm))
    for key in product(DRAWS, ('j','fixed'), map(str,range(10))):
        s = summary[key]
        rows = [details[key+(arm,origin)] for arm,origin in product(ARMS,repeat=2)]
        group(s, rows, m)
        for arm, d in zip(ARMS, (rows[0], rows[3])):
            r = original[key+(arm,)]
            err = abs(float(d['actual']) - float(r['test']))
            changed = r['feature'] != d['feature']
            counts = (r['test_positives'], r['test_tp']) != (d['positives'],d['positive_tp'])
            if err > EPS or changed or counts:
                assert (key[0],arm) in drift, ('Endpoint differs despite equal hashes', key, arm)
                stats['endpoint_changes'] += 1
                stats['winner_changes'] += changed
                stats['max_error'] = max(stats['max_error'],err)
    print(token,panel,layer,'400 contrasts OK.', dict(stats) if drift else 'Exact replay.')
    return stats


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--only', choices=('cls','patch'))
    args = parser.parse_args()
    cells = list(product([args.only] if args.only else ('cls','patch'), PANELS, (2,5,8,11)))
    changed = [cell for cell in cells if audit(args.results,*cell)]
    print(len(cells)*400,'verified contrasts across',len(cells),'cells.')
    if changed:
        raise SystemExit(f'Replay differs in {len(changed)} cells. Investigate backend, input or hardware differences.')
