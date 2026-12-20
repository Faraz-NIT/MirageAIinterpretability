"""Feature audit for world_{seed}.npz. See audit.md for estimands."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

CONTROLS = ("frozen_decoder", "frozen_encoder", "untrained")
METHODS = ("learned",) + CONTROLS
TESTS = ("auc", "twin", "margin", "stability")
WIDTH, K = 512, 16
MIN_ACTIVE = 5


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def normalize(x, tr):
    x = x.astype(np.float64)
    mu = x[tr].mean(0)
    scale = np.sqrt(np.mean((x[tr] - mu)**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid train RMS")
    return ((x - mu) / scale).astype('f'), mu, scale


def fit(x, tr, method, run, epochs, vision_seed):
    import torch
    dev = x.device
    rng = torch.Generator(device="cpu").manual_seed(17001 + 100 * vision_seed + run)
    initial = torch.nn.functional.normalize(torch.randn(WIDTH, 64, generator=rng), dim=1)
    enc = method in ("learned", "frozen_decoder")
    dec = method in ("learned", "frozen_encoder")
    e = initial.T.contiguous().to(dev).requires_grad_(enc)
    d = initial.clone().to(dev).requires_grad_(dec)
    bias = torch.zeros(WIDTH, device=dev, requires_grad=enc)

    def codes(z):
        val, idx = (z @ e + bias).topk(K, dim=1)
        return z.new_zeros(len(z), WIDTH).scatter(1, idx, val.relu())

    data = x[torch.as_tensor(tr, device=dev)]
    steps = 0
    if enc or dec:
        opt = torch.optim.Adam([p for p in (e, bias, d) if p.requires_grad], lr=.003)
        for _ in range(epochs):
            order = torch.randperm(len(data), generator=rng).to(dev)
            for batch in data[order].split(128):
                opt.zero_grad(set_to_none=True)
                loss = (codes(batch) @ d - batch).square().mean()
                loss.backward()
                opt.step()
                if dec:
                    with torch.no_grad():
                        d.div_(d.norm(dim=1, keepdim=True).clamp_min(1e-12))
                steps += 1
    with torch.no_grad():
        return codes(x).cpu().numpy(), d.cpu().numpy(), steps


def auc(h, targets):
    """Columns of h against columns of one-hot targets, midranks for ties."""
    n = targets.sum(0).astype(float)
    if np.any((n == 0) | (n == len(h))):
        raise ValueError("Every class needs positives and negatives")
    return (rankdata(h, axis=0).T @ targets - n*(n+1)/2) / (n*(len(h)-n))


def pairs(y):
    result = []
    for f in range(y.shape[1]):
        _, group = np.unique(np.delete(y, f, axis=1), axis=0, return_inverse=True)
        group = group.ravel()
        i, j = np.nonzero(np.triu(group[:, None] == group, 1))
        if not len(i):
            raise ValueError("No exact twins for factor %d" % f)
        result.append((i, j))
    return result


def true_margin(logits, truth):
    rows = np.arange(len(truth))
    own = logits[rows, truth].copy()
    logits[rows, truth] = -np.inf
    return own - logits.max(1)


def effect(h, projection, logits, y, offsets, bound, factors, targets):
    # Removing a zero code changes no logits. Include these zeros in denominators.
    i, j = np.nonzero(h)
    keep = targets[i, bound[j]].astype(bool)
    i, j = i[keep], j[keep]
    counts = targets.sum(0)[bound]
    own = np.zeros(h.shape[1])
    other = own.copy()
    for f, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        z = logits[:, a:b]
        before = true_margin(z.copy(), y[:, f])
        after = true_margin(z[i] - h[i, j, None] * projection[j, a:b], y[i, f])
        delta = before[i] - after
        signed = np.bincount(j, delta, minlength=len(own)) / counts
        absolute = np.bincount(j, abs(delta), minlength=len(own)) / counts
        own[factors == f] = signed[factors == f]
        other = np.maximum(other, np.where(factors == f, 0, absolute))
    return own, other


def match(ds):
    runs, width, _ = ds.shape
    idx = np.full((runs, runs, width), -1, dtype=int)
    sim = np.full(idx.shape, np.nan)
    for r in range(runs):
        for s in range(r):
            cos = np.clip(ds[r] @ ds[s].T, -1, 1)
            a, b = linear_sum_assignment(-cos)
            idx[r, s, a], idx[s, r, b] = b, a
            sim[r, s, a] = sim[s, r, b] = cos[a, b]
    return idx, sim


def probe(key, disc, test, eligible, labels, rows):
    strength = np.where(eligible[:, None], abs(disc - .5), -1)
    j = strength.argmax(0)
    scores = []
    for c, (name, level) in enumerate(labels):
        k = int(j[c]) if eligible.any() else -1
        direction = (1 if disc[k,c] >= .5 else -1) if k >= 0 else 0
        score = .5 + direction*(test[k,c]-.5)
        rows.append(dict(**key, factor=name, level=level, feature=k, direction=direction,
                         discovery=.5+direction*(disc[k,c]-.5), auc=score, adjusted=2*score-1))
        scores.append(score)
    return np.mean(scores)


def evaluate(h, d, logits, projection, context, stability):
    y, targets, offsets, tw, di, te = context
    counts = (h[di] > 0).sum(0)
    eligible = (counts >= MIN_ACTIVE) & (np.ptp(h[di], axis=0) > 0)
    disc, test = auc(h[di], targets[di]), auc(h[te], targets[te])
    bound = disc.argmax(1)
    f = np.searchsorted(offsets[1:], bound, side='right')
    ht = h[te]
    changes = np.array([abs(ht[i]-ht[j]).mean(0, dtype=float) for i,j in tw])
    j = np.arange(len(d))
    total = changes.sum(0)
    select = np.divide(changes[f,j], total, out=np.zeros_like(total), where=total>0)
    own, other = effect(ht, projection, logits[te], y[te], offsets, bound, f, targets[te])
    scores = np.column_stack((test[j,bound], select, np.maximum(0, own-other), stability))
    return eligible, bound, scores, disc, test, counts, changes, own, other


def load_world(path):
    with np.load(path, allow_pickle=False) as z:
        y, split, names, x, x0, w, b = [z[k] for k in ('y','split','names','X','X0','W','b')]
    if (y.shape != (3072,6) or x.shape != (3072,64) or x0.shape != x.shape
            or w.shape != (64,23) or b.shape != (23,) or split.shape != (3072,)
            or not np.isin(split,[0,1,2]).all() or not (split==0).any()
            or not np.array_equal(y, np.indices((4,4,3,4,4,4)).reshape(6,-1).T)
            or not all(np.isfinite(v).all() for v in (x,x0,w,b))):
        raise ValueError(f"Invalid world arrays in {path}")
    return y, split, names.astype(str).tolist(), x, x0, w, b


def audit_seed(args, seed, tables, records, reference):
    import torch
    y, split, names, raw, x0, w, b = load_world(args.world / f"world_{seed}.npz")
    if reference is not None and not np.array_equal(reference, split):
        raise ValueError("World splits differ")
    tr, di, te = [np.flatnonzero(split == i) for i in range(3)]
    offsets = np.r_[0, np.cumsum(y.max(0)+1)]
    labels = [(name, c) for name, n in zip(names, np.diff(offsets)) for c in range(n)]
    targets = np.concatenate([np.eye(n)[y[:,f]] for f,n in enumerate(np.diff(offsets))], 1)
    tw = pairs(y[te])
    context = y, targets, offsets, tw, di, te
    for name, (i, _) in zip(names, tw):
        tables['pairs'].append(dict(seed=seed, factor=name, pairs=len(i), train=len(tr),
                                    discovery=len(di), test=len(te)))
    x, mu, scale = normalize(raw, tr)
    xt = torch.from_numpy(x).to(args.device)
    logits = raw.astype(float) @ w + b
    for method, h in [('X',x), ('X0', normalize(x0,tr)[0])]:
        key = dict(seed=seed, method=method, run=-1)
        score = probe(key, auc(h[di],targets[di]), auc(h[te],targets[te]),
                      np.ptp(h[di],axis=0)>0, labels, tables['probes'])
        tables['baselines'].append(dict(**key, probe=score, adjusted=2*score-1))
    for method in [*args.methods, 'oracle']:
        oracle = method == 'oracle'
        fits = ([(targets, np.eye(len(labels)), 0)] if oracle else
                [fit(xt,tr,method,r,args.epochs,seed) for r in range(args.runs)])
        idx, sim = match(np.stack([v[1] for v in fits]))
        for r, (h,d,steps) in enumerate(fits):
            if not np.isfinite(h).all() or not np.isfinite(d).all():
                raise ValueError(f"Nonfinite SAE {seed} {method} {r}")
            key = dict(seed=seed, method=method, run=r)
            stability = (np.ones(len(d)) if oracle else np.nanmedian(sim[r],axis=0)
                         if args.runs > 1 else np.full(len(d),np.nan))
            projection = d if oracle else scale * (d.astype(float) @ w)
            result = evaluate(h,d,targets if oracle else logits,projection,context,stability)
            eligible,bound,scores,disc,test,counts,changes,own,other = result
            score = probe(key,disc,test,eligible,labels,tables['probes'])
            z = targets[te] if oracle else x[te]
            err = ((z-h[te]@d)**2).sum(dtype=float)
            sst = ((z-z.mean(0))**2).sum(dtype=float)
            tables['runs'].append(dict(**key, steps=steps, width=len(d), eligible=int(eligible.sum()),
                l0=(h[te]>0).sum(1).mean(), sse=err, sst=sst, ev=1-err/sst,
                probe=score, adjusted=2*score-1))
            records.append((key,eligible,bound,scores))
            active = (h[te]>0).sum(0)
            for j,c in enumerate(bound):
                name,level = labels[c]
                tables['features'].append(dict(**key,feature=j,eligible=int(eligible[j]),
                    discovery_active=counts[j],test_active=active[j],factor=name,level=level,
                    discovery_auc=disc[j,c],test_positives=int(targets[te,c].sum()),
                    own=own[j],other=other[j],**dict(zip(TESTS,scores[j])),
                    **{'change_'+n:v for n,v in zip(names,changes[:,j])}))
            if seed == 2 and r == 0:
                np.savez_compressed(args.out/f"gallery_{seed}_{method}_{r}.npz",
                    H=h, y=y, split=split, names=np.asarray(names), bound=bound,
                    offsets=offsets, scores=scores, eligible=eligible, matched=idx[r], cosine=sim[r])
            i,j = np.nonzero(h)
            np.savez_compressed(args.out/f"codes_{seed}_{method}_{r}.npz",
                image=i.astype('i2'),feature=j.astype('i2'),value=h[i,j],shape=h.shape,
                decoder=d,matched=idx[r],cosine=sim[r],scores=scores,eligible=eligible,
                bound=bound,offsets=offsets,discovery_auc=disc,test_auc=test,
                train_mean=mu,scale=scale,test_index=te,discovery_index=di)
        print(seed, method, flush=True)
    return split


def calibrate(records, tables):
    cut = []
    for m,metric in enumerate(TESTS):
        quantiles = []
        for method in CONTROLS:
            blocks = [scores[ok,m] for k,ok,_,scores in records
                      if k['seed'] in (0,1) and k['method']==method]
            values = np.concatenate(blocks) if blocks else np.array([])
            seeds = {k['seed'] for k,ok,_,scores in records
                     if k['seed'] in (0,1) and k['method']==method and ok.any()}
            q = (np.quantile(values,.95) if len(seeds)==2 and len(values)
                 and np.isfinite(values).all() else np.nan)
            quantiles.append(q)
            tables['calibration'].append(dict(metric=metric,method=method,
                seeds=len(seeds),runs=len(blocks),eligible=len(values),q95=q))
        cut.append(np.max(quantiles))
        tables['thresholds'].append(dict(metric=metric,threshold=cut[-1]))
    return np.array(cut)


def report(records,tables):
    cut = calibrate(records,tables)
    for row in tables['features']:
        for metric,threshold in zip(TESTS,cut):
            row['pass_'+metric] = (int(row['eligible'] and row[metric] > threshold)
                                   if np.isfinite(threshold) else '')
        row['pass_all'] = (int(all(row['pass_'+m] for m in TESTS))
                           if np.isfinite(cut).all() else '')
    for k,ok,bound,scores in records:
        passed = scores > cut
        for m,metric in enumerate((*TESTS,'all')):
            ready = np.isfinite(cut).all() if metric=='all' else np.isfinite(cut[m])
            if not ready:
                continue
            mask = ok & (passed.all(1) if metric=='all' else passed[:,m])
            n = int(mask.sum())
            tables['passes'].append(dict(**k,metric=metric,width=len(ok),eligible=int(ok.sum()),
                passed=n,rate=n/ok.sum() if ok.any() else np.nan,yield_all=n/len(ok),
                classes=23,bound_classes=len(np.unique(bound[ok])),
                covered=len(np.unique(bound[mask])),coverage=len(np.unique(bound[mask]))/23))
    for src,dst,fields in [
            ('runs','seed_metrics',('l0','ev','probe','adjusted','eligible')),
            ('passes','seed_passes',('rate','yield_all','coverage','covered'))]:
        groups = {}
        for row in tables[src]:
            groups.setdefault((row['seed'],row['method'],row.get('metric')),[]).append(row)
        for (seed,method,metric), rows in groups.items():
            entry = dict(seed=seed,stage='calibration' if seed<2 else 'evaluation' if seed<=6
                         else 'extra', method=method,runs=len(rows))
            if metric:
                entry.update(metric=metric,**{f'total_{f}':sum(v[f] for v in rows)
                            for f in ('width','eligible','passed')})
            for f in fields:
                vals = [v[f] for v in rows if np.isfinite(v[f])]
                entry[f] = np.mean(vals) if vals else np.nan
                if f=='rate':
                    entry['defined_runs'] = len(vals)
            tables[dst].append(entry)
    for src in ('seed_metrics','seed_passes'):
        for row in tables[src]:
            if row['method']!='learned':
                continue
            for ctrl in tables[src]:
                if (ctrl['method'] not in CONTROLS or ctrl['seed']!=row['seed']
                        or ctrl.get('metric')!=row.get('metric')):
                    continue
                for field in (('probe','adjusted','ev','l0') if src=='seed_metrics'
                              else ('rate','yield_all','coverage')):
                    tables['comparisons'].append(dict(seed=row['seed'],stage=row['stage'],
                        control=ctrl['method'],test=row.get('metric',''),measure=field,
                        learned=row[field],baseline=ctrl[field],difference=row[field]-ctrl[field]))
    grouped = {}
    for src,fields in [('seed_metrics',('l0','ev','probe','adjusted','eligible')),
                       ('seed_passes',('rate','yield_all','covered','coverage'))]:
        for row in tables[src]:
            if row['stage'] != 'evaluation':
                continue
            for field in fields:
                group = (row['method'],row.get('metric',''),field)
                grouped.setdefault(group,[]).append(row[field])
    for (method,metric,field),values in grouped.items():
        v = np.asarray(values)
        v = v[np.isfinite(v)]
        tables['summary'].append(dict(method=method,test=metric,measure=field,
            seeds=len(values),defined_seeds=len(v),mean=v.mean() if len(v) else np.nan,
            sd=v.std(ddof=1) if len(v)>1 else np.nan))
    if not np.isfinite(cut).all():
        print("Incomplete calibration or single run. Unavailable pass tests omitted.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(7)))
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--runs',type=int,default=5)
    parser.add_argument('--methods',choices=METHODS,nargs='+',default=list(METHODS))
    args = parser.parse_args()
    if (args.runs<1 or args.epochs<0 or min(args.seeds)<0 or
            len(set(args.seeds))!=len(args.seeds) or len(set(args.methods))!=len(args.methods)):
        parser.error("Use positive runs, nonnegative epochs and seeds, and unique seeds and methods")
    import torch
    torch.set_num_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    args.out.mkdir(parents=True,exist_ok=True)
    tables = {name:[] for name in ('pairs','runs','probes','baselines','features','passes',
              'thresholds','calibration','seed_metrics','seed_passes','comparisons','summary')}
    tables['config'] = [dict(device=args.device,seeds=' '.join(map(str,args.seeds)),
        methods=' '.join(args.methods),runs=args.runs,epochs=args.epochs,
        torch_version=torch.__version__,numpy_version=np.__version__)]
    records,reference = [],None
    for seed in args.seeds:
        reference = audit_seed(args,seed,tables,records,reference)
    report(records,tables)
    for name,rows in tables.items():
        path = args.out/(name+'.csv')
        if rows:
            write(path,rows)
        elif path.exists():
            path.unlink()


if __name__ == '__main__':
    main()
