"""Select at A and B on discovery, then evaluate the same features at A, B and C."""
import argparse
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from score_revision import _split


def select(disca, discb):
    """Choose one feature per target from two discovery expected-hit matrices.

    Argmax takes the lowest index on exact ties. Float64 addition can break
    mathematical ties in the mean or round distinct means to the same value.
    """
    a = np.asarray(disca, dtype=np.float64)
    b = np.asarray(discb, dtype=np.float64)
    return dict(A=a.argmax(axis=0), B=b.argmax(axis=0),
                mean=((a + b) / 2).argmax(axis=0),
                min=np.minimum(a, b).argmax(axis=0))


def fixed(ids, vals, labels, width, c, m):
    """Keep the exact expected-hit fractions for fixed-coverage J."""
    return _split(ids, vals, labels, width, c, m)[3:5]


def rank(a, b):
    """Rank discovery features by expected hits, affine in J on balanced splits."""
    ha,hb=a[0] / a[1][:, None], b[0] / b[1][:, None]
    chosen=select(ha,hb)
    # Refine the mean using exact integer arithmetic for all near maxima.
    # Each hit count is in [0,500]. 1e-10 covers rounding of their sum.
    for t,i in enumerate(chosen['mean']):
        total=ha[:,t]+hb[:,t]
        same=np.flatnonzero(total>=total[i]-1e-10)
        if len(same)<2:continue
        from fractions import Fraction
        def exact(j):
            return sum(Fraction(int(h[0][j,t]),int(h[1][j])) for h in (a,b))
        chosen['mean'][t]=max(same,key=exact)
    return chosen


def one_pair(identity, base, bias, shift, y, k, out=None):
    n = len(y) // 2
    targets, labels = np.unique(y, return_inverse=True)
    labels = labels.ravel()
    c = len(targets)
    m = n // c
    if c != 10 or len(y) != 2*n or any(
            np.any(np.bincount(z, minlength=c) != m) for z in (labels[:n], labels[n:])):
        raise ValueError("Expected two balanced ten-class splits")

    def codes(x, intercept):
        v, i = (x + intercept).topk(k, dim=1, sorted=True)
        return i.int().cpu().numpy(), v.relu().cpu().numpy()

    def split(ids, vals, z):
        return fixed(ids, vals, z, base.shape[1], c, m)

    discovery = []
    held = []
    for intercept in (bias, bias + shift):
        ids, vals = codes(base, intercept)
        discovery.append(split(ids[:n], vals[:n], labels[:n]))
        held.append((ids[n:], vals[n:]))

    winners = rank(*discovery)
    if out is not None and identity['panel']=='cifar10' and identity['layer']==5 and identity['draw'] in (-1,0):
        ids,vals=codes(base,bias+0.5*shift)
        name='sample_'+str(identity['draw'])+'_midpoint.npz'
        np.savez_compressed(out/name,ids=ids.astype('uint16'),values=vals,y=y)
        held.append((ids[n:],vals[n:]))
    else:
        held.append(codes(base[n:], bias + 0.5 * shift))
    scores = discovery + [split(ids, vals, labels[n:]) for ids, vals in held]
    return make_rows(identity, targets, winners, scores, n, m)


def make_rows(identity, targets, winners, scores, n, m):
    c = len(targets)
    fields = ('discovery_a', 'discovery_b', 'test_a', 'test_b', 'test_c')
    rows = []
    for t, target in enumerate(targets):
        for rule, features in winners.items():
            f = int(features[t])
            row = dict(**identity, target=int(target), rule=rule, feature=f)
            for field, (num, ties) in zip(fields, scores):
                size = int(ties[f])
                row[field] = (c * int(num[f, t]) - m * size) / ((n - m) * size)
            rows.append(row)
    return rows


def main(token,dev,path,out,draws):
    from run_panel import (torch, load, rotation, load_prisma, Encoder, PANELS, LAYERS, K,
                           fetch, acquire, time, START, ThreadPoolExecutor, write, json)
    out.mkdir(exist_ok=True,parents=True)
    metadata=[m for m in json.loads(Path('manifest.json').read_text()) if m['token']==token]
    assert [m['layer'] for m in metadata]==list(LAYERS)
    fetch.fetch(path,['visual.safetensors'])
    model=Encoder(path,dev)
    data={}
    with torch.no_grad(), ThreadPoolExecutor(2) as pool:
        downloads=[pool.submit(acquire,m,path) for m in metadata]
        for panel in PANELS:
            pixels,y,_=load(panel,out)
            batches=[model.features(pixels[i:i+96],token) for i in range(0,len(pixels),96)]
            data[panel]=({k:torch.cat([a[k] for a in batches]) for k in LAYERS},y)
            del pixels,batches
            print('extracted',panel,round(time.time()-START,1),flush=True)
        del model
        for meta,f in zip(metadata,downloads):
            layer=meta['layer'];params=load_prisma(f.result(),token,layer)
            W,b,c=[params[k].to(dev) for k in ('W_enc','b_enc','b_dec')]
            for panel,(acts,y) in data.items():
                nam=f'{panel}_{layer}'
                allrows=[]
                x=acts[layer]
                mu=x[:len(x)//2].double().mean(0).float().to(dev)
                delta=mu-c;centred=x.to(dev)-mu
                for i in range(-1,draws):
                    seed=20480300+int(token=='patch')*100000+layer*1000+PANELS.index(panel)*100+i
                    V=W if i<0 else rotation(seed)[0].to(dev)@W
                    key=dict(token=token,layer=layer,panel=panel,draw=i,seed=seed if i>=0 else -1)
                    rows=one_pair(key,centred@V,b,delta@V,y,K,out)
                    allrows.extend(rows)
                write(out/(nam+'_transfer.csv'),allrows)
                print('done',nam,round(time.time()-START,1),flush=True)
            del params,W,b,c

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--token',choices=['cls','patch'],required=True)
    a.add_argument('--device',default='cuda')
    a.add_argument('--assets',type=Path,default=Path('assets'))
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--draws',type=int,default=19)
    opts=a.parse_args();main(opts.token,opts.device,opts.assets,opts.out,opts.draws)
