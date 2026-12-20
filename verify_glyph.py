"""Independent read-only signed-contrast audit. NumPy only. See docs/glyph_audit.md."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import argparse, csv, gzip, math
from pathlib import Path
from itertools import product
from collections import defaultdict, Counter
import numpy as np

FACTORS='shape colour size x y background'.split()
SEEDS=range(2,7)
N={'cal':199,'gaussian':200,'learned':5,'untrained':5}
def near(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-11):
        raise AssertionError((a,b))

def table(folder,name,fields):
    with (folder/(name+'.csv')).open(newline='') as f:
        rows=list(csv.DictReader(f))
    out={tuple(row[k] for k in fields.split()):row for row in rows}
    assert len(out)==len(rows)
    return out

def edges(y):
    # Directly enumerate pairs disagreeing in one coordinate.
    i,j=np.triu_indices(len(y),1)
    diff=y[i]!=y[j]
    unique=diff.sum(1)==1
    return [(i[unique & mask],j[unique & mask]) for mask in diff.T]

def banks(root,seed,x,split,full):
    for method in ('learned','untrained'):
        for i in range(5):
            with np.load(root/'audit'/f'codes_{seed}_{method}_{i}.npz') as z:
                h=np.zeros((3072,512),dtype=float)
                h[z['image'],z['feature']]=z['value']
                assert np.count_nonzero(h)==len(z['value']) and h.min()>=0
                yield method,i,h[split==1],h[split==2]
    ids=np.r_[np.flatnonzero(split==1),np.flatnonzero(split==2)]
    a=x[ids]-x[split==0].mean(axis=0)
    for phase,method in enumerate(('cal','gaussian')):
        for i in (range(N[method]) if full else [0,N[method]-1]):
            g=np.random.default_rng([735921,seed,0,phase,i])
            w=g.standard_normal((512,64),dtype=np.float32)
            scores=a@(w/np.linalg.norm(w,axis=1)[:,None]).T
            cols=np.argpartition(scores,-16,axis=1)[:,-16:]
            h=np.zeros_like(scores,dtype=float)
            j=np.arange(len(a))[:,None]
            h[j,cols]=np.maximum(scores[j,cols],0)
            yield method,i,h[:614],h[614:]

def check(root,folder,full):
    pairs=table(folder,'pairs','seed split target')
    cuts=table(folder,'cutoffs','seed mode width target')
    levels=table(folder,'seed_levels','seed mode width method target')
    report=table(folder,'summary','mode width method target contrast metric')
    raw={}; groups=defaultdict(list)
    with gzip.open(folder/'scores.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            s,mode,width,method,i,k=[r[t] for t in 'seed mode width method run target'.split()]
            key=(s,mode,width,method,int(i),k)
            assert key not in raw and 0<=int(i)<N[method] and 0<=int(r['index'])<int(width)
            assert sum(int(r[f'fires_{j}']) for j in range(4))==int(r['discovery_fires'])
            for src,dst in [('disc','discovery'),('test','heldout')]:
                d=[float(r[f'{src}_D_{q}']) for q in FACTORS]
                near((6*d[FACTORS.index(k)]-math.fsum(d))/(5*float(r['scale'])),r[dst])
            raw[key]=r
            groups[s,mode,width,method,k].append(r)
    assert len(raw)==49080
    checked=Counter()
    for seed in SEEDS:
        s=str(seed)
        with np.load(root/'world'/f'world_{s}.npz') as z:
            split,y,x=z['split'],z['y'],z['X']
            assert list(z['names'])==FACTORS and list(np.bincount(split))==[1690,614,768]
        a,b=[edges(y[split==p]) for p in (1,2)]
        for label,edgeset in [('discovery',a),('test',b)]:
            for k,(u,v) in zip(FACTORS,edgeset):
                assert int(pairs[s,label,k]['twins'])==len(u)
        for method,i,disc,test in banks(root,seed,x,split,full):
            checked[method]+=1
            for mode in ('rms','binary'):
                h=disc if mode=='rms' else (disc>0).astype(float)
                ht=test if mode=='rms' else (test>0).astype(float)
                scale=math.sqrt(np.mean(disc**2)) if mode=='rms' else 1.
                delta=np.array([np.abs(h[u]-h[v]).sum(axis=0) for u,v in a])
                sizes=np.array([len(u) for u,v in a])
                means=delta/sizes[:,None]
                # Score all features in discovery only. Integer weights resolve binary ties.
                if mode=='binary':
                    w=delta.astype('int64')*(math.lcm(*map(int,sizes))//sizes[:,None])
                else:
                    w=means
                wins=(6*w-w.sum(0)).argmax(axis=1)
                for t,k in enumerate(FACTORS):
                    for width,j in [('1',0),('512',wins[t])]:
                        r=raw[s,mode,width,method,i,k]
                        assert int(r['index'])==j,(seed,method,i,mode,k,j,r['index'])
                        near(r['scale'],scale)
                        on=disc[:,j]>0
                        counts=np.bincount(y[split==1,t][on],minlength=4)
                        assert list(counts)==[int(r[f'fires_{q}']) for q in range(4)]
                        for l,(u,v),d in zip(FACTORS,b,means[:,j]):
                            near(r['disc_D_'+l],d)
                            near(r['test_D_'+l],np.abs(ht[u,j]-ht[v,j]).mean())
    print('Independent search replays',dict(checked))
    for (s,m,w,k),r in cuts.items():
        sample=sorted(float(v['heldout']) for v in groups[s,m,w,'cal',k])
        assert len(sample)==199 and float(r['cutoff'])==sample[189]
    assert len(cuts)==120 and len(pairs)==60
    total=Counter()
    for (s,m,w,method,k),r in levels.items():
        obs=[]
        for q in FACTORS if k=='macro' else [k]:
            selected=groups[s,m,w,method,q]
            assert len(selected)==N[method]
            cutoff=max(0.,float(cuts[s,m,w,q]['cutoff']))
            for v in selected:
                hit=float(v['heldout'])>cutoff
                assert int(v['beat'])==hit
                obs.append((float(v['heldout']),hit,int(v['discovery_fires'])))
        d=np.asarray(obs)
        assert len(d)==int(r['n']) and d[:,1].sum()==int(r['beats'])
        for field,value in zip(('heldout','rate','fires'),d.mean(0)):
            near(r[field],value)
        if k=='macro' and w=='512':
            total[m,method]+=int(r['beats'])
    assert len(levels)==420
    for m,w,method,k,field in product(('rms','binary'),('1','512'),list(N)[1:],FACTORS+['macro'],('heldout','rate','fires')):
        values=[float(levels[str(s),m,w,method,k][field]) for s in SEEDS]
        r=report[m,w,method,k,'level',field]
        near(np.mean(values),r['mean'])
        near(np.std(values,ddof=1),r['sd'])
    by_mode=[]
    for mode in ('rms','binary'):
        selected=[raw[str(s),mode,'512','learned',run,k]
                  for s,run,k in product(SEEDS,range(5),FACTORS)]
        by_mode.append([r['index'] for r in selected])
        fires=[int(r['discovery_fires']) for r in selected]
        print(mode,'learned discovery minimum, median, maximum',min(fires),np.median(fires),max(fires))
    print('Same winner in both modes',sum(a==b for a,b in zip(*by_mode)),'of 150')
    print('All 49,080 score rows checked. Full-width exceedances',dict(total))

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--archive',type=Path,default=Path('results'))
    arg.add_argument('--results',type=Path,default=Path('results/newglyph'))
    arg.add_argument('--full',action='store_true',help='Regenerate all 1,995 Gaussian banks')
    args=arg.parse_args()
    check(args.archive,args.results,args.full)
