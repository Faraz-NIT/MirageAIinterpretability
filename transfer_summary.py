"""Summarise the exploratory midpoint and endpoint tests from all six Kaggle runs."""
import csv,math,statistics
from pathlib import Path
from collections import defaultdict
data=defaultdict(dict)
for path in sorted(Path('results').glob('move*/*_transfer.csv')):
    for r in csv.DictReader(open(path)):
        id=(r['panel'],r['token'],int(r['layer']),int(r['draw']),int(r['target']))
        assert r['rule'] not in data[id]
        data[id][r['rule']]=r
assert len(data)==4800
rows=[]
for bank in ('native','rotated'):
    dr=range(-1,0) if bank=='native' else range(19)
    series=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for (p,t,l,d,y),choices in data.items():
        if d not in dr: continue
        def put(key,x):
            series[key][p,t,l][d].append(x)
        assert sorted(choices)==['A','B','mean','min']
        for policy,r in choices.items():
            a,b,c=(float(r[k]) for k in ('test_a','test_b','test_c'))
            metrics={'A':a,'B':b,'C':c,'lower':min(a,b),'average':(a+b)/2}
            for k,v in metrics.items():put((policy,k,''),v)
            for ref in ('A','B','min','mean'):
                if ref==policy:continue
                q=choices[ref]
                put((policy,'same_id',ref),q['feature']==r['feature'])
                ra,rb,rc=(float(q[k]) for k in ('test_a','test_b','test_c'))
                put((policy,'C',ref),c-rc)
                put((policy,'lower',ref),min(a,b)-min(ra,rb))
    for (policy,metric,ref),cells in series.items():
        assert len(cells)==24 and all(set(c)==set(dr) for c in cells.values())
        for panel in ['all','cifar10','eurosat','stl10']:
            x=[[statistics.mean(vals) for vals in draws.values()] for (p,t,l),draws in cells.items() if panel in ('all',p)]
            se=math.sqrt(sum(statistics.variance(v)/len(v) for v in x))/len(x) if bank=='rotated' else ''
            means=list(map(statistics.mean,x))
            rows.append(dict(bank=bank,panel=panel,policy=policy,metric=metric,reference=ref,mean=statistics.mean(means),mc_se=se,cells=len(x),gains=sum(v>1e-12 for v in means),losses=sum(v< -1e-12 for v in means)))
with open('analysis/transfer.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for bank in ('native','rotated'):
    print(bank,'test A, test B, midpoint, lower, midpoint difference vs A and vs B')
    for policy in ('A','B','mean','min'):
        v={(r['metric'],r['reference']):r for r in rows if (r['bank'],r['policy'],r['panel'])==(bank,policy,'all')}
        print(policy,*[round(v[k,'']['mean'],5) for k in ('A','B','C','lower')],*[round(v['C',k]['mean'],5) if policy!=k else 0 for k in ('A','B')])
