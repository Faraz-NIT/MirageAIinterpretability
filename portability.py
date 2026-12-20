"""Reproduce the cross-centre table, including sign changes when following one unit."""
from pathlib import Path
import math, csv
from collections import defaultdict
from statistics import mean, variance
rows=defaultdict(dict)
for f in sorted(Path('results').glob('switch*/*_detail.csv')):
    for r in csv.DictReader(open(f)):
        if r['metric']!='fixed': continue
        key=(r['panel'],r['token'],int(r['layer']),int(r['draw']),int(r['target']))
        index=r['origin'][0]+r['arm'][0]
        assert index not in rows[key]
        rows[key][index]=(float(r['actual']),int(r['positives']))
assert len(rows)==4800
out=[]
for bank in ('native','rotated'):
    values=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for (p,t,l,d,i),x in rows.items():
        if (d<0)!=(bank=='native'):continue
        means={k:v[0] for k,v in x.items()}
        for name,(u,v) in {'reselect':('cc','dd'),'freeze_A':('dc','dd'),'freeze_B':('cc','cd'),'B_reselection_gain':('cc','dc'),'A_reselection_gain':('dd','cd')}.items():
            means[name]=means[u]-means[v]
        means.update(silent_A_at_B=x['dc'][1]==0,silent_B_at_A=x['cd'][1]==0)
        for k,v in means.items():values[k][p,t,l][d].append(v)
    for k,cells in values.items():
        assert len(cells)==24
        assert all(len(v)==10 for cell in cells.values() for v in cell.values())
        a=[[mean(v) for v in cell.values()] for cell in cells.values()]
        assert all(len(v)==(1 if bank=='native' else 19) for v in a)
        se=math.sqrt(sum(variance(v)/len(v) for v in a))/len(a) if bank=='rotated' else ''
        means=[mean(v) for v in a]
        out.append(dict(bank=bank,measure=k,mean=mean(means),mc_se=se,positive=sum(v>1e-12 for v in means),negative=sum(v< -1e-12 for v in means)))
with open('analysis/portability.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
    # Same comparisons within individual panels for sensitivity to composition.
    # This portion is written by the per-cell loop below.
with open('analysis/portability_cells.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['bank','panel','token','layer','contrast','mean','mc_se'])
    for bank in ('native','rotated'):
        for (u,v,name) in [('cc','dd','reselect'),('dc','dd','freeze_A'),('cc','cd','freeze_B')]:
            cells=defaultdict(lambda:defaultdict(list))
            for (p,t,l,d,i),x in rows.items():
                if (d<0)==(bank=='native'): cells[p,t,l][d].append(x[u][0]-x[v][0])
            assert len(cells)==24
            for key,draws in cells.items():
                values=[mean(z) for z in draws.values()]
                w.writerow([bank,*key,name,mean(values),math.sqrt(variance(values)/len(values)) if bank=='rotated' else ''])
# Conditional descriptive diagnostics. Subgroups defined by the test activations.
with open('analysis/silence.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['bank','silent_at_B','n','precision_A','precision_B'])
    for bank in ('native','rotated'):
        for silent in (0,1):
            values=[(10+90*x['dd'][0],10+90*x['dc'][0]) for (p,t,l,d,i),x in rows.items() if (d<0)==(bank=='native') and (x['dc'][1]==0)==silent]
            w.writerow([bank,silent,len(values),*map(mean,zip(*values))])
with open('analysis/slot_movement.csv','w') as f:
    w=csv.writer(f);w.writerow(['bank','items','mean_fraction'])
    movement=defaultdict(list)
    for path in sorted(Path('results').glob('switch*/*_detail.csv')):
        for r in csv.DictReader(open(path)):
            if r['metric']=='fixed':
                movement['native' if int(r['draw'])<0 else 'rotated'].append(float(r['tv'])/int(r['m']))
    for bank,vals in movement.items():w.writerow([bank,len(vals),mean(vals)])
