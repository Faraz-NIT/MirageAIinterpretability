"""Generate the complete primary endpoint table, including controls and MC errors."""
from pathlib import Path
import csv
rows = list(csv.DictReader(open('analysis/main.csv')))
d={(r['panel'],r['token'],int(r['layer']),r['bank'],r['arm'],r['minus']):r for r in rows if r['scope']=='cell' and r['metric']=='fixed' and r['measure']=='test_score'}
s=[]
for panel,name in [('cifar10','CIFAR-10'),('eurosat','EuroSAT'),('stl10','STL-10')]:
    for t,token in [('cls','CLS'),('patch','Patch')]:
        for l in (2,5,8,11):
            def val(arm,minus='',bank='rotated',column='mean'):
                return float(d[(panel,t,l,bank,arm,minus)][column])
            nums = [val(a,bank='unrotated') for a in ('discovery','checkpoint')]
            nums += [val(a) for a in ('discovery','checkpoint','random','effective')]
            delta, se = (val('checkpoint','discovery',column=f) for f in ('mean','mc_se'))
            assert abs(nums[3]-nums[2]-delta)<1e-10
            s.append(' & '.join([name if l==2 and t=='cls' else '',token if l==2 else '',str(l), *['%.2f'%(x*100) for x in nums + [delta,se]]])+r' \\')
        s.append(r'\addlinespace[3pt]')
    s[-1]=r'\midrule'
Path('paper/cell_rows.tex').write_text('\n'.join(s[:-1])+r'\bottomrule'+'\n')
