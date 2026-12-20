"""Fresh CPU computation of the two unrotated block-5 CLS arms on one panel."""
from pathlib import Path
import time,os
import torch
import numpy as np
from newdata import load
from assets import fetch
from assets.prisma import Prisma
from score_revision import score
import csv,sys
def main(directory):
    start=time.monotonic()
    torch.set_num_threads(3)
    path=Path(directory)
    fetch.fetch(path,['weights.pt','visual.safetensors'])
    model=Prisma(path)
    pixels,y,idx=load('cifar10')
    blocks=[]
    for i in range(0,len(y),96):
        blocks.append(model.cls(torch.from_numpy(pixels[i:i+96]).permute(0,3,1,2).float()/255))
        if i%960==0:print('Computed',i,'in',round(time.monotonic()-start,1),flush=True)
    X=torch.cat(blocks)
    mu=X[:len(y)//2].double().mean(0).float()
    rows=[]
    for arm,c in [('checkpoint',model.b_dec),('discovery',mu)]:
        ids=[];val=[]
        for x in X.split(256):
            v,j=((x-c)@model.W_enc+model.b_enc).topk(64,dim=1)
            ids.append(j.int().numpy());val.append(v.relu().numpy())
        result,_=score(np.vstack(ids),np.vstack(val),y)
        rows.extend(dict(arm=arm,**r) for r in result)
    with Path('results/cpu_replay.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else 'assets')
