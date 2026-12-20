"""Recompute the original paired runs and audit both winners under both origins."""
from run_panel import (np, torch, load, rotation, load_prisma, Encoder, PANELS, LAYERS, K,
                       fetch, acquire, time, START, ThreadPoolExecutor, score, digest, write, Path, json)
from contrast import contrast
import argparse

def one_pair(identity, base, bias, full, y):
    winners={}; codes={};check={}
    n=len(y)//2
    for arm,intercept in [('discovery',bias),('checkpoint',full)]:
        v,i=(base+intercept).topk(K,dim=1,sorted=True)
        a,b=i.int().cpu().numpy(),v.relu().cpu().numpy()
        winners[arm],_=score(a,b,y)
        codes[arm]=(a[n:],b[n:])
        check[arm+'_indices']=digest(a)
        check[arm+'_values']=digest(b)
    features=sorted({r['feature'] for rows in winners.values() for r in rows if r['metric'] in ('j','fixed')})
    raw=base[n:,features].cpu().numpy()
    summary,detail=contrast(raw,codes,winners,y[n:])
    assert len(summary)==20 and len(detail)==80
    return [dict(**identity,**s) for s in summary],[dict(**identity,**s) for s in detail],dict(**identity,**check)

@torch.no_grad()
def main(token,dev,path,out,draws):
    out.mkdir(exist_ok=True,parents=True)
    metadata=[m for m in json.loads(Path('manifest.json').read_text()) if m['token']==token]
    assert [m['layer'] for m in metadata]==list(LAYERS)
    fetch.fetch(path,['visual.safetensors'])
    model=Encoder(path,dev)
    data={}
    with ThreadPoolExecutor(2) as pool:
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
                allrows=[];details=[];checks=[]
                x=acts[layer]
                mu=x[:len(x)//2].double().mean(0).float().to(dev)
                delta=mu-c;centred=x.to(dev)-mu
                for i in range(-1,draws):
                    seed=20480300+int(token=='patch')*100000+layer*1000+PANELS.index(panel)*100+i
                    V=W if i<0 else rotation(seed)[0].to(dev)@W
                    key=dict(token=token,layer=layer,panel=panel,draw=i,seed=seed if i>=0 else -1)
                    rows,aux,check=one_pair(key,centred@V,b,b+delta@V,y)
                    allrows.extend(rows);details.extend(aux);checks.append(check)
                write(out/(nam+'_contrast.csv'),allrows)
                write(out/(nam+'_detail.csv'),details)
                write(out/(nam+'_recheck.csv'),checks)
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
