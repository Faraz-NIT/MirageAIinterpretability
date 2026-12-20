"""Fixed 8-checkpoint experiment. Run in one fresh process per token family."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import argparse, csv, hashlib, json, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from assets import fetch
from assets.prisma import Prisma
from load_prisma import load_prisma
from newdata import load
from score_revision import score

PANELS=['cifar10','eurosat','stl10']
LAYERS=(2,5,8,11)
WIDTH=49152
K=64
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def acquire(info,path):
    key=info['token']+str(info['layer'])
    for suffix,name,field in [('json','config.json','config_sha256'),('pt','weights.pt','weights_sha256')]:
        url='https://huggingface.co/'+info['repo']+'/resolve/'+info['revision']+'/'+name
        file=key+'.'+suffix
        fetch.FILES[file]=(url,info[field])
        fetch.fetch(path,[file])
    cfg=json.loads((path/(key+'.json')).read_text())
    assert cfg['model_name']=='open-clip:laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K'
    assert cfg['hook_point_layer']==info['layer'] and cfg['layer_subtype']=='hook_resid_post'
    assert cfg['cls_token_only']==(info['token']=='cls') and cfg['activation_fn_kwargs']=={'k':64}
    assert cfg['normalize_activations']==('layer_norm' if info['token']=='patch' else None)
    return path/(key+'.pt')

class Encoder:
    preprocess=Prisma.preprocess
    def __init__(self,path,device):
        self.device=device
        with safe_open(str(path/'visual.safetensors'),framework='pt',device='cpu') as f:
            self.w={k.removeprefix('visual.'):f.get_tensor(k).to(device) for k in f.keys()}
        self.mean=torch.tensor([.48145466,.4578275,.40821073],device=device)[None,:,None,None]
        self.std=torch.tensor([.26862954,.26130258,.27577711],device=device)[None,:,None,None]
    @torch.no_grad()
    def features(self,images,token,spatial=24):
        w=self.w
        norm=lambda z,k: F.layer_norm(z,(768,),w[k+'.weight'],w[k+'.bias'],1e-5)
        lin=lambda z,k: F.linear(z,w[k+'.weight'],w[k+'.bias'])
        batch=torch.from_numpy(images).permute(0,3,1,2).float()/255
        z=F.conv2d(self.preprocess(batch),w['conv1.weight'],stride=32)
        n=len(batch)
        z=torch.cat((w['class_embedding'].expand(n,1,-1),z.flatten(2).transpose(1,2)),dim=1)
        z=norm(z+w['positional_embedding'],'ln_pre')
        result={}
        for i in range(12):
            p=f'transformer.resblocks.{i}.'
            qkv=F.linear(norm(z,p+'ln_1'),w[p+'attn.in_proj_weight'],w[p+'attn.in_proj_bias'])
            q,k,v=qkv.reshape(n,50,3,12,64).permute(2,0,3,1,4)
            attended=F.scaled_dot_product_attention(q,k,v)
            z=z+lin(attended.transpose(1,2).reshape(n,50,768),p+'attn.out_proj')
            z=z+lin(F.gelu(lin(norm(z,p+'ln_2'),p+'mlp.c_fc')),p+'mlp.c_proj')
            if i in LAYERS:
                if token=='patch':
                    a=z[:,1+spatial] if isinstance(spatial,int) else z[:,1:][:,list(spatial)]
                    a=a-a.mean(-1,keepdim=True)
                    a=a/(a.std(-1,keepdim=True)+1e-5)
                else:
                    a=z[:,0]
                result[i]=a.cpu().contiguous().clone()
        return result

def rotation(seed,d=768):
    rng=np.random.default_rng(seed)
    q,r=np.linalg.qr(rng.standard_normal((d,d)))
    q*=np.sign(np.diag(r))[None,:]
    u=rng.standard_normal(d)
    return torch.from_numpy(q.astype('f')), torch.from_numpy((u/np.linalg.norm(u)).astype('f'))

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def evaluate(key, ids, values, y, out):
    rows,diag=score(ids,values,y)
    assert len(rows)==30
    stats=dict(**key,**diag,active_min=int((values>0).sum(1).min()),
               active_mean=float((values>0).sum(1).mean()),ids_hash=digest(ids),values_hash=digest(values))
    for mode in ('j','fixed','sparse'):
        sub=[r for r in rows if r['metric']==mode]
        stats[mode]=sum(r['hard'] for r in sub)/10
    # Retain exact sparse arrays for a preselected verification slice.
    if key['panel']=='cifar10' and key['layer']==5 and key['draw'] in (-1,0):
        name='sample_'+str(key['draw'])+'_'+key['arm']
        np.savez_compressed(out/(name+'.npz'),ids=ids.astype('uint16'),values=values,y=y)
    return [dict(**key,**r) for r in rows],stats

def run_cell(x,y,params,token,layer,panel,draws,dev,out):
    mu=x[:len(x)//2].double().mean(0).float()
    W,b,c=[params[k].to(dev) for k in ('W_enc','b_enc','b_dec')]
    x=x.to(dev);mu=mu.to(dev)
    delta=mu-c
    effective=b+delta@W
    norms=W.norm(dim=0)
    centred=x-mu
    rows=[];stats=[];pending=[]
    def finish():
        r,s=pending.pop(0).result()
        rows.extend(r);stats.append(s)
    diag=dict(token=token,layer=layer,panel=panel,delta_norm=delta.norm().item(),
              bias_sd=b.std().item(),effective_sd=effective.std().item(),norm_mean=norms.mean().item(),
              norm_sd=norms.std().item(),x_hash=digest(x.cpu().numpy()))
    if token=='cls' and layer==5 and panel=='cifar10':
        check=((x[:32]-c)@W+b)-(centred[:32]@W+effective)
        diag['max_affine_error']=float(check.abs().max())
    else: diag['max_affine_error']=None
    with ThreadPoolExecutor(1) as pool:
        for i in range(-1,draws):
            origin=token=='patch'
            seed=20480300+int(origin)*100000+layer*1000+PANELS.index(panel)*100+i
            if i<0:
                R=W;arms={'discovery':b,'checkpoint':effective}
            else:
                q,u=rotation(seed)
                R=q.to(dev)@W
                arms={'discovery':b,'checkpoint':b+delta@R,
                      'random':b+(delta.norm()*u.to(dev))@R,'effective':effective}
                if i==0:
                    diag['max_norm_error']=float((R.norm(dim=0)-norms).abs().max())
                    assert torch.allclose(R.norm(dim=0),norms,atol=2e-5,rtol=1e-4)
            base=centred@R
            for arm,intercept in arms.items():
                key=dict(token=token,layer=layer,panel=panel,draw=i,seed=seed if i>=0 else -1,arm=arm)
                v,j=(base+intercept).topk(K,dim=1,sorted=True)
                j=j.int().cpu().numpy();v=v.relu().cpu().numpy()
                if len(pending)>=3:finish()
                pending.append(pool.submit(evaluate,key,j,v,y,out))
            del base
            if i in (0,9,18): print('evaluated',token,layer,panel,i,round(time.time()-START,1),flush=True)
        while pending:finish()
    return rows,stats,diag

@torch.no_grad()
def main(token,draws,dev,path,out):
    out.mkdir(exist_ok=True,parents=True)
    metadata=[m for m in json.loads(Path('manifest.json').read_text()) if m['token']==token]
    assert [m['layer'] for m in metadata]==list(LAYERS)
    fetch.fetch(path,['visual.safetensors'])
    model=Encoder(path,dev)
    data={}
    for panel in PANELS:
        pixels,y,_=load(panel,out)
        batches=[model.features(pixels[i:i+96],token) for i in range(0,len(pixels),96)]
        data[panel]=({k:torch.cat([a[k] for a in batches]) for k in LAYERS},y)
        del pixels,batches
        print('extracted',panel,round(time.time()-START,1),flush=True)
    del model
    with ThreadPoolExecutor(2) as pool:
        downloads=[pool.submit(acquire,m,path) for m in metadata]
        for meta,f in zip(metadata,downloads):
            layer=meta['layer'];params=load_prisma(f.result(),token,layer)
            for panel,(acts,y) in data.items():
                name=f'{panel}_{layer}'
                rows,stats,diag=run_cell(acts[layer],y,params,token,layer,panel,draws,dev,out)
                write(out/(name+'_scores.csv'),rows);write(out/(name+'_banks.csv'),stats)
                (out/(name+'_details.json')).write_text(json.dumps(diag,indent=2))
            del params
    print('Finished',token,round(time.time()-START,1),flush=True)

START=time.time()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--token',choices=['cls','patch'],required=True)
    a.add_argument('--device',default='cuda')
    a.add_argument('--assets',type=Path,default=Path('assets'))
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--draws',type=int,default=19)
    opts=a.parse_args();main(opts.token,opts.draws,opts.device,opts.assets,opts.out)
