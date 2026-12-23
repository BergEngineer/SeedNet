"""Explore reduced activation ranges for provably compact signed dot tables."""
import argparse,csv,json,tempfile,platform,subprocess
from pathlib import Path
import numpy as np
from seednet import IntegerModel,export_stationary,export_affine
from seednet.stationary import memory_report
from benchmarks.affine_eval import CONFIGS,data,network,precision_name
from benchmarks.integer_eval import native_integer
from benchmarks.stationary_arm import measure

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['fashion','mnist'],default='fashion');p.add_argument('--cache');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--zig');p.add_argument('--out');a=p.parse_args();rows=[];arm=[]
 xt,xte,yt,yte=data(a.dataset,a.cache or '.data/'+a.dataset);out=Path(a.out or f'benchmarks/range_{a.dataset}.csv')
 selected={'affine64':[4,8],'affine128_2':[4,8]}
 for c in CONFIGS:
  name,h,b,block,kind,_=c
  if name not in selected:continue
  bits=selected[name]
  for seed in a.seeds:
   net=network(c,xt.shape[1],seed).train(xt,yt,epochs=20,batch=128,seed=seed);net.train(xt,yt,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits)
   for abits in [8,7,6]:
    m=IntegerModel(net,xt[:2048],bits,activation_bits=abits);q=m.quantize_input(xte)
    for fuse in [0,4,16]:
     with tempfile.TemporaryDirectory() as work:pred,size,activation,lat=native_integer(m,q,work,False,exporter=export_stationary,fuse_width=fuse)
     r=dict(model=name,weight_bits=precision_name(bits),activation_bits=abits,seed=seed,fuse_width=fuse,accuracy_pct=float((pred.argmax(1)==yte).mean()*100),model_bytes=size,activation_bytes=activation,lut_bytes=memory_report(m,fuse)['lut_bytes'],latency_us=lat)
     rows.append(r);print(r,flush=True)
     with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
     if a.zig and seed==11 and fuse in (4,16):
      rr=dict(model=name,activation_bits=abits,seed=seed,fuse_width=fuse,**measure(m,xte[:256],a.zig,fuse));arm.append(rr);print('ARM',rr,flush=True)
      with out.with_name(out.stem+'_arm.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rr);w.writeheader();w.writerows(arm)
 out.with_suffix('.json').write_text(json.dumps(dict(dataset=a.dataset,base_epochs=20,qat_epochs=8,seeds=a.seeds,platform=platform.platform(),numpy=np.__version__,meaning='same weight-STE trained model, activation range calibrated on training data only; all native logits exact; ARM optional first 256 fixed test cases exact'),indent=2)+'\n')
if __name__=='__main__':main()
