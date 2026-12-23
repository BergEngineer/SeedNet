"""Exact schedule comparison with v1.2 models and same training protocol."""
import argparse,csv,json,tempfile,platform,subprocess
from pathlib import Path
import numpy as np
from seednet import IntegerModel,export_affine,export_stationary
from seednet.stationary import memory_report
from seednet.affine import scratch_bytes
from benchmarks.affine_eval import CONFIGS,data,network,precision_name
from benchmarks.integer_eval import native_integer

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['fashion','mnist'],required=True);p.add_argument('--cache');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out');a=p.parse_args();rows=[]
 xtr,xte,ytr,yte=data(a.dataset,a.cache or '.data/'+a.dataset)
 out=Path(a.out or f'benchmarks/stationary_{a.dataset}.csv');selected={'affine32':4,'affine64':[4,8],'affine128_2':8}
 for c in CONFIGS:
  name,h,b,block,kind,_=c
  if name not in selected:continue
  bits=selected[name]
  for seed in a.seeds:
   net=network(c,xtr.shape[1],seed).train(xtr,ytr,epochs=20,batch=128,seed=seed);net.train(xtr,ytr,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits)
   m=IntegerModel(net,xtr[:2048],bits);x=m.quantize_input(xte)
   for fuse in [-1,0,4,8,16,32]:
    with tempfile.TemporaryDirectory() as work:
     if fuse==-1:pred,size,activation,lat=native_integer(m,x,work,False,exporter=export_affine,cache_rows=128);info={'lut_bytes':scratch_bytes(m,128),'route_scalar_bytes':0}
     else:pred,size,activation,lat=native_integer(m,x,work,False,exporter=export_stationary,fuse_width=fuse);info=memory_report(m,fuse)
    row=dict(dataset=a.dataset,model=name,bits=precision_name(bits),seed=seed,kernel='v12_cache128' if fuse==-1 else f'stationary_f{fuse}',accuracy_pct=float((pred.argmax(1)==yte).mean()*100),model_bytes=size,activation_bytes=activation,table_or_cache_bytes=info['lut_bytes'],route_scalar_bytes=info['route_scalar_bytes'],latency_us=lat)
    rows.append(row);print(row,flush=True)
    with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
 out.with_suffix('.json').write_text(json.dumps(dict(dataset=a.dataset,train=len(xtr),test=len(xte),base_epochs=20,qat_epochs=8,seeds=a.seeds,platform=platform.platform(),numpy=np.__version__,compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],meaning='same weights across all schedules, exact C integer parity on all held-out data'),indent=2)+'\n')
if __name__=='__main__':main()
