"""Compare exact counted versus indexed route state for smaller stack."""
import argparse,csv,json,tempfile,platform,subprocess
from pathlib import Path
import numpy as np
from seednet import IntegerModel,export_stationary
from benchmarks.affine_eval import CONFIGS,data,network
from benchmarks.har_eval import CONFIGS as HAR,load,train
from benchmarks.stationary_arm import measure
from benchmarks.integer_eval import native_integer

def main():
 p=argparse.ArgumentParser();p.add_argument('--zig',default='zig');p.add_argument('--har-cache',default='.data/har');p.add_argument('--fashion-cache',default='.data/fashion');p.add_argument('--out',default='benchmarks/stationary_indexed.csv');p.add_argument('--scalar-only',action='store_true');a=p.parse_args();rows=[]
 x,xt,y,yt,_,_=load(a.har_cache);case=next(c for c in HAR if c[0]=='affine128small_2')
 m=train(case,x,y,11);fx,ft,fy,fyt=data('fashion',a.fashion_cache);fc=next(c for c in CONFIGS if c[0]=='affine128_2');net=network(fc,fx.shape[1],11).train(fx,fy,epochs=20,batch=128,seed=11);net.train(fx,fy,epochs=8,batch=128,lr=.001,seed=11,qat_bits=8);fm=IntegerModel(net,fx[:2048],8)
 for ds,model,test,label in [('har',m,xt,yt),('fashion',fm,ft,fyt)]:
  q=model.quantize_input(test)
  for indexed in (False,True):
   for fuse in ((1,) if a.scalar_only else (0,4,8,16,32)):
    with tempfile.TemporaryDirectory() as work:pred,size,activation,lat=native_integer(model,q,work,False,exporter=export_stationary,fuse_width=fuse,indexed=indexed)
    r=dict(dataset=ds,indexed=indexed,fuse_width=fuse,accuracy_pct=float((pred.argmax(1)==label).mean()*100),native_latency_us=lat,**measure(model,test[:256],a.zig,fuse,indexed=indexed));rows.append(r);print(r,flush=True)
    with open(a.out,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
 Path(a.out).with_suffix('.json').write_text(json.dumps(dict(seed=11,zig=subprocess.check_output([a.zig,'version'],text=True).strip(),cpu='cortex_m4',meaning='Exact C parity across entire held-out sets, exact ARM parity first 256 fixed test windows/images, first-input instructions/stack. Indexed mode recomputes code from two state words per route.'),indent=2)+'\n')
if __name__=='__main__':main()
