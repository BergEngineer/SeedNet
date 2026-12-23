"""Packed and reduced-range stationary profile on subject-disjoint HAR."""
import argparse,csv,json,tempfile,platform,subprocess,copy
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from seednet import AffineNetwork,IntegerModel,export_stationary
from seednet.stationary import memory_report
from benchmarks.har_eval import load
from benchmarks.stationary_arm import measure
from benchmarks.affine_eval import precision_name
from benchmarks.integer_eval import native_integer

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',default='.data/har');p.add_argument('--zig');p.add_argument('--out',default='benchmarks/har_range.csv');a=p.parse_args();rows=[];arm=[];out=Path(a.out)
 x,xt,y,yt,s,st=load(a.cache)
 for seed in (11,22,33):
  base=AffineNetwork([192,128,6],[512,None],2,seed,128).train(x,y,epochs=40,batch=128,seed=seed)
  for bits in ([4,8],4):
   net=copy.deepcopy(base);net.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits)
   for abits in (8,6):
    m=IntegerModel(net,x[:2048],bits,activation_bits=abits);q=m.quantize_input(xt)
    for fuse in (0,4,16):
     with tempfile.TemporaryDirectory() as work:pred,size,activation,lat=native_integer(m,q,work,False,exporter=export_stationary,fuse_width=fuse,indexed=True)
     r=dict(bits=precision_name(bits),activation_bits=abits,seed=seed,fuse_width=fuse,accuracy_pct=float((pred.argmax(1)==yt).mean()*100),balanced_accuracy_pct=float(balanced_accuracy_score(yt,pred.argmax(1))*100),model_bytes=size,activation_bytes=activation,lut_bytes=memory_report(m,fuse,True)['lut_bytes'],latency_us=lat)
     rows.append(r);print(r,flush=True)
     with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
     if a.zig and seed==11 and fuse in (4,16):
      rr=dict(bits=precision_name(bits),activation_bits=abits,seed=seed,fuse_width=fuse,**measure(m,xt[:256],a.zig,fuse,indexed=True));arm.append(rr);print('ARM',rr,flush=True)
      with out.with_name(out.stem+'_arm.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rr);w.writeheader();w.writerows(arm)
 out.with_suffix('.json').write_text(json.dumps(dict(dataset='UCI HAR 192 features, subject-disjoint, same 40+8 epochs; packed 4 or 4/8 weights, 6/8-bit activation calibration',train=len(x),test=len(xt),seeds=[11,22,33],meaning='exact native parity all test items, ARM exact first 256 fixed windows; first-item instructions/stack'),indent=2)+'\n')
if __name__=='__main__':main()
