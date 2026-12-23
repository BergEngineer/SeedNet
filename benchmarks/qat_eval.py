"""Fair packed INT4 fine tuning: same STE protocol for dense and affine models."""
import argparse,csv,json,tempfile,platform,subprocess,copy
from pathlib import Path
import numpy as np
from seednet import IntegerModel,export_affine
from seednet.affine import scratch_bytes
from benchmarks.affine_eval import CONFIGS,data,network,precision_name
from benchmarks.integer_eval import native_integer

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['fashion','mnist'],required=True);p.add_argument('--cache');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out');p.add_argument('--case');p.add_argument('--include-int8',action='store_true');a=p.parse_args();rows=[]
 xtr,xte,ytr,yte=data(a.dataset,a.cache or '.data/'+a.dataset);out=Path(a.out or f'benchmarks/qat_{a.dataset}.csv')
 for config in CONFIGS:
  name,h,b,block,kind,precisions=config
  if a.case and name!=a.case:continue
  if not a.case and name not in ('dense21','dense26','dense32','affine32','affine32small'):continue
  for seed in a.seeds:
   trained=network(config,xtr.shape[1],seed).train(xtr,ytr,epochs=20,batch=128,seed=seed)
   for bits in precisions:
    if bits==8 and not a.include_int8:continue
    net=copy.deepcopy(trained);net.train(xtr,ytr,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits)
    model=IntegerModel(net,xtr[:2048],bits);x=model.quantize_input(xte)
    cache=128 if kind.startswith('affine') else 0
    with tempfile.TemporaryDirectory() as work:pred,size,activation,lat=native_integer(model,x,work,False,exporter=export_affine,cache_rows=cache)
    r=dict(dataset=a.dataset,model=name,bits=precision_name(bits),seed=seed,kernel='cache128' if cache else 'direct',model_bytes=size,activation_bytes=activation,scratch_bytes=scratch_bytes(model,cache),accuracy_pct=float((pred.argmax(1)==yte).mean()*100),latency_us=lat)
    rows.append(r);print(r,flush=True)
    with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
 out.with_suffix('.json').write_text(json.dumps(dict(dataset=a.dataset,train=len(xtr),test=len(xte),base_epochs=20,qat_epochs=8,qat_lr=.001,seeds=a.seeds,platform=platform.platform(),numpy=np.__version__,compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],meaning='weight STE fine-tune, float activation training, then integer activation calibration; same protocol for dense and affine'),indent=2)+'\n')
if __name__=='__main__':main()
