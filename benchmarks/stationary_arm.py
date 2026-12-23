"""Measure exact stationary schedules and fusion in functional Cortex-M4 emulation."""
import argparse,csv,json,tempfile,subprocess
from pathlib import Path
import numpy as np
from seednet import IntegerModel,export_affine,export_stationary
from benchmarks.affine_eval import CONFIGS,data,network,precision_name
from benchmarks.arm_emulation import ThumbRunner
from benchmarks.tile_arm import LAYOUT

def measure(model,xte,zig,mode,indexed=False):
 inputs=model.quantize_input(xte);ref=model.predict_int(inputs)
 with tempfile.TemporaryDirectory() as work:
  folder=Path(work)
  if mode<0:export_affine(model,folder/'brain.h',cache_rows=128 if mode==-1 else 0,arm_dsp=True)
  else:export_stationary(model,folder/'brain.h',fuse_width=mode,arm_dsp=True,indexed=indexed)
  (folder/'model.c').write_text('#include "brain.h"\nvoid predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}\n');(folder/'layout.ld').write_text(LAYOUT);elf=folder/'model.elf'
  subprocess.run([zig,'cc','-target','thumb-freestanding-eabi','-mcpu=cortex_m4','-Os','-ffreestanding','-fno-unwind-tables','-fno-asynchronous-unwind-tables','-nostdlib','-Wl,-e,predict','-Wl,-T,'+str(folder/'layout.ld'),str(folder/'model.c'),'-o',str(elf)],check=True)
  runner=ThumbRunner(elf);counter=ThumbRunner(elf);instructions,stack,out=counter.count(inputs[0],len(ref[0]));np.testing.assert_array_equal(out,ref[0]);assert instructions>0
  for i,v in enumerate(inputs):np.testing.assert_array_equal(runner.predict(v,len(ref[i])),ref[i])
  return dict(samples_exact=len(inputs),instructions=instructions,stack_bytes=stack,text_bytes=runner.sizes.get('.text',0),rodata_bytes=runner.sizes.get('.rodata',0),model_bytes=model.data_bytes)

def main():
 p=argparse.ArgumentParser();p.add_argument('--zig',default='zig');p.add_argument('--dataset',choices=['fashion','mnist'],default='fashion');p.add_argument('--cache');p.add_argument('--out');a=p.parse_args()
 xtr,xte,ytr,yte=data(a.dataset,a.cache or '.data/'+a.dataset);xte=xte[:256];outpath=Path(a.out or f'benchmarks/stationary_arm_{a.dataset}.csv');rows=[];selected={'dense32':[8,4],'affine32':[4],'affine64':[[4,8]],'affine128_2':[8]}
 for c in CONFIGS:
  name,h,b,block,kind,_=c
  if name not in selected:continue
  trained=network(c,xtr.shape[1],11).train(xtr,ytr,epochs=20,batch=128,seed=11)
  for bits in selected[name]:
   import copy
   net=copy.deepcopy(trained);net.train(xtr,ytr,epochs=8,batch=128,lr=.001,seed=11,qat_bits=bits)
   model=IntegerModel(net,xtr[:2048],bits)
   for mode in ([-2] if kind=='dense' else [-1,0,4,8,16,32]):
    r=dict(dataset=a.dataset,model=name,bits=precision_name(bits),seed=11,kernel='dense' if mode==-2 else 'v12_cache128' if mode==-1 else f'stationary_f{mode}',**measure(model,xte,a.zig,mode))
    rows.append(r);print(r,flush=True)
    with outpath.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
 outpath.with_suffix('.json').write_text(json.dumps(dict(zig=subprocess.check_output([a.zig,'version'],text=True).strip(),cpu='cortex_m4',unicorn='2.1.4',seed=11,meaning='real linked Thumb code in functional emulator; all first 256 fixed test inputs exact, first-input instructions/stack; not physical timing'),indent=2)+'\n')
if __name__=='__main__':main()
