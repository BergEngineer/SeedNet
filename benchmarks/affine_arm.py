"""Matched dense DSP and packed weight baselines versus group-permutation kernels."""
import argparse,csv,json,tempfile,subprocess,copy
from pathlib import Path
import numpy as np
from seednet import IntegerModel,export_affine,export_integer
from benchmarks.affine_eval import CONFIGS,data,network,precision_name
from benchmarks.arm_emulation import ThumbRunner
from benchmarks.tile_arm import LAYOUT

def main():
 p=argparse.ArgumentParser();p.add_argument('--zig',default='zig');p.add_argument('--dataset',choices=['fashion','mnist'],default='fashion');p.add_argument('--cache');p.add_argument('--out');p.add_argument('--case');p.add_argument('--qat-int8',action='store_true');a=p.parse_args();rows=[]
 xt,xte,yt,yte=data(a.dataset,a.cache or '.data/'+a.dataset);xte=xte[:256];outpath=Path(a.out or f'benchmarks/affine_arm_{a.dataset}.csv')
 selected={'dense13':[(8,False)],'dense21':[(4,True)],'dense26':[(4,True)],'dense32':[(8,False),(4,True)],'tile32':[(8,False)],'affine32':[(8,False),(4,True),([4,8],True)],'affine32small':[(4,True)],'affine64':[(8,False),(4,True),([4,8],True)],'affine128':[(8,False),(4,True),([4,8],True)],'affine64_2':[(8,False)],'affine128_2':[(8,False)]}
 for c in CONFIGS:
  name,h,b,block,kind,_=c
  if a.case and name!=a.case:continue
  if not a.case and name in ('affine64','affine128','affine64_2','affine128_2'):continue
  if name not in selected:continue
  trained=network(c,xt.shape[1],11).train(xt,yt,epochs=20,batch=128,seed=11)
  for bits,qat in ([(8,True)] if a.qat_int8 else selected[name]):
   net=copy.deepcopy(trained)
   if qat:net.train(xt,yt,epochs=8,batch=128,lr=.001,seed=11,qat_bits=bits)
   model=IntegerModel(net,xt[:2048],bits);inputs=model.quantize_input(xte);ref=model.predict_int(inputs)
   modes=[0,32,64,128] if kind.startswith('affine') else ([0,128] if kind=='tile' else [0])
   for cache in modes:
    with tempfile.TemporaryDirectory() as work:
     folder=Path(work)
     if kind=='tile':export_integer(model,folder/'brain.h',tile_cache=bool(cache),arm_dsp=True,tile_specialized=True)
     else:export_affine(model,folder/'brain.h',cache_rows=cache,arm_dsp=True)
     (folder/'model.c').write_text('#include "brain.h"\nvoid predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}\n');(folder/'layout.ld').write_text(LAYOUT);elf=folder/'model.elf'
     subprocess.run([a.zig,'cc','-target','thumb-freestanding-eabi','-mcpu=cortex_m4','-Os','-ffreestanding','-fno-unwind-tables','-fno-asynchronous-unwind-tables','-nostdlib','-Wl,-e,predict','-Wl,-T,'+str(folder/'layout.ld'),str(folder/'model.c'),'-o',str(elf)],check=True)
     runner=ThumbRunner(elf);counter=ThumbRunner(elf);instructions,stack,out=counter.count(inputs[0],len(ref[0]));np.testing.assert_array_equal(out,ref[0]);assert instructions>0
     for i,v in enumerate(inputs):np.testing.assert_array_equal(runner.predict(v,len(ref[i])),ref[i])
     row=dict(dataset=a.dataset,model=name,bits=precision_name(bits),qat=qat,cache_rows=cache,seed=11,samples_exact=len(inputs),instructions=instructions,stack_bytes=stack,text_bytes=runner.sizes.get('.text',0),rodata_bytes=runner.sizes.get('.rodata',0),model_bytes=model.data_bytes)
     rows.append(row);print(row,flush=True)
     with outpath.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
 outpath.with_suffix('.json').write_text(json.dumps(dict(zig=subprocess.check_output([a.zig,'version'],text=True).strip(),cpu='cortex_m4',unicorn='2.1.4',seed=11,meaning='real linked Thumb code in functional emulator; all first 256 official test inputs per kernel exact; first-input instructions/stack, not physical board time'),indent=2)+'\n')
if __name__=='__main__':main()
