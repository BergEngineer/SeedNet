#!/usr/bin/env python3
"""Generate one S3 firmware with three datasets, three seeds, and matched dense controls."""
import argparse,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,AffineNetwork,IntegerModel,export_affine,export_pair,pair_memory_report
from benchmarks.har_eval import load
from benchmarks.integer_eval import fashion
from benchmarks.performance_lab import PAIR_OPTIONS,dense_profiles
def arr(x):return '\n'.join('{'+','.join(map(str,row))+'},' for row in x)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'build/multitask');p.add_argument('--archive',type=Path);p.add_argument('--har-cache',default='.data/har');p.add_argument('--fashion-cache',default='.data/fashion');modes=p.add_mutually_exclusive_group();modes.add_argument('--pair-schedules',action='store_true',help='include four exact alternative kernels per trained Pair model');modes.add_argument('--performance-lab',action='store_true',help='include lossless compact and experimental S3 kernels plus near-budget INT4/INT8 controls');a=p.parse_args()
 out=a.out.resolve();s=out/'multitask_benchmark';s.mkdir(parents=True,exist_ok=True)
 cmd=[sys.executable,str(ROOT/'tools/prepare_espnn.py'),'--out',str(out/'vendor_build')]
 if a.archive:cmd+=['--archive',str(a.archive)]
 subprocess.run(cmd,check=True)
 shutil.copytree(out/'vendor_build/espnn_benchmark/src',s/'src',dirs_exist_ok=True)
 (s/'quant.h').write_text((out/'vendor_build/espnn_benchmark/quant.h').read_text())
 har=load(a.har_cache)[:4];xx,yy=load_digits(return_X_y=True);digits=train_test_split((xx/16).astype(np.float32),yy,random_state=42,stratify=yy,test_size=.25)
 datasets=[('har',har,(128,128,512)),('digits',digits,(64,32,256)),('fashion',fashion(a.fashion_cache,6000),(64,32,512))]
 decl=['#pragma once','#include <stdint.h>','#include <stddef.h>','#define MAX_OUTPUTS 10'];data=[];rows=[];entries=[]
 for ds,(x,xt,y,yt),(h,block,pool) in datasets:
  ni=x.shape[1];o=len(np.unique(y));stride=(ni+15)//16*16
  ix=np.sort(np.concatenate([np.flatnonzero(yt==k)[np.linspace(0,np.sum(yt==k)-1,16,dtype=int)] for k in range(o)]))
  labels=yt[ix];n=len(ix);common=None
  for seed in (11,22,33):
   pair_factory=AffineNetwork([ni,h,o],[pool,None],2,seed,block)
   pair_factory.train(x,y,epochs=40,batch=128,seed=seed);pair_factory.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=8)
   pm=IntegerModel(pair_factory,x[:2048],8);pairbytes=pair_memory_report(pm)['model_data_bytes']+4
   near=max(1,(pairbytes-(4*o+8))//(ni+o+4))
   profiles=[('pair',h,pm,{},8),('espnn32',32,None,{},8),('espnnnear',near,None,{},8)]
   if a.pair_schedules:profiles += [('pair_u8',h,pm,{'unroll':8},8),('pair_stream',h,pm,{'strategy':'stream','unroll':4},8),('pair_direct',h,pm,{'strategy':'direct'},8),('pair_batch',h,pm,{'batch':True,'unroll':8},8)]
   if a.performance_lab:
    profiles += [(name,h,pm,opts,8) for name,opts in PAIR_OPTIONS.items() if name!='pair']
    budget=pair_memory_report(pm,compact=True)['model_data_bytes']+4
    profiles += [('espnncompactnear' if name=='dense_near' else name,width,None,{},bits) for name,width,bits in dense_profiles(ni,o,budget) if name!='dense32']
   for name,width,model,opts,bits in profiles:
    tag=f'{ds}_{seed}_{name}'
    if model is None:
     net=Network([ni,width,o],seed=seed);net.train(x,y,epochs=40,batch=128,seed=seed);net.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits);model=IntegerModel(net,x[:2048],bits)
    q=model.quantize_input(xt);z=model.predict_int(q);mul=round(model.output_scale*8*(1<<31));assert 0<mul<2**31
    z=np.clip((z.astype(np.int64)*mul+(1<<30))>>31,-127,127).astype(np.int32)
    if common is None:
     common=q[ix].copy();samples=np.zeros((n,stride),dtype=np.int8);samples[:,:ni]=common
     data+= [f'alignas(16) static const int8_t x_{ds}[{n}][{stride}]={{',arr(samples),'};',f'static const uint8_t y_{ds}[{n}]={{'+','.join(map(str,labels))+'};']
    else:np.testing.assert_array_equal(common,q[ix])
    hp=s/(tag+'.h')
    if name.startswith('pair'):
     export_pair(model,hp,esp32s3=True,**opts);mem=pair_memory_report(model,strategy=opts.get('strategy','table'),compact=opts.get('compact',False));params=mem['model_data_bytes']+4;act=mem['activation_bytes'];table=mem['pair_table_bytes']+mem['tile_scratch_bytes']
     wrapper=f'#include "{tag}.h"\n#include "quant.h"\nextern "C" __attribute__((noinline)) void {tag}_predict(const int8_t*x,int32_t*y){{seednet_predict_int8(x,y);for(unsigned i=0;i<{o};i++)y[i]=sn_q31(y[i],{mul});}}\n'
    elif bits==4:
     export_affine(model,hp);params=model.data_bytes+4;act=model.activation_bytes;table=0
     wrapper=f'#include "{tag}.h"\n#include "quant.h"\nextern "C" __attribute__((noinline)) void {tag}_predict(const int8_t*x,int32_t*y){{seednet_predict_int8(x,y);for(unsigned i=0;i<{o};i++)y[i]=sn_q31(y[i],{mul});}}\n'
    else:
     export_affine(model,hp);hp.write_text(hp.read_text().replace('static const int8_t sna_p','alignas(16) static const int8_t sna_p'));params=model.data_bytes+4;act=(width+15)//16*16;table=0
     mult=int(model.layers[0].multiplier)*128
     if not 0<=mult<2**31:raise ValueError(f'{tag}: Q31 multiplier out of range')
     wrapper=f'''#include "{tag}.h"
#include <esp_nn.h>
#if defined(__XTENSA__)
#define SN_FC esp_nn_fully_connected_s8_esp32s3
#else
#define SN_FC esp_nn_fully_connected_s8_ansi
#endif
extern "C" __attribute__((noinline)) void {tag}_predict(const int8_t*x,int32_t*y){{
 alignas(16) int8_t h[{act}]={{0}};alignas(16) int8_t z[{(o+15)//16*16}]={{0}};
 SN_FC(x,0,{ni},sna_p0,0,sna_b0,h,{width},0,0,{mult},0,127);
 SN_FC(h,0,{width},sna_p1,0,sna_b1,z,{o},0,0,{mul},-127,127);
 for(unsigned c=0;c<{o};c++)y[c]=z[c];
}}
'''
    (s/(tag+'.cpp')).write_text(wrapper)
    decl.append(f'extern "C" void {tag}_predict(const int8_t*,int32_t*);')
    reference_tag=f'{ds}_{seed}_pair' if name.startswith('pair_') else tag
    if reference_tag==tag:data += [f'static const int32_t r_{tag}[{n}][{o}]={{',arr(z[ix]),'};']
    entries.append(f'{{"{tag}",{tag}_predict,{params},{act},{table},0,{n},{stride},{o},&x_{ds}[0][0],y_{ds},&r_{reference_tag}[0][0]}},')
    row={'name':tag,'dataset':ds,'seed':seed,'hidden':width,'inputs':ni,'outputs':o,'subset_samples':n,'params':params,'full_holdout_samples':len(yt),'full_holdout_accuracy_pct':float((z.argmax(1)==yt).mean()*100),'subset_accuracy_pct':float((z[ix].argmax(1)==labels).mean()*100)}
    if a.pair_schedules or a.performance_lab:row['schedule_options']=opts if name.startswith('pair') else None
    if a.performance_lab:row['weight_bits']=bits;row['kernel']='seednet_pair' if name.startswith('pair') else 'portable_packed_int4' if bits==4 else 'espnn_int8'
    rows.append(row);print(row,flush=True)
 lines=decl+data+['typedef void (*PredictFn)(const int8_t*,int32_t*);','struct BenchModel {const char* name;PredictFn fn;unsigned params,activation,table,route,samples,stride,outputs;const int8_t* input;const uint8_t* labels;const int32_t* ref;};','static const BenchModel bench_models[]={']+entries+['};','#define BENCH_MODELS (sizeof(bench_models)/sizeof(bench_models[0]))']
 (s/'benchmark_data.h').write_text('\n'.join(lines)+'\n')
 ino=(ROOT/'examples/esp32_benchmark/esp32_benchmark.ino').read_text()
 ino=ino.replace('out[BENCH_OUTPUTS]','out[MAX_OUTPUTS]').replace('BENCH_SAMPLES','m.samples').replace('BENCH_OUTPUTS','m.outputs').replace('bench_samples[i]','m.input+i*m.stride').replace('m.ref[i][j]','m.ref[i*m.outputs+j]').replace('bench_labels[i]','m.labels[i]').replace('bench_samples[(i+r)%m.samples]','m.input+((i+r)%m.samples)*m.stride')
 # m is the per-job reference in timed code; outer loop uses the descriptor too.
 if a.performance_lab:
  # Select optional energy-only firmware at compile time. No pin is selected by default.
  shutil.copyfile(ROOT/'examples/multitask_benchmark/energy.h',s/'energy.h')
  ino='#if defined(SEEDNET_ENERGY_GPIO) && defined(SEEDNET_ENERGY_PROFILE)\n#include "energy.h"\n#else\n'+ino+'\n#endif\n'
 (s/'multitask_benchmark.ino').write_text(ino)
 (s/'metadata.json').write_text(json.dumps({'models':rows,'dataset_attribution':{'har':'UCI Human Activity Recognition Using Smartphones DOI 10.24432/C54S4K, CC BY 4.0','digits':'UCI Optical Recognition of Handwritten Digits DOI 10.24432/C50P49, via scikit-learn, CC BY 4.0','fashion':'Fashion-MNIST, Zalando Research, MIT; official 6000 training subset, 10000 test'},'seeds':[11,22,33],'output_lsb':0.125,'subset':'16 deterministic samples per class; row starts padded for alignment, actual input dimensions unchanged'},indent=2)+'\n')
 print('generated',s)
if __name__=='__main__':main()
