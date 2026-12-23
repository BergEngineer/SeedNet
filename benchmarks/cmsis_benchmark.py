"""Compare official CMSIS-NN v8.0.0 dense FC kernels with SeedNet on HAR.

Uses the same trained seed-11 models and symmetric weight quantization. Both
pipelines produce final INT8 logits, requantized with training-only scale and
CMSIS single-round Q24-equivalent rounding. ARM comparison uses linked Thumb
functional emulation, not physical cycles. Native CMSIS scalar is an exactness
check only, never called an optimized baseline.
"""
import argparse,csv,ctypes as ct,hashlib,io,json,platform,subprocess,tarfile,tempfile,urllib.request
from pathlib import Path
import numpy as np
from seednet import export_stationary
from seednet.affine import pack4
from benchmarks.har_eval import CONFIGS,load,train
from benchmarks.board_pack import MODELS
from benchmarks.arm_emulation import ThumbRunner
from benchmarks.tile_arm import LAYOUT

CMSIS_URL='https://codeload.github.com/ARM-software/CMSIS-NN/tar.gz/refs/tags/v8.0.0'
CMSIS_SHA256='e6963ee017e12b091bb3896b44e4866140d83d78c11cf7af7f469ddb551a4746'
SOURCES=['Source/FullyConnectedFunctions/arm_fully_connected_s8.c','Source/FullyConnectedFunctions/arm_fully_connected_s4.c','Source/NNSupportFunctions/arm_nn_vec_mat_mult_t_s8.c','Source/NNSupportFunctions/arm_nn_vec_mat_mult_t_s4.c']
SHIM='#ifndef SEEDNET_FREESTANDING_STRING_H\n#define SEEDNET_FREESTANDING_STRING_H\n#include <stddef.h>\n#define memcpy __builtin_memcpy\n#define memset __builtin_memset\n#endif\n'

def cmsis_source(cache):
 p=Path(cache);p.mkdir(parents=True,exist_ok=True);target=p/'CMSIS-NN-8.0.0';arch=p/'cmsis.tar.gz'
 if not arch.exists():
  with urllib.request.urlopen(CMSIS_URL,timeout=120) as r:data=r.read()
  if hashlib.sha256(data).hexdigest()!=CMSIS_SHA256:raise ValueError('CMSIS source checksum mismatch')
  arch.write_bytes(data)
 if hashlib.sha256(arch.read_bytes()).hexdigest()!=CMSIS_SHA256:raise ValueError('CMSIS source checksum mismatch')
 if not (target/'Include/arm_nnfunctions.h').exists():
  with tarfile.open(arch,'r:gz') as t:
   for member in t.getmembers():
    if not member.isfile():continue
    dest=(p/member.name).resolve()
    if not dest.is_relative_to(p.resolve()):raise ValueError('unsafe tar member')
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(t.extractfile(member).read())
 return target

def final_multiplier(model,xtr):
 # Fit using calibration TRAINING data only. Convert both outputs to common symmetric INT8 interface.
 logits=model.predict_int(model.quantize_input(xtr[:2048]));maxabs=max(int(np.max(np.abs(logits.astype(np.int64)))),1)
 m=max(1,int(round(127*(1<<24)/maxabs)))
 if m>2**31-1:raise OverflowError('final multiplier cannot fit int32')
 return m

def final_ref(model,inputs,m):
 return np.clip((model.predict_int(inputs).astype(np.int64)*m+(1<<23))>>24,-127,127).astype(np.int32)

def write_cmsis(model,m,folder):
 a,b=model.layers;assert len(model.layers)==2 and not a.source.buckets and not b.source.buckets
 lines=['#include <stdint.h>','#include "arm_nnfunctions.h"']
 for i,q in enumerate(model.layers):
  arr=pack4(q.weights) if q.bits==4 else q.weights
  # CMSIS S4 API accepts int8 pointer to two nibbles per byte.
  arr=arr.view(np.int8) if q.bits==4 else arr
  lines += [f'static const int8_t w{i}[] = {{{",".join(map(str,arr))}}};',f'static const int32_t b{i}[] = {{{",".join(map(str,q.bias))}}};']
 for i,q in enumerate(model.layers):
  l=q.source;mult=q.multiplier if i==0 else m;minimum=0 if i==0 else -127
  lines += [f'static const cmsis_nn_dims in{i}={{.n=1,.c={l.ni}}}, filt{i}={{.n={l.ni},.c={l.no}}}, out{i}={{.n=1,.c={l.no}}}, bias{i}={{.c={l.no}}};',f'static const cmsis_nn_fc_params f{i}={{.input_offset=0,.filter_offset=0,.output_offset=0,.activation={{.min={minimum},.max=127}}}};',f'static const cmsis_nn_per_tensor_quant_params q{i}={{.multiplier={mult},.shift=7}};']
 lines += [f'void predict(const int8_t*x,int32_t*y){{ int8_t h[{a.source.no}],z[{b.source.no}]; cmsis_nn_context ctx={{.buf=0,.size=0}};',f' arm_fully_connected_s{a.bits}(&ctx,&f0,&q0,&in0,x,&filt0,w0,&bias0,b0,&out0,h);',f' arm_fully_connected_s{b.bits}(&ctx,&f1,&q1,&in1,h,&filt1,w1,&bias1,b1,&out1,z);',f' for(unsigned i=0;i<{b.source.no};i++)y[i]=z[i]; }}']
 (folder/'model.c').write_text('\n'.join(lines)+'\n')

def write_seednet(model,m,folder,fuse):
 export_stationary(model,folder/'brain.h',fuse_width=fuse,indexed=True,arm_dsp=True)
 (folder/'model.c').write_text(f'#include "brain.h"\nvoid predict(const int8_t*x,int32_t*y){{ seednet_predict_int8(x,y); for(unsigned i=0;i<SEEDNET_OUTPUTS;i++){{ int64_t q=((int64_t)y[i]*INT32_C({m})+INT64_C(8388608))>>24; y[i]=q>127?127:q< -127?-127:(int32_t)q; }} }}\n')

def native_exact(folder,sources,includes,inputs,ref):
 lib=folder/'native.so';cmd=['cc','-std=c99','-O3','-fPIC','-shared','-DCMSIS_NN_USE_SINGLE_ROUNDING',*[f'-I{x}' for x in includes],str(folder/'model.c'),*map(str,sources),'-o',str(lib)]
 subprocess.run(cmd,check=True);obj=ct.CDLL(str(lib.resolve()));ia=np.ctypeslib.ndpointer(dtype=np.int8,flags='C_CONTIGUOUS');oa=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');obj.predict.argtypes=[ia,oa];obj.predict.restype=None
 out=np.empty_like(ref);inputs=np.ascontiguousarray(inputs)
 for i,v in enumerate(inputs):obj.predict(v,out[i])
 np.testing.assert_array_equal(out,ref)

def arm_exact(folder,sources,includes,inputs,ref,zig,opt,cpu):
 shim=folder/'shim';shim.mkdir(exist_ok=True);(shim/'string.h').write_text(SHIM);(folder/'layout.ld').write_text(LAYOUT);elf=folder/f'{cpu}_{opt}.elf'
 cmd=[zig,'cc','-target','thumb-freestanding-eabi','-mcpu='+cpu,'-'+opt,'-ffreestanding','-fno-unwind-tables','-fno-asynchronous-unwind-tables','-nostdlib','-DCMSIS_NN_USE_SINGLE_ROUNDING',f'-I{shim}',*[f'-I{x}' for x in includes],'-Wl,-e,predict','-Wl,-T,'+str(folder/'layout.ld'),str(folder/'model.c'),*map(str,sources),'-o',str(elf)]
 subprocess.run(cmd,check=True);runner=ThumbRunner(elf);counter=ThumbRunner(elf);count,stack,out=counter.count(inputs[0],len(ref[0]));np.testing.assert_array_equal(out,ref[0]);assert count>0
 for i,v in enumerate(inputs):np.testing.assert_array_equal(runner.predict(v,len(ref[i])),ref[i])
 return dict(samples_exact=len(inputs),instructions=count,stack_bytes=stack,text_bytes=runner.sizes.get('.text',0),rodata_bytes=runner.sizes.get('.rodata',0))

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',default='.data/har');p.add_argument('--cmsis-cache',default='.data/cmsis_nn');p.add_argument('--zig',default='zig');p.add_argument('--out',default='benchmarks/cmsis_har.csv');p.add_argument('--case');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);a=p.parse_args()
 src=cmsis_source(a.cmsis_cache);sources=[src/f for f in SOURCES];includes=[src/'Include'];x,xt,y,yt,s,st=load(a.cache);rows=[];outpath=Path(a.out)
 for name,case,bits,fuse in MODELS:
  if a.case and a.case!=name:continue
  c=next(c for c in CONFIGS if c[0]==case);c=(*c[:-1],bits)
  for seed in a.seeds:
   model=train(c,x,y,seed);q=model.quantize_input(xt);m=final_multiplier(model,x);ref=final_ref(model,q,m);acc=float((ref.argmax(1)==yt).mean()*100)
   with tempfile.TemporaryDirectory() as work:
    folder=Path(work)
    if fuse is None:write_cmsis(model,m,folder);used_sources=sources;inc=includes;kernel='cmsis_nn_v8_fc'
    else:write_seednet(model,m,folder,fuse);used_sources=[];inc=[];kernel='seednet_stationary'
    native_exact(folder,used_sources,inc,q,ref)
    for opt in ('Os','O3'):
     r=dict(model=name,kernel=kernel,precision=str(bits),seed=seed,target='cortex_m4',optimization=opt,model_bytes=model.data_bytes+4,accuracy_int8_logits_pct=acc,native_exact=len(q),**arm_exact(folder,used_sources,inc,q[:256],ref[:256],a.zig,opt,'cortex_m4'))
     rows.append(r);print(r,flush=True)
     with outpath.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
 outpath.with_suffix('.json').write_text(json.dumps(dict(dataset='UCI HAR, official subject-disjoint split, train 40+8 epochs',seeds=a.seeds,cmsis_version='8.0.0',cmsis_sha256=CMSIS_SHA256,compiler=subprocess.check_output([a.zig,'version'],text=True).strip(),meaning='full native exact INT8 output parity; first 256 fixed ARM inputs exact, first-input instructions/kernel stack; linked kernel only, not hardware timing; +4 bytes for final requant multiplier'),indent=2)+'\n')
if __name__=='__main__':main()
