"""Reproducible randomized portable C export check with ASan and UBSan."""
import argparse,json,os,subprocess,tempfile
from pathlib import Path
import numpy as np
from seednet import AffineNetwork,Network,IntegerModel,export_affine,export_stationary,export_integer,export_pair
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cases',type=int,default=80);p.add_argument('--samples',type=int,default=64);p.add_argument('--seed',type=int,default=20261223);p.add_argument('--sanitize',action='store_true');p.add_argument('--out',type=Path,default=Path('benchmarks/fuzz_export.json'));a=p.parse_args()
 r=np.random.default_rng(a.seed);counts={};checks=0
 if a.cases<1 or a.samples<4:raise ValueError('need positive cases and at least 4 samples')
 for case in range(a.cases):
  ni=int(r.choice([1,3,13,31,32,33,63,64,65,127,128,129,196]));h=int(r.choice([1,3,7,17,31,32,33,65,128]));o=int(r.choice([2,3,5,10,17]));block=int(r.choice([2,4,8,16,32,64,128]));pool=block*int(r.choice([1,2,4,8]));terms=int(r.choice([1,2]));abits=int(r.choice([6,7,8]));bits=[int(r.choice([4,8])),int(r.choice([4,8]))]
  mode=case%5
  if mode==0:net=Network([ni,h,o],seed=case);export=export_affine;opts={};name='dense'
  elif mode==1:net=AffineNetwork([ni,h,o],[pool,None],terms,case,block);export=export_stationary;opts={'fuse_width':int(r.choice([0,1,4,8,16,32])),'indexed':bool(case%2)};name='stationary'
  elif mode==2:net=AffineNetwork([ni,h,o],[pool,None],terms,case,block);export=export_affine;opts={'cache_rows':32 if case%2 else 0};name='affine'
  elif mode==3:net=AffineNetwork([ni,h,o],[pool,None],2,case,block);export=export_pair;opts={'esp32s3':True,'strategy':str(r.choice(['table','stream','direct'])),'unroll':int(r.choice([1,4,8])),'batch':bool(r.integers(0,2)),'compact':bool(r.integers(0,2)),'batch_head':True,'wide_batch':bool(r.integers(0,2))};bits=[8,8];name='pair_' + opts['strategy']
  else:net=Network([ni,h,o],[pool,None],terms,case,block,tile=True);export=export_integer;opts={'tile_cache':bool(case%2)};bits=[8,8];abits=8;name='legacy_tile'
  x=r.normal(size=(16,ni)).astype(np.float32);m=IntegerModel(net,x,bits,activation_bits=abits);q=r.integers(-m.activation_max,m.activation_max+1,size=(a.samples,ni),dtype=np.int8);q[0]=0;q[1]=m.activation_max;q[2]=-m.activation_max;q[3]=np.where(np.arange(ni)%2,m.activation_max,-m.activation_max)
  ref=m.predict_int(q)
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);export(m,d/'brain.h',**opts)
   arr=lambda a:',\n'.join('{'+','.join(map(str,row))+'}' for row in a)
   (d/'check.c').write_text('#include "brain.h"\n#include <stdio.h>\n'+f'static const int8_t samples[{len(q)}][{ni}]={{{arr(q)}}};\nstatic const int32_t ref[{len(q)}][{o}]={{{arr(ref)}}};\n'+'int main(void){for(unsigned i=0;i<sizeof(samples)/sizeof(samples[0]);i++){int32_t out[SEEDNET_OUTPUTS];seednet_predict_int8(samples[i],out);for(unsigned j=0;j<SEEDNET_OUTPUTS;j++)if(out[j]!=ref[i][j]){fprintf(stderr,"mismatch %u %u\\n",i,j);return 1;}}return 0;}\n')
   # Print case for exact reproduction if a compiler or sanitizer raises.
   print(case,name,ni,h,o,block,pool,terms,bits,abits,opts,flush=True)
   flags=['-std=c99','-O1','-Wall','-Wextra','-Werror']+(['-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer','-no-pie'] if a.sanitize else [])
   subprocess.run(['cc',*flags,str(d/'check.c'),'-o',str(d/'check')],check=True)
   subprocess.run([str(d/'check')],check=True,env={**os.environ,'ASAN_OPTIONS':os.environ.get('ASAN_OPTIONS','detect_leaks=0')})
  counts[name]=counts.get(name,0)+1;checks+=len(q)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'seed':a.seed,'cases':a.cases,'samples_per_case':a.samples,'exact_sample_comparisons':checks,'exporters':counts,'sanitized':a.sanitize,'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'note':'Leak detection disabled when unavailable under instrumentation; ASan and UBSan remain active.'},indent=2)+'\n')
 print('PASS',checks,'exact sample comparisons')
if __name__=='__main__':main()
