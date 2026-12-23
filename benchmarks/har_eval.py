"""Subject-disjoint UCI HAR benchmark on inertial windows, not image data."""
import argparse,csv,hashlib,io,json,tempfile,urllib.request,zipfile,platform,subprocess,copy
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from seednet import Network,AffineNetwork,IntegerModel,export_affine,export_stationary
from seednet.stationary import memory_report
from benchmarks.integer_eval import native_integer

URL='https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip'
SHA256='c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031'
CHANNELS=['total_acc_x','total_acc_y','total_acc_z','body_gyro_x','body_gyro_y','body_gyro_z']
# Name, hidden, pool, block, terms, weights precision.
CONFIGS=[('dense13',13,None,32,1,8),('dense32',32,None,32,1,8),('dense32q4',32,None,32,1,4),('dense64',64,None,32,1,8),('affine32',128,[1024,None],32,1,[4,8]),('affine64',128,[1024,None],64,1,[4,8]),('affine128_2',128,[1024,None],128,2,8),('affine128small_2',128,[512,None],128,2,8),('dense9',9,None,32,1,8),('dense17q4',17,None,32,1,4),('bottleneck6x32',(6,32),None,32,1,8),('bottleneck8x32q4',(8,32),None,32,1,4)]

def load(cache):
 p=Path(cache);p.mkdir(parents=True,exist_ok=True);zpath=p/'har.zip'
 if not zpath.exists():
  with urllib.request.urlopen(URL,timeout=180) as r:payload=r.read()
  if hashlib.sha256(payload).hexdigest()!=SHA256:raise ValueError('unexpected UCI archive checksum; verify source')
  zpath.write_bytes(payload)
 if hashlib.sha256(zpath.read_bytes()).hexdigest()!=SHA256:raise ValueError('UCI archive checksum mismatch')
 with zipfile.ZipFile(zpath) as outer:
  with zipfile.ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as z:
   def read(split):
    root='UCI HAR Dataset/'+split+'/'
    channels=[]
    for ch in CHANNELS:
     x=np.loadtxt(io.BytesIO(z.read(root+'Inertial Signals/'+ch+'_'+split+'.txt')),dtype=np.float32)
     if x.ndim!=2 or x.shape[1]!=128:raise ValueError('unexpected HAR window')
     channels.append(x.reshape(len(x),32,4).mean(axis=2,dtype=np.float32))
    features=np.concatenate(channels,axis=1);features=np.clip(features,-4,4)/np.float32(4)
    y=np.loadtxt(io.BytesIO(z.read(root+'y_'+split+'.txt')),dtype=int)-1
    subjects=np.loadtxt(io.BytesIO(z.read(root+'subject_'+split+'.txt')),dtype=int)
    assert len(y)==len(features)==len(subjects)
    return features,y,subjects
   x,y,s=read('train');xt,yt,st=read('test')
 if set(s)&set(st):raise ValueError('subject leakage')
 return x,xt,y,yt,s,st

def train(c,x,y,seed):
 name,h,b,block,terms,bits=c
 dims=[x.shape[1],*(h if isinstance(h,tuple) else [h]),6]
 net=AffineNetwork(dims,b,terms,seed,block) if b else Network(dims,seed=seed)
 net.train(x,y,epochs=40,batch=128,seed=seed);net.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits)
 return IntegerModel(net,x[:2048],bits)

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',default='.data/har');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out',default='benchmarks/har.csv');p.add_argument('--zig');p.add_argument('--case');a=p.parse_args();rows=[];arm=[]
 x,xt,y,yt,s,st=load(a.cache);out=Path(a.out)
 for c in CONFIGS:
  name,h,b,block,terms,bits=c
  if a.case and a.case!=name:continue
  if not a.case and name in ('dense9','dense17q4','bottleneck6x32','bottleneck8x32q4'):continue
  for seed in a.seeds:
   m=train(c,x,y,seed);qx=m.quantize_input(xt)
   modes=[-2] if b is None else [-1,0,8,16,32]
   for mode in modes:
    with tempfile.TemporaryDirectory() as work:
     if mode<0:pred,size,activation,lat=native_integer(m,qx,work,False,exporter=export_affine,cache_rows=128 if mode==-1 else 0)
     else:pred,size,activation,lat=native_integer(m,qx,work,False,exporter=export_stationary,fuse_width=mode)
    label='dense' if mode==-2 else 'v12_cache128' if mode==-1 else f'stationary_f{mode}'
    r=dict(model=name,seed=seed,kernel=label,model_bytes=size,activation_bytes=activation,accuracy_pct=float((pred.argmax(1)==yt).mean()*100),balanced_accuracy_pct=float(balanced_accuracy_score(yt,pred.argmax(1))*100),latency_us=lat)
    rows.append(r);print(r,flush=True)
    with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
    if a.zig and seed==11 and mode in (-2,-1,0,16):
     from benchmarks.stationary_arm import measure
     rr=dict(model=name,seed=seed,kernel=label,**measure(m,xt[:256],a.zig,mode));arm.append(rr);print('ARM',rr,flush=True)
     with out.with_name(out.stem+'_arm.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rr);w.writeheader();w.writerows(arm)
 out.with_suffix('.json').write_text(json.dumps(dict(dataset='UCI HAR, DOI 10.24432/C54S4K',sha256=SHA256,train=len(x),test=len(xt),train_subjects=sorted(set(map(int,s))),test_subjects=sorted(set(map(int,st))),features=len(x[0]),channels=CHANNELS,epochs=40,qat_epochs=8,seeds=a.seeds,platform=platform.platform(),numpy=np.__version__,meaning='pre-windowed filtered inertial signals, each 128 time samples reduced to 32 four-sample means per channel; clip [-4,4] and divide by 4, no test-derived normalization; subject-disjoint official split; 256 first test inputs for ARM if enabled'),indent=2)+'\n')
if __name__=='__main__':main()
