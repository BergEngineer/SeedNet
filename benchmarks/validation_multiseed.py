"""Full-holdout multi-seed accuracy and C/Python parity on HAR and digits."""
import argparse,csv,json,tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from seednet import Network,AffineNetwork,IntegerModel,export_affine,export_stationary,export_pair,pair_memory_report
from benchmarks.har_eval import load
from benchmarks.integer_eval import native_integer,fashion
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',default='.data/har');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44,55]);p.add_argument('--datasets',nargs='+',choices=['har','digits','fashion'],default=['har','digits']);p.add_argument('--fashion-cache',default='.data/fashion');p.add_argument('--fashion-train',type=int,default=6000);p.add_argument('--out',type=Path,default=Path('benchmarks/validation_multiseed.csv'));a=p.parse_args()
 rows=[]
 for ds in a.datasets:
  if ds=='har':x,xt,y,yt,_,_=load(a.cache)
  elif ds=='fashion':x,xt,y,yt=fashion(a.fashion_cache,a.fashion_train)
  else:
   xx,yy=load_digits(return_X_y=True);x,xt,y,yt=train_test_split((xx/16).astype(np.float32),yy,random_state=42,stratify=yy,test_size=.25)
  ni=x.shape[1];classes=len(np.unique(y));block=128 if ds=='har' else 64;pool=4*block
  for seed in a.seeds:
   for name,h,pool_arg,bits in [('dense32',32,None,8),('dense_near_budget',9 if ds=='har' else 20 if ds=='digits' else 9,None,8),('dense_near_budget_q4',17 if ds=='har' else 40 if ds=='digits' else 17,None,4),('seednet_fast',128,pool,8),('seednet_balanced',128,pool,[4,8])]:
    net=Network([ni,h,classes],seed=seed) if pool_arg is None else AffineNetwork([ni,h,classes],[pool_arg,None],2,seed,block)
    net.train(x,y,epochs=40,batch=128,seed=seed);net.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits)
    m=IntegerModel(net,x[:2048],bits);q=m.quantize_input(xt)
    with tempfile.TemporaryDirectory() as d:
     if pool_arg is None:pred,_,_,_=native_integer(m,q,d,exporter=export_affine)
     else:pred,_,_,_=native_integer(m,q,d,exporter=export_stationary,fuse_width=32 if name=='seednet_fast' else 4,indexed=True)
    pair_data_bytes=pair_exact=0
    if name=='seednet_fast':
     with tempfile.TemporaryDirectory() as d:
      pp,_,_,_=native_integer(m,q,d,exporter=export_pair,esp32s3=True)
     np.testing.assert_array_equal(pp,pred);pair_data_bytes=pair_memory_report(m)['model_data_bytes']+4;pair_exact=len(xt)
    # HAR/digits fixed, shared real LSB .125 (chosen before holdout results).
    mul=round(m.output_scale*8*(1<<31));assert 0<mul<2**31
    z=np.clip((pred.astype(np.int64)*mul+(1<<30))>>31,-127,127).astype(np.int32)
    row=dict(dataset=ds,seed=seed,model=name,train=len(x),test=len(xt),model_data_bytes=m.data_bytes+4,accuracy_int32_pct=float((pred.argmax(1)==yt).mean()*100),accuracy_int8_pct=float((z.argmax(1)==yt).mean()*100),balanced_accuracy_int8_pct=float(balanced_accuracy_score(yt,z.argmax(1))*100),native_exact=len(xt),pair_data_bytes=pair_data_bytes,pair_exact=pair_exact)
    rows.append(row);print(row,flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
 a.out.with_suffix('.json').write_text(json.dumps({'seeds':a.seeds,'datasets':a.datasets,'epochs':40,'qat_epochs':8,'common_final_lsb':0.125,'digits_split_seed':42,'fashion_train':a.fashion_train,'note':'No physical timing; C portable INT32 exact to Python; fixed Q31 output boundary assessed host','numpy':np.__version__},indent=2)+'\n')
if __name__=='__main__':main()
