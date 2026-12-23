"""Paired latency experiment with the same weights, generic vs aligned C loops."""
import csv,tempfile
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network
from benchmarks.run import native
def main():
    X,Y=load_digits(return_X_y=True);X=(X/16).astype(np.float32)
    xtr,xte,ytr,yte=train_test_split(X,Y,test_size=.25,stratify=Y,random_state=42);xte=np.ascontiguousarray(xte);rows=[]
    for block in (4,8,16):
        for seed in (11,22,33):
            net=Network([64,128,10],[512,128],1,seed,block=block).train(xtr,ytr,epochs=80,seed=seed)
            for q in (False,True):
                for fast in (False,True):
                    with tempfile.TemporaryDirectory() as work:
                        _,_,us,err=native(net,q,xte,work,fast_blocks=fast)
                    row=dict(block=block,terms=1,seed=seed,precision='int8-weight' if q else 'fp32',fast_blocks=fast,latency_us=us,max_error=err)
                    rows.append(row);print(row,flush=True)
    with open('benchmarks/fastblocks.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
