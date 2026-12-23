"""Blockwise generator keeps a PRNG word for several adjacent connections."""
import csv, tempfile
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,export
from benchmarks.run import native
def main():
    X,Y=load_digits(return_X_y=True);X=(X/16).astype(np.float32)
    xtr,xte,ytr,yte=train_test_split(X,Y,test_size=.25,stratify=Y,random_state=42);xte=np.ascontiguousarray(xte);rows=[]
    for block in (1,4,8,16):
        for terms in (1,2):
            for seed in (11,22,33):
                net=Network([64,128,10],[512,128],terms,seed,block=block).train(xtr,ytr,epochs=80,seed=seed)
                for q in (False,True):
                    with tempfile.TemporaryDirectory() as work:
                        size,scratch,us,err=native(net,q,xte,work)
                    acc=np.mean(net.predict(xte,q).argmax(1)==yte)*100
                    row=dict(block=block,terms=terms,seed=seed,precision='int8-weight' if q else 'fp32',accuracy_pct=acc,model_data_bytes=size,activation_bytes=scratch,latency_us=us,max_error=err)
                    rows.append(row);print(row,flush=True)
    with open('benchmarks/blockwise.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
