"""Paired host benchmark for the exact same network with alternative sign code."""
import csv,tempfile
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network
from benchmarks.run import native
def main():
    X,Y=load_digits(return_X_y=True);X=(X/16).astype(np.float32)
    xtr,xte,ytr,yte=train_test_split(X,Y,test_size=.25,stratify=Y,random_state=42)
    xte=np.ascontiguousarray(xte);rows=[]
    for terms in [1,2]:
        for seed in [11,22,33]:
            net=Network([64,128,10],[512,128],terms,seed).train(xtr,ytr,epochs=80,seed=seed)
            for quant in [False,True]:
                for branchless in [False,True]:
                    with tempfile.TemporaryDirectory() as work:
                        _,_,us,error=native(net,quant,xte,work,branchless)
                    row=dict(terms=terms,seed=seed,quant=quant,branchless=branchless,latency_us=us,max_error=error)
                    rows.append(row);print(row,flush=True)
    with open('benchmarks/optimization.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
