"""Recreate the optimized Arduino header with the fixed training protocol."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,export
def main():
    X,Y=load_digits(return_X_y=True);X=(X/16).astype(np.float32)
    x,_,y,_=train_test_split(X,Y,test_size=.25,stratify=Y,random_state=42)
    net=Network([64,128,10],[512,128],1,11,block=4).train(x,y,epochs=80,seed=11)
    export(net,'examples/arduino/brain.h',quant=True,fast_blocks=True)
if __name__=='__main__':main()
