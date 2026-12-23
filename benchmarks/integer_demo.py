"""Generate an integer model + the first ten fixed held-out digits, not cherry-picked."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,IntegerModel,export_integer

def main():
    X,Y=load_digits(return_X_y=True)
    xtr,xte,ytr,yte=train_test_split((X/16).astype(np.float32),Y.astype(int),test_size=.25,stratify=Y,random_state=42)
    net=Network([64,128,10],[1024,256],1,11,4).train(xtr,ytr,epochs=80,batch=128,seed=11)
    iq=IntegerModel(net,xtr)
    folder=Path('examples/arduino_integer');folder.mkdir(parents=True,exist_ok=True)
    export_integer(iq,folder/'brain.h',branchless=False)
    x=iq.quantize_input(xte[:10]);p=iq.predict_int(x).argmax(1)
    lines=['/* First ten held-out digits; input samples and labels, not model parameters. */','#ifndef SEEDNET_SAMPLES_H','#define SEEDNET_SAMPLES_H','#include <stdint.h>','#define SAMPLE_COUNT 10','static const int8_t samples[10][64] = {']
    for row in x:lines.append('  {'+','.join(map(str,row))+'},')
    lines += ['};','static const uint8_t expected[10] = {'+','.join(map(str,yte[:10]))+'};','static const uint8_t reference[10] = {'+','.join(map(str,p))+'};','#endif']
    (folder/'samples.h').write_text('\n'.join(lines)+'\n')
    print('Actual labels',yte[:10].tolist(),'Integer predictions',p.tolist())
if __name__=='__main__':main()
