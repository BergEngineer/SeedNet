import tempfile,unittest
import numpy as np
from seednet import AffineNetwork,IntegerModel,export_stationary,export_affine
from seednet.stationary import memory_report,lut_width
from benchmarks.integer_eval import native_integer
class TestStationary(unittest.TestCase):
 def test_exact_fusion_and_partial_tiles(self):
  x=np.random.default_rng(42).standard_normal((12,13)).astype(np.float32)
  for net in [AffineNetwork([13,35,3],[32,None],terms=2,seed=21,block=4),AffineNetwork([13,5,3],[32,None],terms=1,seed=21,block=8),AffineNetwork([13,35,3],[32,16],terms=2,seed=21,block=4)]:
   for bits,abits in [(8,8),(4,6),([4,8],7)]:
    m=IntegerModel(net,x,bits,activation_bits=abits);q=m.quantize_input(x)
    modes=(0,1,4,16,32) if net.layers[-1].buckets is None else (0,)
    for fuse in modes:
     for index in (False,True):
      with tempfile.TemporaryDirectory() as work:native_integer(m,q,work,False,exporter=export_stationary,fuse_width=fuse,indexed=index,arm_dsp=True)
    if abits==6:self.assertLessEqual(np.max(np.abs(q)),31)
 def test_bound_and_guards(self):
  x=np.ones((4,128),np.float32);net=AffineNetwork([128,32,3],[128,None],seed=7,block=128)
  m=IntegerModel(net,x,[4,8],activation_bits=6);self.assertEqual(lut_width(m.layers[0]),2)
  invalid=np.full((1,128),32,np.int8)
  with self.assertRaises(ValueError):m.predict_int(invalid)
  self.assertEqual(memory_report(m,4)['activation_bytes'],4)
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):export_stationary(m,d+'/x.h',fuse_width=3)

 def test_cli_stationary(self):
  from pathlib import Path
  import subprocess
  from seednet.__main__ import main
  x=np.random.default_rng(42).random((20,13),dtype=np.float32);y=np.arange(20)%3
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'data.npz';np.savez(p,x_train=x,y_train=y,x_test=x[:4],y_test=y[:4]);out=Path(d)/'out'
   main(['--npz',str(p),'--model','affine','--hidden','16','--pools','32,dense','--block','4','--terms','2','--bits','4,8','--activation-bits','6','--epochs','2','--schedule','stationary','--fuse-width','1','--indexed','--out',str(out)])
   subprocess.run(['cc','-std=c99','-Wall','-Wextra','-Werror','-O2',str(out/'smoke.c'),'-o',str(out/'smoke')],check=True);subprocess.run([str(out/'smoke')],check=True)
