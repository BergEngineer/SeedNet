import tempfile,unittest
import numpy as np
from seednet import AffineNetwork,Network,IntegerModel,export_affine,export_integer
from seednet.affine import affine_mapping,pack4,scratch_bytes
from benchmarks.integer_eval import native_integer
from seednet.__main__ import main

class TestAffine(unittest.TestCase):
 def test_schedule(self):
  ids,signs=affine_mapping(35,65,128,123,1,4)
  for tile in range(8):
   positions=ids[0,np.arange(32)*35+tile*4]//4
   self.assertEqual(len(set(positions)),32)
   self.assertTrue(np.all(ids[0,np.arange(65)*35+tile*4]%4==0))
  self.assertEqual(set(np.unique(signs)),{-1.,1.})
 def test_pack(self):
  np.testing.assert_array_equal(pack4(np.array([-7,7,-1,0,1],np.int8)),[0x79,0x0f,0x01])
  with self.assertRaises(ValueError):pack4(np.array([-8],np.int8))
 def test_exact_parity(self):
  x=np.random.default_rng(42).standard_normal((12,13)).astype(np.float32)
  for net in [AffineNetwork([13,35,3],[32,16],terms=2,seed=21,block=4),Network([13,35,3],seed=21)]:
   for bits in (8,4,[4,8]):
    m=IntegerModel(net,x,bits)
    for cache in (0,32,64):
     with tempfile.TemporaryDirectory() as work:native_integer(m,m.quantize_input(x),work,False,exporter=export_affine,cache_rows=cache,arm_dsp=True)
  m=IntegerModel(AffineNetwork([13,65,3],[32,None],seed=21,block=4),x,[4,8]);self.assertEqual(scratch_bytes(m,32),160)
  with tempfile.TemporaryDirectory() as work:
   with self.assertRaises(ValueError):export_integer(m,work+'/bad.h')
   with self.assertRaises(ValueError):export_affine(m,work+'/bad.h',cache_rows=16)
 def test_qat_and_cli(self):
  x=np.random.default_rng(3).random((20,13),dtype=np.float32);y=np.arange(20)%3;n=AffineNetwork([13,16,3],[32,None],seed=21,block=4);old=n.layers[0].p.copy();n.train(x,y,epochs=2,qat_bits=[4,8]);self.assertFalse(np.array_equal(old,n.layers[0].p))
  with tempfile.TemporaryDirectory() as d:
   from pathlib import Path
   import subprocess
   p=Path(d)/'data.npz';np.savez(p,x_train=x,y_train=y,x_test=x[:4],y_test=y[:4]);out=Path(d)/'out'
   main(['--npz',str(p),'--hidden','16','--pools','32,dense','--block','4','--bits','4,8','--epochs','2','--qat-epochs','1','--cache-rows','32','--out',str(out)])
   subprocess.run(['cc','-std=c99','-O2',str(out/'smoke.c'),'-o',str(out/'smoke')],check=True);subprocess.run([str(out/'smoke')],check=True)
