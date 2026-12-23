import tempfile,unittest
from pathlib import Path
import numpy as np
from seednet import AffineNetwork,Network,IntegerModel,export_pair,pair_memory_report
from seednet.affine import pack4
from seednet.core import quantize
from benchmarks.integer_eval import native_integer
class TestPair(unittest.TestCase):
 def test_general_shapes(self):
  r=np.random.default_rng(42)
  for ni,h,o,b,k in [(1,1,2,2,1),(13,35,3,4,8),(65,33,7,16,4),(192,128,6,128,4),(196,31,10,64,8),(129,7,17,8,2),(64,128,10,64,4),(65,35,3,2,32)]:
   for abits in (6,8):
    with self.subTest(shape=(ni,h,o),abits=abits):
     x=r.normal(size=(16,ni)).astype(np.float32)
     m=IntegerModel(AffineNetwork([ni,h,o],[b*k,None],2,11,b),x,activation_bits=abits)
     q=r.integers(-m.activation_max,m.activation_max+1,size=(24,ni),dtype=np.int8);q[0]=m.activation_max;q[1]=-m.activation_max;q[2]=0
     for simd in (False,True):
      with tempfile.TemporaryDirectory() as d:native_integer(m,q,d,exporter=export_pair,esp32s3=simd)
     self.assertGreater(pair_memory_report(m)['route_bytes'],0)
 def test_large_multiplier_saturation(self):
  x=np.array([[-1.,1.],[1.,-1.],[0.,0.]],np.float32)
  m=IntegerModel(AffineNetwork([2,4,2],[8,None],2,5,2),x)
  # Valid int32 Q24 multipliers may jump by more than one output code.
  m.layers[0].multiplier=2**31-1
  q=np.array([[127,-127],[-127,127],[1,-1],[0,0]],np.int8)
  with tempfile.TemporaryDirectory() as d:native_integer(m,q,d,exporter=export_pair)
 def test_invalid_export(self):
  x=np.ones((4,8),np.float32)
  for m in [IntegerModel(Network([8,3,2]),x),IntegerModel(AffineNetwork([8,3,2],[8,None],1,1,4),x),IntegerModel(AffineNetwork([8,3,2],[8,None],2,1,4),x,[4,8])]:
   with tempfile.TemporaryDirectory() as d:
    with self.assertRaises(ValueError):export_pair(m,Path(d)/'brain.h')
 def test_guards(self):
  for q in ([256],[-256],[8],[-8],[1.5],[np.nan]):
   with self.assertRaises(ValueError):pack4(q)
  np.testing.assert_array_equal(pack4(np.array([-7,7,0],dtype=np.int64)),np.array([121,0],np.uint8))
  for x in ([],[np.nan],[np.inf],[1j]):
   with self.assertRaises(ValueError):quantize(x)
  for dims in ([1,0],[1,1.5],[True,2]):
   with self.assertRaises(ValueError):Network(dims)
  for b in ([0],[3],[-1]):
   with self.assertRaises(ValueError):Network([2,2],b)
  n=Network([2,2])
  for x,y in [(np.ones((2,2)),[-1,0]),(np.ones((2,2)),[0,2]),(np.ones((2,2)),[0.,1.]),(np.ones((2,1)),[0,1]),(np.zeros((0,2)),[])]:
   with self.assertRaises(ValueError):n.train(x,y,epochs=1)
  m=IntegerModel(n,np.eye(2))
  for x in ([np.nan,1],[1],[[1,2,3]]):
   with self.assertRaises(ValueError):m.quantize_input(x)
