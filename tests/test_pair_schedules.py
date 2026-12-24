"""Exact schedule transformations preserve logits, including partial tiles."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from seednet import AffineNetwork,IntegerModel,export_pair,pair_memory_report
from benchmarks.integer_eval import native_integer
class TestPairSchedules(unittest.TestCase):
 def test_partial_and_small_shapes(self):
  rng=np.random.default_rng(411)
  for ni,h,o,b,k in [(1,1,2,2,1),(13,35,3,4,8),(33,33,7,32,4),(64,64,10,32,8),(65,33,7,16,4),(192,128,6,128,4),(196,31,10,64,8),(129,7,17,8,2),(65,35,3,2,32)]:
   for activation_bits in (6,8):
    m=IntegerModel(AffineNetwork([ni,h,o],[b*k,None],2,11,b),rng.normal(size=(16,ni)).astype(np.float32),activation_bits=activation_bits)
    q=rng.integers(-m.activation_max,m.activation_max+1,size=(24,ni),dtype=np.int8);q[0]=m.activation_max;q[1]=-m.activation_max;q[2]=0
    for opts in ({'strategy':'stream','unroll':4},{'strategy':'direct'},{'unroll':8,'batch':True}):
     with self.subTest(shape=(ni,h,o,b,k),opts=opts):
      with tempfile.TemporaryDirectory() as d:native_integer(m,q,d,exporter=export_pair,esp32s3=True,**opts)
  self.assertEqual(pair_memory_report(m,strategy='direct')['route_bytes'],0)
  self.assertEqual(pair_memory_report(m,strategy='direct')['pair_table_bytes'],0)
  self.assertEqual(pair_memory_report(m,strategy='stream')['accumulator_bytes'],4*h)
 def test_all_cancelled_route(self):
  # Force both signed terms onto one dictionary row with opposite signs.
  net=AffineNetwork([4,1,2],[4,None],2,11,4)
  net.layers[0].signs[0,:]=1;net.layers[0].signs[1,:]=-1
  m=IntegerModel(net,np.eye(4))
  q=np.array([[127,-127,0,1],[0,0,0,0]],dtype=np.int8)
  self.assertEqual(pair_memory_report(m,strategy='direct')['tile_scratch_bytes'],0)
  with tempfile.TemporaryDirectory() as d:
   native_integer(m,q,d,exporter=export_pair,strategy='direct')
   import subprocess
   subprocess.run(['cc','-std=c99','-D_POSIX_C_SOURCE=200809L','-Wall','-Wextra','-Werror','-c',str(Path(d)/'runner.c'),'-o',str(Path(d)/'runner.o')],check=True)
 def test_options(self):
  m=IntegerModel(AffineNetwork([8,4,2],[8,None],2,11,4),np.eye(8))
  with tempfile.TemporaryDirectory() as d:
   for kwargs in ({'strategy':'invalid'},{'unroll':2},{'batch':True}):
    with self.assertRaises(ValueError):export_pair(m,Path(d)/'brain.h',**kwargs)
