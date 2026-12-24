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
    for opts in ({'strategy':'stream','unroll':4},{'strategy':'direct'},{'unroll':8,'batch':True},{'compact':True,'batch_head':True,'batch':True,'wide_batch':True},{'strategy':'direct','compact':True,'batch_head':True}):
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
   for kwargs in ({'strategy':'invalid'},{'unroll':2},{'batch':True},{'batch_head':True},{'wide_batch':True},{'esp32s3':True,'wide_batch':True}):
    with self.assertRaises(ValueError):export_pair(m,Path(d)/'brain.h',**kwargs)

 def test_compact_exact_bias_and_routes(self):
  rng=np.random.default_rng(42)
  m=IntegerModel(AffineNetwork([64,33,3],[128,None],2,11,32),rng.normal(size=(16,64)).astype(np.float32))
  m.layers[0].bias[:]=np.arange(33,dtype=np.int32)-16
  m.layers[1].bias[:]=[-32768,32767,50000]
  base=pair_memory_report(m);info=pair_memory_report(m,compact=True)
  self.assertEqual(info['bias_bits'],[8,32]);self.assertEqual(info['bias_bytes_saved'],99)
  self.assertTrue(info['packed_routes']);self.assertLess(info['route_bytes'],base['route_bytes'])
  q=rng.integers(-127,128,size=(48,64),dtype=np.int8)
  with tempfile.TemporaryDirectory() as d:
   native_integer(m,q,d,exporter=export_pair,compact=True)
   h=(Path(d)/'model.h').read_text()
   self.assertIn('static const int8_t sna_b0',h);self.assertIn('static const int32_t sna_b1',h)
   self.assertIn('static const uint8_t sn_pair_routes',h)
  m.layers[0].bias[0]=32767
  self.assertEqual(pair_memory_report(m,compact=True)['bias_bits'],[16,32])
