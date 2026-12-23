import tempfile,unittest
import numpy as np
from seednet import Network,IntegerModel,export,export_integer
from seednet.core import tile_mapping
from benchmarks.integer_eval import native_integer

class TestTiles(unittest.TestCase):
    def test_tile_mapping(self):
        ids,signs=tile_mapping(13,5,32,1,2,8)
        self.assertEqual(ids.shape,(2,65))
        for row in range(5):
            for k,width in [(0,8),(8,5)]:
                b=row*13+k
                np.testing.assert_array_equal(ids[:,b:b+width], ids[:,b,None]+np.arange(width))
                np.testing.assert_array_equal(signs[:,b:b+width],np.repeat(signs[:,b,None],width,axis=1))
                self.assertTrue(np.all(ids[:,b]%8==0))
        for blocks in [0,3,64]:
            with self.assertRaises(ValueError):tile_mapping(13,5,32,1,1,blocks)
    def test_exact_parity(self):
        for shape in ([13,16,3],[16,8,2]):
            x=np.random.default_rng(42).standard_normal((11,shape[0])).astype(np.float32)
            for terms,block,pools in [(1,4,[32,16]),(2,8,[32,16]),(1,16,[32,None])]:
                m=IntegerModel(Network(shape,pools,terms,123,block,tile=True),x)
                for options in ({},{'tile_cache':True},{'tile_specialized':True},{'tile_cache':True,'arm_dsp':True}):
                    with tempfile.TemporaryDirectory() as work:native_integer(m,m.quantize_input(x),work,False,**options)
        x=np.ones((4,16),np.float32)
        m=IntegerModel(Network([16,8,3],[32,16],2,123,4),x)
        with tempfile.TemporaryDirectory() as work:native_integer(m,m.quantize_input(x),work,False,unroll=True)
    def test_training_and_float_guard(self):
        x=np.random.default_rng(42).random((20,13),dtype=np.float32);y=np.arange(20)%3
        net=Network([13,16,3],[32,None],1,123,8,tile=True);old=net.layers[0].p.copy();net.train(x,y,epochs=3,batch=10)
        self.assertFalse(np.array_equal(old,net.layers[0].p))
        with tempfile.TemporaryDirectory() as work:
            with self.assertRaises(ValueError):export(net,work+'/fp.h')
            export_integer(IntegerModel(net,x),work+'/int.h')
