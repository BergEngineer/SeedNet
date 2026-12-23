import tempfile,unittest
import numpy as np
from seednet import Network,IntegerModel
from benchmarks.integer_eval import native_integer

class TestInteger(unittest.TestCase):
    def test_exact_c_parity(self):
        for shape in ([8,16,3],[7,10,3]):
            x=np.random.default_rng(42).standard_normal((12,shape[0])).astype(np.float32)
            for buckets,terms,block in [(None,1,1),([16,8],1,4),([16,8],2,8),([16,None],1,4)]:
                net=Network(shape,buckets,terms,123,block=block)
                model=IntegerModel(net,x)
                for branchless in (True,False):
                    with tempfile.TemporaryDirectory() as d:
                        y,size,scratch,_=native_integer(model,model.quantize_input(x),d,branchless)
                    self.assertEqual(y.dtype,np.int32)
                    self.assertEqual(scratch,shape[1])
                    self.assertEqual(size,model.data_bytes)
    def test_integer_limits(self):
        net=Network([4,3],seed=7)
        x=np.ones((4,4),np.float32)
        model=IntegerModel(net,x)
        invalid=np.full((1,4),-128,np.int8)
        with self.assertRaises(ValueError):model.predict_int(invalid)
        net.layers[0].b[0]=1e20
        with self.assertRaises(OverflowError):IntegerModel(net,x)
    def test_integer_relu_saturation(self):
        np.testing.assert_array_equal(IntegerModel._relu(np.array([-100,0,1,127,128,10000],np.int64),1<<24),[0,0,1,127,127,127])
