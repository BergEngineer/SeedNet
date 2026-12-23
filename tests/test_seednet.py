import tempfile,unittest
import numpy as np
from seednet import Network,mapping,quantize
from benchmarks.run import native

class TestSeedNet(unittest.TestCase):
    def test_mapping_known_vector(self):
        ids,signs=mapping(3,8,1,1)
        np.testing.assert_array_equal(ids,[[1,1,5]])
        np.testing.assert_array_equal(signs,[[1,1,-1]])
    def test_validation(self):
        for buckets,seed in [(3,1),(8,0)]:
            with self.assertRaises(ValueError):mapping(4,buckets,seed)
    def test_gradient(self):
        net=Network([4,3],[8],2,123);l=net.layers[0]
        g=np.arange(12,dtype=np.float32).reshape(3,4)/12
        analytical=l.grad(g);numeric=[]
        for i in range(len(l.p)):
            old=l.p[i];l.p[i]=old+.001;plus=(l.weights()*g).sum()
            l.p[i]=old-.001;minus=(l.weights()*g).sum();l.p[i]=old
            numeric.append((plus-minus)/.002)
        np.testing.assert_allclose(analytical,numeric,atol=.0002)
    def test_c_parity(self):
        x=np.random.default_rng(42).standard_normal((12,4)).astype(np.float32)
        for buckets,terms in [(None,1),([8,4],1),([8,4],2)]:
            net=Network([4,5,3],buckets,terms,123)
            for quant in [False,True]:
                with tempfile.TemporaryDirectory() as work:
                    _,_,_,error=native(net,quant,x,work)
                self.assertLess(error,.0005)
    def test_blockwise_parity(self):
        for shape in ([8,16,3],[7,10,3]):
            x=np.random.default_rng(42).standard_normal((12,shape[0])).astype(np.float32)
            for block in (4,8,16):
                for terms in (1,2):
                    net=Network(shape,[16,8],terms,123,block=block)
                    for quant in (False,True):
                        with tempfile.TemporaryDirectory() as work:
                            _,_,_,error=native(net,quant,x,work,fast_blocks=True)
                        self.assertLess(error,.0005)
    def test_train(self):
        x=np.array([[0,0],[0,1],[1,0],[1,1]],np.float32)
        y=np.array([0,1,1,1])
        net=Network([2,8,2],seed=7).train(x,y,epochs=150,batch=4,lr=.03)
        np.testing.assert_array_equal(net.predict(x).argmax(1),y)
if __name__=='__main__':unittest.main()
