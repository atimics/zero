import unittest
from dialect import *

class Tests(unittest.TestCase):
    def test_composition(self):
        t=np.array([[i,2,j] for i in (0,1) for j in (0,1) if i!=1 or j!=1]*400)
        y=np.column_stack((t[:,0],t[:,2],t[:,0],t[:,2]))
        d=fit_listener(t,y,3,None)
        self.assertTrue((decode(d,np.array([[1,2,1]]))>.8).all())
        self.assertFalse(np.allclose(decode(d,t),decode(d,t[:,::-1])))
        np.testing.assert_allclose(decode(d,t,True),decode(d,t[:,::-1],True))

    def test_private(self):
        x=np.zeros((2,17),int)
        x[1,[3,4,5,6,10,11,12,13,14,15,16]]=1
        np.testing.assert_array_equal(*evidence95(x,0))
        x[1]=0
        x[1,[0,1,2,7,8,9,13,14,15,16]]=1
        np.testing.assert_array_equal(*evidence95(x,1))

    def test_reload(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            d=serial(dict(axes=[(1,0,np.ones(4))]))
            (p/'dialect1.json').write_text(json.dumps(dict(vocab=[],models=[d])))
            _,models=load96(p,1)
            self.assertEqual(encode(np.array([[0,1]]),models[0]['axes'])[0],1)
