import unittest
from reflect import *

class Memory(unittest.TestCase):
    def test_local_and_late(self):
        minds=[Mind(),Mind()]
        d=np.array([[1,2,0,1,2,0,0,6,0,0,7,1,1]])
        adapter=Reflection(minds,d)
        b=Book(1,2)
        b.trust[1,0]=.5
        for i in range(2):
            adapter.adjust('give',i,np.array([0]),b,1,np.zeros((1,2)))
        self.assertTrue(all(not m.count.any() for m in minds))
        _,_,_,cache=adapter.forecasts[0]
        minds[0].learn(cache,np.ones(1))
        self.assertFalse(minds[1].count.any())
        self.assertEqual(minds[0].count.sum(),4)
        self.assertEqual(minds[0].count[0,0].sum(),0)
        self.assertGreater(minds[0].loss[2,0],.25)
        self.assertTrue(np.all(minds[0].loss[[0,1,3,4,5,6,7]]==.25))

    def test_no_private_leak(self):
        data=np.array([[1,2,0,0,1,0,1,4,0,1,5,2,0],[1,2,0,1,2,1,0,4,0,1,1,1,1]])
        minds=[Mind(),Mind()]
        minds[0].count[:,:,1]=np.arange(4096)
        a=Reflection(minds,data)
        b=Book(2,1)
        z=np.zeros((2,2))
        a.adjust('give',0,np.arange(2),b,1,z)
        np.testing.assert_array_equal(z[0],z[1])
        self.assertEqual(minds[0].updates,0)

    def test_resume(self):
        import tempfile
        minds=[Mind(),Mind()]
        p=np.zeros((1,PROJ.shape[1]))
        p[0,:2]=.5
        minds[1].reinforce(np.array([2]),p,np.array([1]),np.array([1.]))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'m.npz'
            save(path,minds)
            new=restore_minds(path)
            np.testing.assert_array_equal(new[1].actor,minds[1].actor)
            self.assertGreater(new[1].actor[2,1],0)
            self.assertFalse(new[0].actor.any())

class Transfer(unittest.TestCase):
    def test_reversal(self):
        from partner import Partner
        now,old=Mind(),Mind()
        now.count[:,:,1]=100
        old.count[:,:,0]=100
        head=Partner(now,old)
        d=np.array([[0,0,4,2,1]])
        _,cache=head.forecast(d,np.zeros(1),np.ones(1),np.zeros(1),np.zeros(1),np.zeros((1,12)))
        head.observe(cache,np.ones(1))
        self.assertGreater(head.mix()[0],.9)
        head.observe(cache,np.zeros(1))
        self.assertLess(head.mix()[0],.1)
        self.assertEqual(now.count[0,0,1],100)
