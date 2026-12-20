import unittest
import numpy as np
from vit_state import vit_state_common as common
from vit_state.vit_drive_core import StateDriver, Mission

class CoreTests(unittest.TestCase):
    def driver(self):
        obj = StateDriver.__new__(StateDriver)
        obj.init_angle, obj.init_speed = 0., 35.
        obj.lpf_alpha, obj.max_delta = 0., 0.
        obj.speed_override, obj.min_speed, obj.max_speed = None, 0., 35.
        obj.reset()
        obj.infer = lambda _: (25., 50.)
        return obj

    def test_state_order(self):
        np.testing.assert_allclose(common.build_state([10,20,30,40],[5,10,15,20]),
                                  [.1,.1,.2,.2,.3,.3,.4,.4])
    def test_invalid_state(self):
        with self.assertRaises(ValueError): common.build_state([1],[2])
        with self.assertRaises(ValueError): common.decode_pred([np.nan,.4])
    def test_decode(self):
        np.testing.assert_allclose(common.decode_pred([-.5,.7]),(-50.,35.),atol=1e-5)
    def test_speed_cap_and_history(self):
        d=self.driver()
        self.assertEqual(d.step(None),(25.,35.))
        self.assertEqual(list(d.hist_a),[0,0,0,25])
        self.assertEqual(list(d.hist_s),[35,35,35,35])
    def test_stop_freezes_history(self):
        d=self.driver()
        before=list(d.hist_a),list(d.hist_s)
        self.assertEqual(d.step(None,hold_stop=True),(25.,0.))
        self.assertEqual((list(d.hist_a),list(d.hist_s)),before)
    def test_shadow_handoff_and_cap(self):
        d=self.driver()
        self.assertEqual(d.step(None,override=(-70.,45.)),(-70.,35.))
        self.assertEqual(d.hist_a[-1],-70.)
        self.assertEqual(d.hist_s[-1],35.)
        self.assertEqual(d.step(None),(25.,35.))
    def test_throttled_commands(self):
        d=self.driver()
        d.step(None,commit=False)
        self.assertEqual(d.hist_a[-1],0.)
        d.record_command(12.,17.)
        self.assertEqual((d.hist_a[-1],d.hist_s[-1]),(12.,17.))
    def test_mission(self):
        t=[0.]
        m=Mission(clock=lambda:t[0])
        self.assertEqual(m.update('RED'),Mission.STOP)
        t[0]=.9
        self.assertEqual(m.update('LEFT'),Mission.STOP)
        t[0]=1.
        self.assertEqual(m.update('LEFT'),Mission.SHORTCUT)
        t[0]=5.9
        self.assertEqual(m.update('UNKNOWN'),Mission.SHORTCUT)
        t[0]=6.
        self.assertEqual(m.update('UNKNOWN'),Mission.DRIVE)
        self.assertEqual(m.update('RED'),Mission.DRIVE)
        self.assertEqual(m.update('LEFT'),Mission.DRIVE)

if __name__ == '__main__': unittest.main()
