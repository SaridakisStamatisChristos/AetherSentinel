import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from sentinel.adaptation import AdaptiveOrganism, ChangingWorld, RecentTransitionModel, Session
from sentinel.checkpoint import canonical, dump, load, restore, save
from sentinel.planning import Transition
from sentinel.phase6 import run


class AdaptationTests(unittest.TestCase):
    def test_exact_window(self):
        m = RecentTransitionModel(2)
        m.learn(Transition(0,0,1,0,False))
        m.learn(Transition(0,0,1,0,False))
        m.learn(Transition(0,0,2,1,True))
        self.assertEqual(m.distribution(0,0),((1,0,False,0.5),(2,1,True,0.5)))
        m.learn(Transition(0,0,2,1,True))
        self.assertEqual(m.distribution(0,0),((2,1,True,1.0),))

    def test_switch_exact(self):
        a,b = ChangingWorld(3,switch_at=1),ChangingWorld(3,switch_at=100)
        self.assertEqual(a.step(0),b.step(0))
        a.reset()
        b.reset()
        self.assertNotEqual(a.step(0).next_state,b.step(0).next_state)

    def test_adaptation_smoke(self):
        rows = [run(s) for s in range(4)]
        self.assertTrue(all(x["replay"]["exact"] for x in rows))
        self.assertGreater(sum(x["adaptive"]["late_after"]["reward_rate"] for x in rows)/4,0.07)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            RecentTransitionModel(0)


class CheckpointTests(unittest.TestCase):
    def make(self, null=False, steps=20):
        s = Session(ChangingWorld(3,switch_at=20,null=null),AdaptiveOrganism(5,capacity=32))
        s.advance(steps)
        return s

    def test_replay_at_switch_boundary(self):
        for null in (False,True):
            for steps in (19,20,21,80):
                a = self.make(null,steps)
                b = load(dump(a))
                self.assertEqual(dump(a),dump(b))
                self.assertEqual(a.advance(100),b.advance(100))
                self.assertEqual(dump(a),dump(b))

    def test_atomic_disk_roundtrip(self):
        a = self.make()
        with TemporaryDirectory() as d:
            p = Path(d)/"state.json"
            save(a,p)
            b = restore(p)
            self.assertEqual(a.advance(50),b.advance(50))
            save(a,p)
            self.assertEqual(dump(a),p.read_bytes())
            self.assertEqual(len(list(Path(d).iterdir())),1)

    def test_corruption(self):
        obj = json.loads(dump(self.make()))
        obj["payload"]["world"]["tick"] += 1
        with self.assertRaises(ValueError):
            load(canonical(obj))

    def test_rehashed_invalid_state(self):
        obj = json.loads(dump(self.make()))
        obj["payload"]["world"]["position"] = -1
        obj["sha256"] = hashlib.sha256(canonical(obj["payload"])).hexdigest()
        with self.assertRaises(ValueError):
            load(canonical(obj))

    def test_malformed(self):
        for x in (b"{}",b"not-json",b'{"payload":1,"payload":2}',b"[]" ):
            with self.assertRaises(ValueError):
                load(x)
