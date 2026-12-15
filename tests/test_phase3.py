import unittest
from sentinel.curiosity import Belief, DiscoveryWorld, Explorer, explore
from sentinel.representation import Probe, Representation, AliasWorld
from sentinel.phase3 import experiment, abstraction, discovery


class CuriosityTests(unittest.TestCase):
    def test_prior(self):
        b = Belief().estimate()
        self.assertAlmostEqual(b.probability, 0.5)
        self.assertGreater(b.information_gain, 0.2)
        self.assertIsNone(b.decision())

    def test_known_signal(self):
        b = Belief()
        for _ in range(100):
            b.observe(1)
        e = b.estimate()
        self.assertAlmostEqual(e.probability, 0.95)
        self.assertLess(e.information_gain, 1e-8)
        self.assertEqual(e.decision(), 1)

    def test_known_noise(self):
        b = Belief()
        for _ in range(100):
            b.observe(0)
            b.observe(1)
        e = b.estimate()
        self.assertAlmostEqual(e.probability, 0.5)
        self.assertAlmostEqual(e.expected_noise, 1)
        self.assertLess(e.information_gain, 1e-8)
        self.assertIsNone(e.decision())

    def test_noise_trap_control(self):
        a = Explorer(2, 1)
        for _ in range(100):
            a.observe(0,0)
            a.observe(0,1)
        self.assertEqual(a.choose(),1)
        a.strategy = "surprise"
        # Both have high predictive entropy; information gain differentiates them.
        self.assertLess(a.beliefs[0].estimate().information_gain,
                        a.beliefs[1].estimate().information_gain)

    def test_replay_budget(self):
        a, b = DiscoveryWorld(1), DiscoveryWorld(1)
        x, y = Explorer(a.channels,2), Explorer(b.channels,2)
        self.assertEqual(explore(a,x,100),explore(b,y,100))
        self.assertEqual(sum(m.count for m in x.beliefs),100)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Belief().observe(2)
        with self.assertRaises(ValueError):
            Explorer(0,0)
        with self.assertRaises(ValueError):
            DiscoveryWorld(0).sample(-1)
        with self.assertRaises(ValueError):
            Belief().estimate().decision(0.3)

    def test_matched_control(self):
        result = experiment(8,240)["summary"]["matched"]
        self.assertLess(result["information"]["mean_information_gain"],
                        result["surprise"]["mean_information_gain"])
        self.assertLess(result["information"]["brier"],0.2)


class RepresentationTests(unittest.TestCase):
    def test_equivalence(self):
        rows = [Probe(t,a,int(a==g)) for t,g in (("x",0),("y",1),("z",0))
                for a in (0,1) for _ in range(40)]
        m = Representation(rows)
        self.assertEqual(len(m.clusters),2)
        self.assertEqual(m.mapping["x"],m.mapping["z"])
        self.assertNotEqual(m.mapping["x"],m.mapping["y"])
        self.assertGreater(m.predict("x",0),m.predict("x",0,pooled=False))
        self.assertEqual(m.predict("unseen",0),0.5)

    def test_order_invariance(self):
        w = AliasWorld(3)
        rows = w.dataset(4,24)
        self.assertEqual(Representation(rows).clusters,Representation(reversed(rows)).clusters)

    def test_missing_arm(self):
        with self.assertRaises(ValueError):
            Representation([Probe("x",0,1)])

    def test_holdout(self):
        results = [abstraction(i) for i in range(8)]
        self.assertLess(sum(r["pooled_brier"] for r in results)/8,0.14)

    def test_report_replay(self):
        self.assertEqual(discovery(2,50),discovery(2,50))
