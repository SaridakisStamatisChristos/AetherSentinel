import hashlib
from pathlib import Path
import unittest
from sentinel.core import Experience, Learner, Memory, Observation, RandomBaseline, World, run
from sentinel.experiment import experiment


class KernelTests(unittest.TestCase):
    def test_archive(self):
        data = (Path(__file__).resolve().parents[1] / "archive/sentinel_original.py").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "ad4e3aa9c06a233169e5719fa71e14b9d5cdd88a14d3c4b6000ae3ad1ce698b9")

    def test_replay(self):
        self.assertEqual(run(World(1), Learner(2), 100), run(World(1), Learner(2), 100))

    def test_matched_exogenous_stream(self):
        a, b = World(3), World(3)
        different = 0
        for _ in range(200):
            self.assertEqual(a.observe(), b.observe())
            ra, _ = a.step(0)
            rb, _ = b.step(1)
            different += ra != rb
        self.assertGreater(different, 100)

    def test_null_action_invariance(self):
        a, b = World(5, null=True), World(5, null=True)
        for _ in range(200):
            self.assertEqual(a.step(0), b.step(1))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            World(1, noise=-1)
        with self.assertRaises(ValueError):
            World(1).step(2)
        with self.assertRaises(ValueError):
            Memory(0)
        with self.assertRaises(ValueError):
            Learner(1, epsilon=2)
        with self.assertRaises(ValueError):
            run(World(1), Learner(1), 0)

    def test_memory_eviction(self):
        m = Memory(2)
        x, y = Observation(0), Observation(1)
        m.store(Experience(x, 0, 1))
        m.store(Experience(y, 0, 0))
        self.assertAlmostEqual(m.predict(x, 0), 2 / 3)
        self.assertAlmostEqual(m.predict(y, 0), 1 / 3)
        m.store(Experience(x, 0, 0))
        self.assertEqual(len(m), 2)
        self.assertEqual(m.recall(x, 0), (Experience(x, 0, 0),))
        self.assertAlmostEqual(m.predict(x, 0), 1 / 3)
        self.assertEqual(m.predict(x, 1), 0.5)

    def test_prequential_first_prediction(self):
        trace = run(World(4), Learner(5), 1)
        self.assertEqual(trace[0].prediction, 0.5)
        self.assertEqual(trace[0].brier, 0.25)

    def test_random_baseline(self):
        self.assertTrue(all(s.prediction == 0.5 for s in run(World(1), RandomBaseline(1), 30)))

    def test_capacity_over_long_run(self):
        agent = Learner(3, capacity=7)
        run(World(1), agent, 1000)
        self.assertEqual(len(agent.memory), 7)

    def test_controlled_smoke(self):
        results = experiment(1000, 12)["worlds"]
        self.assertGreater(results["structured"]["reward_advantage"], 0.15)
        self.assertGreater(results["structured"]["brier_improvement"], 0.04)
        self.assertLess(abs(results["null"]["reward_advantage"]), 0.05)
        self.assertLess(results["null"]["brier_improvement"], 0.02)


if __name__ == "__main__":
    unittest.main()
