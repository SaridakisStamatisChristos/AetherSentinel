import unittest
from sentinel.temporal import DelayedWorld, Sensor, TemporalLearner, SequenceMemory, episodes
from sentinel.causal import Trial, interventions, propose, confirm, causal_experiment
from sentinel.phase2 import experiment


class TemporalTests(unittest.TestCase):
    def test_delayed_reward(self):
        w = DelayedWorld(1)
        cue = w.observe().cue
        obs, reward, done = w.step(cue)
        self.assertEqual((obs, reward, done), (Sensor(1, 0), 0, False))
        _, reward, done = w.step(1-cue)
        self.assertTrue(done)
        self.assertIn(reward, (0, 1))
        self.assertEqual(w.observe().phase, 0)

    def test_counterfactual(self):
        a, b = DelayedWorld(2), DelayedWorld(2)
        diffs = 0
        for _ in range(500):
            cue = a.observe().cue
            self.assertEqual(a.observe(), b.observe())
            a.step(cue)
            b.step(1-cue)
            diffs += a.step(1-cue)[1] - b.step(1-cue)[1]
        self.assertGreater(diffs, 300)

    def test_null_counterfactual(self):
        a, b = DelayedWorld(2, null=True), DelayedWorld(2, null=True)
        for _ in range(100):
            self.assertEqual(a.step(0), b.step(1))
            self.assertEqual(a.step(0), b.step(1))

    def test_replay(self):
        self.assertEqual(episodes(DelayedWorld(2), TemporalLearner(3), 100),
                         episodes(DelayedWorld(2), TemporalLearner(3), 100))

    def test_credit_assignment_and_reset(self):
        a = TemporalLearner(3)
        obs = Sensor(0, 1)
        a.learn(obs, 1, 0, False)
        self.assertEqual(len(a.memory.events), 0)
        second = Sensor(1, 0)
        key = a.key(second, 0)
        a.learn(second, 0, 1, True)
        self.assertEqual(a.memory.predict(key), 2/3)
        self.assertEqual(a.history, [])
        self.assertEqual(a.pending, [])

    def test_eviction(self):
        m = SequenceMemory(1)
        m.store(("x",), 1)
        m.store(("y",), 0)
        self.assertEqual(m.predict("x"), 0.5)
        self.assertEqual(m.predict("y"), 1/3)

    def test_ablation(self):
        a, b = TemporalLearner(3), TemporalLearner(3, depth=0)
        obs = Sensor(0, 1)
        second = Sensor(1, 0)
        ka, kb = a.key(second, 0), b.key(second, 0)
        a.learn(obs, 1, 0, False)
        b.learn(obs, 1, 0, False)
        self.assertNotEqual(a.key(second, 0), ka)
        self.assertEqual(b.key(second, 0), kb)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            TemporalLearner(0, depth=-1)
        with self.assertRaises(ValueError):
            SequenceMemory(0)
        with self.assertRaises(ValueError):
            DelayedWorld(0).step(9)


class CausalTests(unittest.TestCase):
    def test_randomized_replay(self):
        self.assertEqual(interventions(1, 100), interventions(1, 100))

    def test_missing_arm(self):
        self.assertIsNone(propose([Trial(0, 0, 0, 0)]))
        self.assertFalse(confirm((0, 0, 0), [Trial(0, 0, 0, 1)])["confirmed"])

    def test_confirmation_and_reversal(self):
        rows = [Trial(0, 0, a, 1-a) for a in (0, 1) for _ in range(500)]
        self.assertTrue(confirm((0, 0, 0), rows)["confirmed"])
        self.assertFalse(confirm((0, 0, 1), rows)["confirmed"])

    def test_real_effect(self):
        self.assertTrue(causal_experiment(8)["confirmed"])

    def test_null(self):
        self.assertFalse(any(causal_experiment(s, null=True)["confirmed"] for s in range(8)))

    def test_controlled_experiment(self):
        result = experiment(2000, 12)["worlds"]
        self.assertGreater(result["structured"]["reward_advantage"], 0.12)
        self.assertGreater(result["structured"]["terminal_brier_improvement"], 0.02)
        self.assertGreaterEqual(result["structured"]["confirmed"], 11)
        self.assertLess(abs(result["null"]["reward_advantage"]), 0.05)
        self.assertEqual(result["null"]["confirmed"], 0)
