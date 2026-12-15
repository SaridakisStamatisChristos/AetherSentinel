import unittest
from sentinel.social import Policy, train, evaluate, expected_success
from sentinel.organism import Organism, lifetime, summarize
from sentinel.planning import ChainWorld
from sentinel.phase5 import experiment, social


class SocialTests(unittest.TestCase):
    def test_uniform_exact(self):
        a,b = Policy(1),Policy(2)
        self.assertAlmostEqual(expected_success(a,b),0.5)

    def test_both_conventions(self):
        for sign in (-1,1):
            a,b = Policy(1),Policy(2)
            a.logits = [-5*sign,5*sign]
            b.logits = [-5*sign,5*sign]
            self.assertGreater(expected_success(a,b),0.98)
            self.assertAlmostEqual(expected_success(a,b,randomized=True),0.5)

    def test_local_reward_update(self):
        a = Policy(1)
        a.update(0,1,1)
        self.assertGreater(a.probability(0),0.5)
        self.assertEqual(a.probability(1),0.5)

    def test_replay_and_frozen_evaluation(self):
        a,b = train(3,100)
        c,d = train(3,100)
        self.assertEqual((a.logits,b.logits),(c.logits,d.logits))
        before = (a.logits[:],b.logits[:],a.rng.getstate(),b.rng.getstate())
        self.assertEqual(evaluate(a,b,8),evaluate(a,b,8))
        self.assertEqual(before,(a.logits,b.logits,a.rng.getstate(),b.rng.getstate()))

    def test_learned_communication(self):
        scores = [social(s) for s in range(8)]
        self.assertGreater(sum(x["intact"] for x in scores)/8,0.85)
        for x in scores:
            self.assertAlmostEqual(x["randomized"],0.5)
            self.assertAlmostEqual(x["disconnected_training"],0.5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Policy(0,0)
        with self.assertRaises(ValueError):
            train(0,0)
        with self.assertRaises(ValueError):
            Policy(0).update(0,3,1)


class OrganismTests(unittest.TestCase):
    def test_cold_start(self):
        a = Organism(3)
        w = ChainWorld(4)
        row = a.cycle(w,w.reset())
        self.assertEqual(row.motive,"explore")
        self.assertEqual(row.reward_prediction,0.5)
        self.assertIsNone(row.predicted_state)
        self.assertEqual(row.confidence,0)
        self.assertEqual(len(a.memory),1)

    def test_online_replay(self):
        self.assertEqual(lifetime(ChainWorld(4),Organism(5),100),
                         lifetime(ChainWorld(4),Organism(5),100))

    def test_memory_bound(self):
        a = Organism(1,capacity=7)
        lifetime(ChainWorld(2),a,200)
        self.assertEqual(len(a.memory),7)
        self.assertLessEqual(len(a.model.counts),12)

    def test_end_to_end(self):
        for seed in range(4):
            a = Organism(seed+100)
            rows = lifetime(ChainWorld(seed),a,800)
            m = summarize(rows[400:])
            self.assertGreater(m["reward_rate"],0.08)
            self.assertGreater(m["confident_accuracy"],0.95)
            self.assertIn("plan",{r.motive for r in rows})
            self.assertIn("explore",{r.motive for r in rows})

    def test_no_hidden_reset(self):
        class AuditedWorld(ChainWorld):
            def reset(self, *, random_start=False):
                if random_start:
                    raise AssertionError("hidden reset")
                return super().reset()
        lifetime(AuditedWorld(2),Organism(3),100)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Organism(0,curiosity=-1)
        with self.assertRaises(ValueError):
            lifetime(ChainWorld(0),Organism(0),0)

    def test_report(self):
        a = experiment(2,100,50)
        self.assertEqual(a,experiment(2,100,50))
        self.assertEqual(len(a["rows"]),2)
