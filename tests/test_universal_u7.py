import unittest
from sentinel.universal.bridge import SceneBridge,as_scene
from sentinel.universal.interface import Percept
from sentinel.universal.relational import encode
from sentinel.universal.integrated import IntegratedAgent,run_integrated
from sentinel.universal.worlds import Bandit
from sentinel.universal.challenge_worlds import DirectedRoute,HiddenChoice,Conjunction
from sentinel.universal.ecology import CognitiveEcology,Config
from sentinel.universal.phase7 import lifetime
from sentinel.universal.evidence import check_trace,FILES


class MixedTests(unittest.TestCase):
    def test_bridge_preserves_public_symbols_and_legal_actions(self):
        a=Percept("a"*127+"x",("go","stop"))
        b=Percept("a"*127+"y",("go","stop"))
        for view in ("exact","relational","compositional"):
            self.assertNotEqual(encode(as_scene(a),view)[0],encode(as_scene(b),view)[0])
        self.assertEqual({x.handle for x in as_scene(a).actions},set(a.actions))

    def test_bridge_rejects_illegal_action(self):
        w=SceneBridge(Bandit(1))
        w.reset()
        with self.assertRaises(ValueError):
            w.step("missing")

    def test_route_boundaries(self):
        w=DirectedRoute(3)
        w.reset()
        for i in range(8):
            o=w.step("jump")
            if o.done:
                break
        self.assertTrue(o.done)
        with self.assertRaises(ValueError):
            w.step("jump")

    def test_hidden_target_not_observable(self):
        w=HiddenChoice(1)
        self.assertEqual(len({w.reset() for _ in range(100)}),1)

    def test_mixed_model_steps(self):
        a=IntegratedAgent(3)
        for w in (SceneBridge(Bandit(2)),Conjunction(4),SceneBridge(DirectedRoute(5))):
            run_integrated(a,w,50)
        self.assertEqual(a.tick,150)
        self.assertEqual({m.steps for m in a.models.values()},{150})

    def test_founder_is_same_agent(self):
        a=IntegratedAgent(4)
        run_integrated(a,SceneBridge(Bandit(2)),20)
        e=CognitiveEcology(3,Config(founders=1,bootstrap=0),founder_agents={0:a})
        self.assertIs(e.members[0].agent,a)
        e.step()
        self.assertEqual(a.tick,21)

    def test_invalid_founder_injection(self):
        a=IntegratedAgent(4)
        with self.assertRaises(ValueError):
            CognitiveEcology(3,Config(bootstrap=0),founder_agents={0:a,1:a})

    def test_lifetime_replay(self):
        r=lifetime(5)
        self.assertTrue(r["same_object_on_entry"] and r["exact_replay"] and r["balanced"])
        self.assertEqual(r["final_tick"],r["exit_tick"]+(120 if r["founder_survived"] else 0))

    def test_evidence_summary_falsification(self):
        r={"rows":[{"reward":1,"prediction":0.5}],"all":{"reward":1,"brier":0.25}}
        self.assertEqual(check_trace(r),1)
        r["all"]["reward"]=0
        with self.assertRaises(ValueError):
            check_trace(r)

    def test_evidence_seed_registry(self):
        self.assertEqual(len(FILES),12)
        self.assertEqual(FILES["cross-world-u7-replication.json"],100000)
