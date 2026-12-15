import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sentinel.checkpoint import canonical
from sentinel.universal.active_checkpoint import ActiveSession,dump,load,save,restore,pack,unpack
from sentinel.universal.integrated import IntegratedAgent
from sentinel.universal.relational_worlds import RelationalChoice,RelationalSequence
from sentinel.universal.ecology import CognitiveEcology,Config,MODES
from sentinel.universal.ecology import choice_scene
from sentinel.universal.agent import CognitiveAgent
from sentinel.universal.interface import Percept


class ActiveCheckpointTests(unittest.TestCase):
    def assert_replay(self,obj,n):
        data=dump(obj)
        other=load(data)
        self.assertEqual(data,dump(other))
        self.assertEqual(obj.advance(n),other.advance(n))
        self.assertEqual(dump(obj),dump(other))

    def test_pending_decision_and_world_rng(self):
        s=ActiveSession(IntegratedAgent(5),RelationalChoice(3,switch_at=20))
        s.advance(20)
        s.decide()
        self.assert_replay(s,50)

    def test_partial_sequence(self):
        s=ActiveSession(IntegratedAgent(5),RelationalSequence(3))
        s.advance(1)
        self.assertEqual(s.world.phase,1)
        self.assert_replay(s,50)

    def test_incomplete_causal_and_router_blocks(self):
        s=ActiveSession(IntegratedAgent(5,probe_rate=1),RelationalChoice(3))
        s.advance(100)
        self.assertIsNotNone(s.agent.router.candidate)
        self.assertTrue(any(x["proposal"] is not None for x in s.agent.book.contexts.values()))
        self.assert_replay(s,130)

    def test_closed_agent(self):
        a=IntegratedAgent(4)
        a.begin()
        a.choose(choice_scene(0))
        a.observe(1,None)
        a.end()
        b=load(dump(a))
        self.assertEqual(dump(a),dump(b))
        a.begin()
        b.begin()
        self.assertEqual(a.choose(choice_scene(1)),b.choose(choice_scene(1)))

    def test_population_all_modes(self):
        for mode in MODES:
            e=CognitiveEcology(3,Config(bootstrap=12,capacity=6,switch_at=15),mode)
            e.advance(15)
            self.assert_replay(e,30)

    def test_extinct_population(self):
        e=CognitiveEcology(3,Config(bootstrap=0,stock_capacity=0,regeneration=0,initial_energy=1))
        e.step()
        self.assertFalse(e.members)
        self.assert_replay(e,4)

    def test_inherited_memory_is_not_child_step_count(self):
        e=CognitiveEcology(3,Config(founders=1,capacity=2,bootstrap=0,initial_energy=40,stock_capacity=0,regeneration=0))
        e.step()
        self.assertGreater(len(e.members[1].agent.models["exact"].bank.events),0)
        self.assertEqual(e.members[1].agent.tick,0)
        self.assert_replay(e,2)

    def test_atomic_save(self):
        s=ActiveSession(IntegratedAgent(1),RelationalChoice(1))
        s.decide()
        with TemporaryDirectory() as d:
            p=Path(d)/"state.json"
            save(s,p)
            self.assertEqual(dump(s),dump(restore(p)))
            self.assertEqual(list(Path(d).iterdir()),[p])

    def test_corruption_and_rehashed_invalid_state(self):
        a=IntegratedAgent(1)
        data=json.loads(dump(a))
        state=unpack(data["payload"]["state"])
        state["tick"]=-1
        data["payload"]["state"]=pack(state)
        with self.assertRaises(ValueError):
            load(canonical(data))
        data["sha256"]=hashlib.sha256(canonical(data["payload"])).hexdigest()
        with self.assertRaises(ValueError):
            load(canonical(data))

    def test_unknown_type_and_duplicate_map(self):
        for x in (["arbitrary",[]],["map",[["x",1],["x",2]]]):
            with self.assertRaises(ValueError):
                unpack(x)

    def test_plan_accounting(self):
        a=CognitiveAgent(2,exploration=0,horizon=8)
        a.begin()
        p=Percept("x",tuple(str(i) for i in range(16)))
        a.choose(p)
        self.assertGreater(a.plan_expansions,0)
        self.assertLessEqual(a.plan_expansions,16*128)
