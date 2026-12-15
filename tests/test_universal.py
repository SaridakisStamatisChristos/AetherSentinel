import unittest
from sentinel.universal import CognitiveAgent, Percept, Outcome, interact
from sentinel.universal.memory import Event, TransitionMemory
from sentinel.universal.checkpoint import dump_agent,load_agent
from sentinel.universal.worlds import Bandit,Delayed,Chain,Switchboard


class UniversalTests(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(Percept("x",("b","a")).actions,("a","b"))
        for actions in ((),("a","a"),tuple(str(i) for i in range(17))):
            with self.assertRaises(ValueError):
                Percept("x",actions)
        for r in (-1,2,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                Outcome(r,None)

    def test_memory_eviction(self):
        m=TransitionMemory(2)
        p=Percept("x",("a","b"))
        for reward in (0,1,1):
            m.store(Event((),p,"a",Outcome(reward,None)))
        self.assertEqual(len(m.events),2)
        for d in (0,1,2):
            self.assertEqual(m.distribution(d,(),p,"a"),({Outcome(1,None):1.0},2))

    def test_prequential_and_lifecycle(self):
        a=CognitiveAgent(2,exploration=0)
        p=Percept("x",("a",))
        a.begin()
        d=a.choose(p)
        self.assertEqual(d.prediction,0.5)
        with self.assertRaises(RuntimeError):
            a.choose(p)
        a.observe(Outcome(1,None))
        self.assertEqual(a.estimate(p,"a")[0],1)
        a.end()
        self.assertEqual(len(a.bank.events),1)

    def test_world_blind_transfer(self):
        a=CognitiveAgent(2,exploration=0)
        p=Percept("x",("a","b"))
        a.begin()
        for i in range(40):
            action="a" if i%2 else "b"
            a.local.store(Event((),p,action,Outcome(int(action=="a"),None)))
            a.steps+=1
        a.end()
        a.begin()
        d=a.choose(p)
        self.assertEqual(d.action,"a")
        self.assertEqual(d.prediction,1)
        self.assertGreater(d.transfer_weight,0)
        a.observe(Outcome(0,None))
        a.end()

    def test_negative_transfer_downweight(self):
        a=CognitiveAgent(4,exploration=0)
        p=Percept("x",("a",))
        a.begin()
        for _ in range(40):
            a.choose(p)
            a.observe(Outcome(1,None))
        a.end()
        a.begin()
        initial=a.estimate(p,"a")[2]
        for _ in range(50):
            a.choose(p)
            a.observe(Outcome(0,None))
        pred,_,weight=a.estimate(p,"a")
        self.assertLess(weight,initial)
        self.assertLess(pred,0.1)
        self.assertGreater(a.transfer_loss[1],a.transfer_loss[0])
        a.end()

    def test_temporal_history_clears(self):
        a=CognitiveAgent(2)
        p=Percept("x",("a",))
        a.begin()
        a.choose(p)
        a.observe(Outcome(0,p))
        self.assertEqual(len(a.trail),1)
        a.choose(p)
        a.observe(Outcome(1,None))
        self.assertEqual(a.trail,())
        a.end()

    def test_same_instance_multiple_worlds(self):
        a=CognitiveAgent(3,capacity=200,local_capacity=100)
        for world in (Bandit(1),Delayed(1),Chain(1),Switchboard(1)):
            rows=interact(a,world,120)
            self.assertEqual(len(rows),120)
            self.assertTrue(all(0<=r["prediction"]<=1 for r in rows))
            self.assertLessEqual(len(a.bank.events),200)
        self.assertEqual(a.steps,480)
        self.assertTrue(any("panel:" in e.observation.symbol for e in a.bank.events))

    def test_new_action_vocabulary(self):
        a=CognitiveAgent(4)
        rows=interact(a,Switchboard(7),400)
        self.assertGreater(sum(x["reward"] for x in rows[-200:])/200,0.45)
        self.assertTrue(all(x["action"] in ("red","green","blue") for x in rows))

    def test_checkpoint_exact_continuation(self):
        a=CognitiveAgent(4,capacity=128)
        interact(a,Bandit(7),100)
        b=load_agent(dump_agent(a))
        self.assertEqual(dump_agent(a),dump_agent(b))
        self.assertEqual(interact(a,Delayed(8),120),interact(b,Delayed(8),120))
        self.assertEqual(dump_agent(a),dump_agent(b))

    def test_checkpoint_rejects_active_or_corrupt(self):
        a=CognitiveAgent(4)
        a.begin()
        with self.assertRaises(ValueError):
            dump_agent(a)
        a.end()
        with self.assertRaises(ValueError):
            load_agent(dump_agent(a).replace(b'"steps":0',b'"steps":1'))

    def test_no_transfer_control(self):
        a=CognitiveAgent(1,transfer=False)
        interact(a,Bandit(2),100)
        self.assertEqual(len(a.bank.events),0)
        rows=interact(a,Bandit(3),100)
        self.assertTrue(all(r["transfer_weight"]==0 for r in rows))

    def test_missing_action_and_unexpected_percept(self):
        a=CognitiveAgent(1)
        p,q=Percept("x",("a",)),Percept("y",("b",))
        a.begin()
        with self.assertRaises(ValueError):
            a.estimate(p,"b")
        a.choose(p)
        a.observe(Outcome(0,p))
        with self.assertRaises(ValueError):
            a.choose(q)

    def test_planner_prefers_delayed_return(self):
        agent=CognitiveAgent(1,exploration=0,transfer=False)
        start=Percept("start",("bad","good"))
        finish=Percept("finish",("collect",))
        agent.begin()
        for _ in range(20):
            agent.local.store(Event((),start,"bad",Outcome(0.2,None)))
            agent.local.store(Event((),start,"good",Outcome(0,finish)))
            agent.local.store(Event(((start,"good"),),finish,"collect",Outcome(1,None)))
        self.assertEqual(agent.choose(start).action,"good")

    def test_reject_unobserved_prior_after_negative_transfer(self):
        agent=CognitiveAgent(1,exploration=0)
        x,y=Percept("x",("a",)),Percept("y",("a",))
        agent.begin()
        for p in (x,y):
            for _ in range(30):
                agent.choose(p)
                agent.observe(Outcome(1,None))
        agent.end()
        agent.begin()
        for _ in range(120):
            agent.choose(x)
            agent.observe(Outcome(0,None))
        prediction,_,weight=agent.estimate(y,"a")
        self.assertEqual(weight,0)
        self.assertEqual(prediction,0.5)
        agent.end()
