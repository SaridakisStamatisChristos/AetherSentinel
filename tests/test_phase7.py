import unittest
from sentinel.evolution import Genome
from sentinel.integration import (Episode, IntegratedWorld, IntegratedOrganism, RandomPolicy,
                                  Abstraction, LearnedPolicy, collect, deploy, evolve_controller)
from sentinel.phase7 import run


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.rows = tuple(Episode(t,a,int(a==g),b,int(a==g and b!=g))
                          for t,g in (("x",0),("y",1),("z",0))
                          for a in (0,1) for b in (0,1) for _ in range(100))

    def test_representation_affects_policy(self):
        m=Abstraction(self.rows)
        self.assertEqual(m.encode("x"),m.encode("z"))
        self.assertNotEqual(m.encode("x"),m.encode("y"))
        self.assertIsNone(m.encode("unknown"))
        a=LearnedPolicy(m,Genome(((0,0,1,0),)),{}, {},1,causal=False)
        self.assertNotEqual(a.first("x"),a.first("y"))

    def test_confirmed_contrast_changes_action(self):
        m=Abstraction(self.rows)
        g=Genome(((0,0,0,0),))
        h={"confirmed":True,"hypothesis":[m.encode("x"),0,1]}
        a=LearnedPolicy(m,g,h,{},1)
        b=LearnedPolicy(m,g,h,{},1,causal=False)
        self.assertEqual(a.second("x",0),1)
        self.assertEqual(b.second("x",0),0)
        self.assertEqual(a.overrides,1)
        self.assertEqual(a.second("y",0),0)
        h={"confirmed":False,"hypothesis":[m.encode("x"),0,1]}
        self.assertEqual(LearnedPolicy(m,g,h,{},1).second("x",0),0)

    def test_confirmation_does_not_fit_controller(self):
        a=IntegratedOrganism(self.rows,self.rows,5)
        opposite=tuple(Episode(x.token,x.first,x.bit,x.second,1-x.reward) for x in self.rows)
        b=IntegratedOrganism(self.rows,opposite,5)
        self.assertEqual(a.table,b.table)
        self.assertEqual(a.genome,b.genome)
        self.assertEqual(a.lineage,b.lineage)
        self.assertTrue(a.causal_result["confirmed"])
        self.assertFalse(b.causal_result["confirmed"])

    def test_lineage_and_founder_limit(self):
        table={(c,a,b):float(a==c and b!=c) for c in (0,1) for a in (0,1) for b in (0,1)}
        g,f,ledger=evolve_controller(table,4)
        self.assertEqual(len(f.nodes),1)
        self.assertEqual(len(ledger),252)
        self.assertGreaterEqual(sum(table[(c,)+g.outputs((c,0))] for c in (0,1)),
                                sum(table[(c,)+f.outputs((c,0))] for c in (0,1)))
        for row in ledger:
            if row["parent"] is not None:
                p=ledger[row["parent"]]
                self.assertLess(p["generation"],row["generation"])
                self.assertNotEqual(p["nodes"],row["nodes"])

    def test_null_counterfactual(self):
        a,b=IntegratedWorld(2,3,null=True),IntegratedWorld(2,3,null=True)
        p,q=RandomPolicy(4),RandomPolicy(5)
        for _ in range(100):
            x,y=a.episode(p),b.episode(q)
            self.assertEqual((x.token,x.reward),(y.token,y.reward))

    def test_memory_bound(self):
        a=IntegratedOrganism(self.rows,self.rows,1)
        p=a.policy(2)
        deploy(IntegratedWorld(3,4),p,700)
        self.assertLessEqual(len(p.memory),512)
        # Actual deployment with known tokens exercises memory below.
        for _ in range(700):
            p.learn(self.rows[0])
        self.assertEqual(len(p.memory),512)

    def test_replay(self):
        self.assertEqual(run(3,test=100),run(3,test=100))

    def test_structured_smoke(self):
        rows=[run(s) for s in range(6)]
        self.assertGreater(sum(x["results"]["integrated"]["reward"] for x in rows)/6,0.65)
        self.assertGreater(sum(x["results"]["planner"]["reward"] for x in rows)/6,0.75)
        self.assertGreaterEqual(sum(x["causal"]["confirmed"] for x in rows),5)

    def test_null_smoke(self):
        rows=[run(s,null=True) for s in range(6)]
        self.assertEqual(sum(x["causal"]["confirmed"] for x in rows),0)
        self.assertLess(abs(sum(x["results"]["integrated"]["reward"] for x in rows)/6-0.5),0.05)

    def test_larger_sensor_alphabet(self):
        x=run(4,size=16)
        self.assertEqual(len(x["codes"]),16)
        self.assertGreater(x["results"]["planner"]["reward"],0.7)

    def test_invalid_mode(self):
        a=IntegratedOrganism(self.rows,self.rows,1)
        with self.assertRaises(ValueError):
            a.policy(1,"bad")
