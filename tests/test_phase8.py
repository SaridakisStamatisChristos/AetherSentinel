import hashlib
import json
import random
import unittest
from sentinel.checkpoint import canonical
from sentinel.evolution import Genome
from sentinel.integration import Episode, Abstraction
from sentinel.population import Population, ProbePolicy, evolve, Member, PairPolicy
from sentinel.population_checkpoint import dump_population, load_population


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.rows=tuple(Episode(t,a,int(a==g),b,int(a==g and b!=g))
                        for t,g in (("x",0),("y",1)) for a in (0,1) for b in (0,1)
                        for _ in range(20))

    def test_curiosity_receives_outcomes(self):
        abstraction=Abstraction(self.rows)
        p=ProbePolicy(abstraction,(),3)
        for _ in range(80):
            a=p.first("x")
            b=p.second("x",a)
            p.learn(Episode("x",a,int(a==0),b,int(a==0 and b==1)))
        self.assertEqual(sum(p.visits.values()),80)
        self.assertTrue(all(p.visits[0,a,b]>0 for a in (0,1) for b in (0,1)))

    def test_inheritance(self):
        parent=Genome(((0,0,1,0),))
        table={(c,a,b):float(a==c and b!=c) for c in (0,1) for a in (0,1) for b in (0,1)}
        g,ledger=evolve(parent,table,5)
        self.assertEqual(ledger[0]["nodes"],parent.nodes)
        self.assertEqual(len(ledger),97)
        self.assertGreaterEqual(sum(table[(c,)+g.outputs((c,0))] for c in (0,1)),
                                sum(table[(c,)+parent.outputs((c,0))] for c in (0,1)))
        for row in ledger[1:]:
            prev=ledger[row["parent"]]
            self.assertLess(prev["generation"],row["generation"])
            self.assertNotEqual(prev["nodes"],row["nodes"])

    def test_pair_receiver_does_not_read_token(self):
        a,b=Member(1),Member(2)
        p=PairPolicy(a,b,Abstraction(self.rows),random.Random(3))
        first=p.first("x")
        self.assertEqual(p.second("x",first),p.second("y",first))
        before=(a.sender.logits[:],b.receiver.logits[:])
        p.learn(1)
        self.assertNotEqual(before,(a.sender.logits,b.receiver.logits))

    def test_initial_and_continued_checkpoint(self):
        p=Population(7,members=2,switch_epoch=1)
        self.assertEqual(dump_population(p),dump_population(load_population(dump_population(p))))
        first=p.advance()
        self.assertEqual(len(first["members"]),2)
        q=load_population(dump_population(p))
        self.assertEqual(dump_population(p),dump_population(q))
        second=p.advance()
        self.assertEqual(second,q.advance())
        self.assertEqual(dump_population(p),dump_population(q))
        for x,y in zip(first["members"],second["members"]):
            self.assertEqual(y["lineage"][0]["nodes"],x["genome"])
        self.assertTrue(all(len(m.memory)==512 for m in p.members))

    def test_frozen_controller(self):
        p=Population(2,members=2,switch_epoch=1,mode="frozen")
        p.advance()
        before=[m.genome for m in p.members]
        result=p.advance()
        self.assertEqual(before,[m.genome for m in p.members])
        self.assertTrue(all(not r["lineage"] for r in result["members"]))

    def test_null_and_social_bounds(self):
        p=Population(4,members=2,null=True)
        a=p.advance()
        self.assertTrue(0.35<a["reward"]<0.65)
        self.assertTrue(all(0<=x<=1 for x in a["social"].values()))
        self.assertTrue(all(not m["causal"]["confirmed"] for m in a["members"]))

    def test_checkpoint_corruption(self):
        data=json.loads(dump_population(Population(1,members=2)))
        data["payload"]["epoch"]=1
        with self.assertRaises(ValueError):
            load_population(canonical(data))
        data["payload"]["epoch"]=-1
        data["sha256"]=hashlib.sha256(canonical(data["payload"])).hexdigest()
        with self.assertRaises(ValueError):
            load_population(canonical(data))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            Population(0,members=1)
        with self.assertRaises(ValueError):
            Population(0,mode="unknown")
