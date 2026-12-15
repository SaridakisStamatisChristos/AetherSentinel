import random
import unittest
from sentinel.planning import ChainWorld, Transition, TransitionModel, collect, evaluate
from sentinel.evolution import Genome, random_genome, mutate, fitness, streams, search
from sentinel.phase4 import planning


class PlanningTests(unittest.TestCase):
    def test_exact_bellman(self):
        m = TransitionModel()
        for t in (Transition(0,0,1,0,False),Transition(0,1,0,0,False),
                  Transition(1,0,2,1,True),Transition(1,1,1,0,False)):
            m.learn(t)
        self.assertEqual(m.values(0,1),(0,0))
        self.assertEqual(m.values(0,2),(0.95,0))
        self.assertEqual(m.values(1,3)[0],1)

    def test_stochastic_model(self):
        m = TransitionModel()
        m.learn(Transition(0,0,1,1,True))
        m.learn(Transition(0,0,0,0,False))
        self.assertEqual(m.values(0,1),(0.5,0))
        self.assertEqual(m.values(99,1),(0,0))
        self.assertAlmostEqual(m.values(0,2)[0],0.7375)

    def test_replay(self):
        self.assertEqual(planning(7),planning(7))

    def test_null_action_invariance(self):
        a,b = ChainWorld(4,null=True),ChainWorld(4,null=True)
        for _ in range(100):
            self.assertEqual(a.reset(random_start=True),b.reset(random_start=True))
            x,y = a.step(0),b.step(1)
            self.assertEqual((x.next_state,x.reward,x.done),(y.next_state,y.reward,y.done))

    def test_planning_advantage(self):
        for seed in range(4):
            scores = planning(seed)
            self.assertEqual(scores["planning"]["success"],1)
            self.assertLess(scores["myopic"]["success"],0.8)

    def test_frozen_evaluation(self):
        m = collect(ChainWorld(5),6,600)
        before = {k:dict(v) for k,v in m.counts.items()}
        evaluate(ChainWorld(5),m,7,horizon=8)
        self.assertEqual(before,{k:dict(v) for k,v in m.counts.items()})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            TransitionModel().values(0,0)
        with self.assertRaises(ValueError):
            ChainWorld(0,2)
        with self.assertRaises(ValueError):
            ChainWorld(0).step(9)


class EvolutionTests(unittest.TestCase):
    def test_known_memory_solution(self):
        g = Genome(((0,0,0,1),(1,0,1,1)))
        self.assertEqual(fitness(g,streams(0,5,50)),1)

    def test_mutation_bounds(self):
        rng = random.Random(3)
        g = random_genome(rng,1)
        seen = set()
        for _ in range(500):
            prev = g
            g,op = mutate(g,rng,6)
            seen.add(op)
            self.assertNotEqual(g,prev)
            self.assertLessEqual(len(g.nodes),6)
            self.assertEqual(len(g.outputs((0,1,1,0))),4)
        self.assertEqual(seen,{"output","edge","add","delete"})

    def test_founders_no_memory(self):
        data = ((0,0,1,1,0),)
        for outputs in ((0,0),(0,1),(1,0),(1,1)):
            self.assertEqual(fitness(Genome(((outputs[0],0,outputs[1],0),)),data),0.5)

    def test_lineage_and_budget(self):
        a = search(5,population=8,generations=10)
        b = search(5,population=8,generations=10,control=True)
        self.assertEqual(a["evaluations"],88)
        self.assertEqual(a["evaluations"],b["evaluations"])
        for row in a["lineage"]:
            if row["parent"] is not None:
                p = a["lineage"][row["parent"]]
                self.assertLess(p["generation"],row["generation"])
                self.assertNotEqual(p["nodes"],row["nodes"])
        self.assertTrue(all(x["parent"] is None for x in b["lineage"]))
        self.assertEqual(a["best_id"],max(a["lineage"],key=lambda x:(x["train"],-len(x["nodes"]),-x["id"]))["id"])

    def test_replay(self):
        self.assertEqual(search(4,population=8,generations=5),search(4,population=8,generations=5))

    def test_structural_search_smoke(self):
        scores = [search(s)["holdout"] for s in range(6)]
        self.assertGreater(sum(scores)/len(scores),0.65)

    def test_invalid_genomes(self):
        with self.assertRaises(ValueError):
            Genome(())
        with self.assertRaises(ValueError):
            Genome(((0,2,1,0),))
