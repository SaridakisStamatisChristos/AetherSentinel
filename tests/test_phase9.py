import hashlib
import json
import random
import unittest

from sentinel.checkpoint import canonical
from sentinel.ecology import Config, Ecology, Individual, MODES
from sentinel.ecology_checkpoint import dump_ecology, load_ecology
from sentinel.evolution import Genome
from sentinel.phase9 import run


class EcologyTests(unittest.TestCase):
    def test_energy_and_demography(self):
        for mode in MODES:
            e=Ecology(4,Config(switch_at=30),mode)
            for row in e.advance(60):
                self.assertEqual(row["energy_before"]+row["regenerated"]-row["spent"],row["energy_after"])
                self.assertLessEqual(row["population"],e.config.capacity)
                self.assertTrue(all(0<=x<=e.config.stock_capacity for x in row["stock"]))
            self.assertEqual(len(e.individuals),e.config.founders+e.births-e.deaths)
            self.assertEqual(e.next_id,e.config.founders+e.births)
            self.assertTrue(all(0<i.energy and len(i.history)<=48 for i in e.individuals.values()))

    def test_birth_requires_energy_and_transfers(self):
        c=Config(founders=1,capacity=2,initial_energy=40,stock_capacity=0,
                 regeneration=0,reproduction_threshold=20,birth_energy=8)
        e=Ecology(1,c,"genome_only")
        row=e.step()
        self.assertEqual(len(row["births"]),1)
        child=e.individuals[1]
        self.assertEqual(child.parent,0)
        self.assertEqual(child.energy,8)
        self.assertEqual(e.individuals[0].energy,31)
        self.assertEqual([x["id"] for x in row["actions"]],[0])
        self.assertNotEqual(child.genome.nodes,e.individuals[0].genome.nodes)

    def test_no_mutation_control(self):
        c=Config(founders=1,capacity=2,initial_energy=40,stock_capacity=0,regeneration=0)
        e=Ecology(1,c,"no_mutation")
        row=e.step()
        self.assertEqual(row["births"][0]["operation"],"copy")
        self.assertEqual(e.individuals[1].genome,e.individuals[0].genome)

    def test_starvation_and_absorbing_extinction(self):
        e=Ecology(1,Config(founders=2,initial_energy=2,stock_capacity=0,regeneration=0))
        e.advance(2)
        self.assertEqual(e.deaths,2)
        self.assertEqual(len(e.individuals),0)
        self.assertEqual(e.step()["actions"],[])
        self.assertEqual(e.births,0)

    def test_information_drives_probe(self):
        a=Individual(0,None,Genome(((0,0,0,0),)),10,0)
        a.history.extend([(0,0,0),(0,0,1)]*20)
        action,probe,_=a.decide(0,random.Random(1),"adaptive")
        self.assertTrue(probe)
        self.assertEqual(action,1)
        a.energy=1
        self.assertFalse(a.decide(0,random.Random(1),"adaptive")[1])

    def test_exact_snapshot_across_rule_change(self):
        for null in (False,True):
            e=Ecology(9,Config(switch_at=15,null=null))
            e.advance(15)
            restored=load_ecology(dump_ecology(e))
            self.assertEqual(dump_ecology(e),dump_ecology(restored))
            self.assertEqual(e.advance(30),restored.advance(30))
            self.assertEqual(dump_ecology(e),dump_ecology(restored))

    def test_corruption_and_forged_invalid_checkpoint(self):
        data=json.loads(dump_ecology(Ecology(1)))
        data["payload"]["tick"]=2
        with self.assertRaises(ValueError):
            load_ecology(canonical(data))
        data["payload"]["stock"]=[-1,0]
        data["sha256"]=hashlib.sha256(canonical(data["payload"])).hexdigest()
        with self.assertRaises(ValueError):
            load_ecology(canonical(data))

    def test_null_action_independence(self):
        c=Config(founders=1,capacity=1,initial_energy=1000,null=True)
        a,b=Ecology(8,c,"genome_only"),Ecology(8,c,"genome_only")
        a.individuals[0].genome=Genome(((0,0,0,0),))
        b.individuals[0].genome=Genome(((1,0,1,0),))
        x,y=a.advance(40),b.advance(40)
        self.assertEqual([r["actions"][0]["outcome"] for r in x],
                         [r["actions"][0]["outcome"] for r in y])
        self.assertNotEqual(x[0]["actions"][0]["action"],y[0]["actions"][0]["action"])

    def test_experiment_reports_controls(self):
        rows=run(2,steps=12)
        self.assertEqual(set(rows),set(MODES))
        self.assertTrue(all(r["exact_replay"] and r["total"]["all_energy_balanced"] for r in rows.values()))

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            Config(founders=3,capacity=2)
        with self.assertRaises(ValueError):
            Config(regeneration=-1)
        with self.assertRaises(ValueError):
            Ecology(0,mode="bad")
