import unittest
from sentinel.universal.ecology import (CognitiveEcology,Config,MODES,choice_scene,
                                       sender_scene,received_message,inherit)
from sentinel.universal.integrated import IntegratedAgent
from sentinel.universal.phase5 import summarize


class CognitiveEcologyTests(unittest.TestCase):
    def test_channel_boundary(self):
        self.assertNotEqual(sender_scene(0),sender_scene(1))
        for message in ("emit-0","emit-1"):
            self.assertEqual(choice_scene(received_message(message,1,True)),choice_scene(1))
        self.assertEqual(received_message("emit-1",0,False),1)

    def test_accounting_and_unique_participation(self):
        for mode in MODES:
            e=CognitiveEcology(3,Config(bootstrap=0,switch_at=15),mode)
            living=set(e.members)
            for row in e.advance(30):
                ids=[i for x in row["interactions"] for i in x["ids"]]
                self.assertEqual(set(ids),living)
                self.assertEqual(len(ids),len(living))
                self.assertEqual(row["energy_before"]+row["regenerated"]-row["spent"],row["energy_after"])
                self.assertTrue(all(sum(x["allocations"])==x["harvest"] for x in row["interactions"]))
                living-=set(row["deaths"])
                living|={b["id"] for b in row["births"]}
                self.assertEqual(len(living),row["population"])
            self.assertEqual(living,set(e.members))
            self.assertTrue(all(type(m.agent) is IntegratedAgent and m.agent.active for m in e.members.values()))

    def test_inheritance_and_no_alias(self):
        p=IntegratedAgent(4,probe_rate=1)
        p.begin()
        for _ in range(10):
            p.choose(choice_scene(0))
            p.observe(1,None)
        child,n=inherit(p,5)
        self.assertEqual(n,30)
        self.assertEqual(child.router.genome,p.router.genome)
        self.assertTrue(all(len(m.bank.events)==10 for m in child.models.values()))
        child.choose(choice_scene(0))
        child.observe(0,None)
        self.assertTrue(all(len(m.local.events)==10 for m in p.models.values()))
        fresh,n=inherit(p,6,False)
        self.assertEqual(n,0)
        self.assertTrue(all(not m.bank.events for m in fresh.models.values()))

    def test_birth_from_energy_not_external_replacement(self):
        c=Config(founders=1,capacity=2,initial_energy=40,stock_capacity=0,
                 regeneration=0,bootstrap=0)
        e=CognitiveEcology(1,c)
        row=e.step()
        self.assertEqual(len(row["births"]),1)
        self.assertEqual(row["births"][0]["parent"],0)
        self.assertEqual(e.members[1].energy,c.birth_energy)
        self.assertEqual(e.members[0].energy,40-1-c.birth_energy)
        self.assertEqual([x["ids"] for x in row["interactions"]],[[0]])
        self.assertEqual(row["births"][0]["inherited_events"],3)

    def test_extinction_absorbing(self):
        c=Config(initial_energy=1,stock_capacity=0,regeneration=0,bootstrap=0)
        e=CognitiveEcology(1,c)
        self.assertEqual(e.step()["population"],0)
        self.assertEqual(e.step()["interactions"],[])
        self.assertEqual(e.deaths,c.founders)

    def test_social_feedback_excluded_from_causal_book(self):
        a=IntegratedAgent(5,probe_rate=1)
        a.begin()
        for _ in range(100):
            a.choose(choice_scene(0),causal_context=False)
            a.observe(1,None)
        self.assertEqual(a.book.proposals,0)
        self.assertEqual(len(a.book.contexts),0)
        self.assertEqual(a.tick,100)
        self.assertEqual(a.probes,100)

    def test_solo_control(self):
        e=CognitiveEcology(3,Config(bootstrap=0),mode="solo")
        rows=e.advance(20)
        self.assertTrue(all(x["kind"]=="solo" for r in rows for x in r["interactions"]))
        self.assertIsNone(summarize(rows)["social_success"])

    def test_randomized_channel_and_replay(self):
        c=Config(bootstrap=0)
        a,b=CognitiveEcology(8,c,"randomized"),CognitiveEcology(8,c,"randomized")
        rows=a.advance(30)
        self.assertEqual(rows,b.advance(30))
        pairs=[x for r in rows for x in r["interactions"] if x["kind"]=="social"]
        self.assertTrue(pairs)
        self.assertTrue(all(x["received"]==x["noise"] for x in pairs))

    def test_null_outcome_independent(self):
        e=CognitiveEcology(1,Config(bootstrap=0,null=True))
        for draw in (0.2,0.8):
            self.assertEqual(e._success(0,0,draw),e._success(0,1,draw))

    def test_bootstrap_retained(self):
        e=CognitiveEcology(1,Config(founders=1,bootstrap=20))
        a=e.members[0].agent
        self.assertTrue(all(len(m.bank.events)==20 for m in a.models.values()))
        self.assertEqual(a.tick,20)
        e.step()
        self.assertEqual(a.tick,21)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            Config(founders=3,capacity=2)
        with self.assertRaises(ValueError):
            CognitiveEcology(1,mode="unknown")
