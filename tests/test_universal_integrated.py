import unittest
from sentinel.evolution import Genome
from sentinel.universal.causal_online import CausalBook,Contrast
from sentinel.universal.structure import StructuralRouter,score
from sentinel.universal.integrated import IntegratedAgent,run_integrated
from sentinel.universal.relational import Scene,Action,encode
from sentinel.universal.relational_worlds import RelationalChoice,RelationalSequence
from sentinel.universal.interface import Outcome
from sentinel.universal.memory import Event


class CausalTests(unittest.TestCase):
    def collect(self,book,rule):
        result=None
        for t in range(book.train+book.confirmation):
            a=("a","b")[t%2]
            result=book.record("ctx",("a","b"),a,rule(a,t),t)
        return result

    def test_independent_confirmation_and_expiry(self):
        book=CausalBook()
        result=self.collect(book,lambda a,t:int(a=="a"))
        self.assertTrue(result.confirmed)
        self.assertEqual(result.counts,(64,64))
        self.assertEqual(book.recommendation("ctx","b",200),"a")
        self.assertEqual(book.recommendation("ctx","b",result.expires),"b")
        self.assertEqual(book.recommendation("different","b",200),"b")

    def test_reversal_rejects_training_hypothesis(self):
        book=CausalBook()
        result=self.collect(book,lambda a,t:int((a=="a")==(t<book.train)))
        self.assertFalse(result.confirmed)
        self.assertLess(result.effect,0)

    def test_null_rejects(self):
        book=CausalBook()
        result=self.collect(book,lambda a,t:0.5)
        self.assertFalse(result.confirmed)
        self.assertEqual(book.recommendation("ctx","a",200),"a")

    def test_bounded_contexts(self):
        book=CausalBook(capacity=2)
        for key in ("x","y","z"):
            book.record(key,("a","b"),"a",0,1)
        self.assertEqual(set(book.contexts),{"y","z"})

    def test_selection_not_repeated_holdout(self):
        book=CausalBook()
        for t in range(book.train):
            self.assertIsNone(book.record("ctx",("a","b"),("a","b")[t%2],t%2,t))
        self.assertEqual(book.proposals,1)
        self.assertEqual(book.completed,0)
        for t in range(book.confirmation-1):
            self.assertIsNone(book.record("ctx",("a","b"),("a","b")[t%2],t%2,t))
        self.assertEqual(book.completed,0)


class StructuralTests(unittest.TestCase):
    def test_score_is_same_reward_prediction_loss(self):
        g=Genome(((0,0,1,0),))
        self.assertEqual(score(g,[(0,0,1),(1,1,0)]),0)

    def test_holdout_is_required_for_promotion(self):
        router=StructuralRouter(4,block=16)
        original=router.genome
        for _ in range(16):
            router.observe(0,1.0,0.0)
        self.assertEqual(router.genome,original)
        self.assertIsNotNone(router.candidate)
        self.assertEqual(router.promotions,0)
        for _ in range(16):
            record=router.observe(0,1.0,0.0)
        self.assertTrue(record["promoted"])
        self.assertEqual(router.route(0),1)
        self.assertEqual(len(record["lineage"]),65)

    def test_holdout_reversal_rejects(self):
        router=StructuralRouter(4,block=16)
        original=router.genome
        for _ in range(16):
            router.observe(0,1.0,0.0)
        for _ in range(16):
            record=router.observe(0,0.0,1.0)
        self.assertFalse(record["promoted"])
        self.assertEqual(router.genome,original)

    def test_inheritance_across_boundary(self):
        router=StructuralRouter(4,block=16)
        for _ in range(32):
            router.observe(0,1.0,0.0)
        g=router.genome
        router.boundary()
        self.assertEqual(router.genome,g)
        self.assertFalse(router.train)
        self.assertIsNone(router.candidate)


class IntegratedTests(unittest.TestCase):
    def scene(self):
        return Scene(("x","y"),(("mark","x"),),
                     (Action("a","pick",("x",)),Action("b","pick",("y",))))

    def test_real_override_and_prequential_update(self):
        a=IntegratedAgent(4,probe_rate=0,evolution=False)
        a.begin()
        s=self.scene()
        obs,pairs=encode(s,"relational")
        acts=dict(pairs)
        # Exact model prefers b, empirical one-step gate is satisfied.
        exact,epairs=encode(s,"exact")
        for _ in range(20):
            for h in ("a","b"):
                a.models["relational"].local.store(Event((),obs,acts[h],Outcome(int(h=="b"),None)))
                a.models["exact"].local.store(Event((),exact,dict(epairs)[h],Outcome(int(h=="b"),None)))
        a.book.results[obs]=Contrast(acts["a"],acts["b"],0.8,0.3,(64,64),True,100)
        # Force the base policy's nonrandom planned choice; override is a
        # separate decision and its prediction is recomputed before learning.
        a.models["exact"].exploration=0
        handle,d=a.choose(s)
        self.assertEqual(handle,"a")
        self.assertEqual(d.exploration,"causal_override")
        self.assertEqual(d.prediction,0)
        a.observe(1,None)
        self.assertEqual(a.overrides,1)
        self.assertEqual(a.models["exact"].local.events[-1].action,"a")
        a.end()

    def test_randomized_book_excludes_exploitation(self):
        a=IntegratedAgent(2,probe_rate=0,evolution=False)
        _,e=run_integrated(a,RelationalChoice(3),100)
        self.assertEqual(e["probes"],0)
        self.assertEqual(e["proposals"],0)

    def test_randomized_confirmation_and_control(self):
        a=IntegratedAgent(5,probe_rate=1,evolution=False)
        _,e=run_integrated(a,RelationalChoice(4),600)
        self.assertEqual(e["probes"],600)
        self.assertGreaterEqual(e["completed"],3)
        self.assertTrue(any(x["confirmed"] for x in e["contrasts"]))
        self.assertEqual(e["overrides"],0)

    def test_shared_experience_and_replay(self):
        a,b=IntegratedAgent(4),IntegratedAgent(4)
        self.assertEqual(run_integrated(a,RelationalSequence(5),250),
                         run_integrated(b,RelationalSequence(5),250))
        self.assertEqual({m.steps for m in a.models.values()},{250})
        self.assertEqual(a.tick,250)

    def test_ablation_no_causal_or_evolution(self):
        a=IntegratedAgent(4,causal=False,evolution=False,probe_rate=1)
        _,e=run_integrated(a,RelationalChoice(5),250)
        self.assertEqual(e["promotions"],0)
        self.assertEqual(e["overrides"],0)
        self.assertGreaterEqual(e["completed"],1)
