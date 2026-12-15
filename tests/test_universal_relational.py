import unittest
from sentinel.universal.relational import Action,Scene,encode,RepresentationAgent,run_scenes
from sentinel.universal.relational_worlds import RelationalChoice,RelationalSequence


class RelationalTests(unittest.TestCase):
    def scene(self,names=("a","b","m"),handles=("h1","h2"),extra=None):
        a,b,m=names
        facts=(("linked",a,m),("marked",m),("other",b))
        entities=names
        if extra is not None:
            entities=names+(extra,)
            facts+=(("background",extra),)
        return Scene(entities,facts,(Action(handles[0],"select",(a,)),Action(handles[1],"select",(b,))))

    def test_exact_and_relational_rename(self):
        a=self.scene()
        b=self.scene(("q","z","p"),("right","left"))
        self.assertNotEqual(encode(a,"exact")[0],encode(b,"exact")[0])
        x,am=encode(a,"relational")
        y,bm=encode(b,"relational")
        self.assertEqual(x,y)
        self.assertEqual(dict(am)["h1"],dict(bm)["right"])

    def test_compositional_distractor(self):
        a=self.scene()
        b=self.scene(("q","z","p"),("right","left"),"noise")
        self.assertNotEqual(encode(a,"relational")[0],encode(b,"relational")[0])
        self.assertEqual(encode(a,"compositional")[0],encode(b,"compositional")[0])

    def test_symmetric_actions_remain_legal(self):
        s=Scene(("a","b"),(),(Action("x","pick",("a",)),Action("y","pick",("b",))))
        for v in ("exact","relational","compositional"):
            p,pairs=encode(s,v)
            self.assertEqual(len(set(p.actions)),2)
            self.assertEqual({h for h,_ in pairs},{"x","y"})

    def test_duplicate_descriptor_rejected(self):
        with self.assertRaises(ValueError):
            Scene(("a",),(),(Action("x","pick",("a",)),Action("y","pick",("a",))))

    def test_invalid_relation(self):
        with self.assertRaises(ValueError):
            Scene(("a",),(("f","b"),),(Action("x","pick",("a",)),))

    def test_all_views_learn_same_real_event(self):
        agent=RepresentationAgent(4)
        agent.begin()
        s=self.scene()
        handle,_=agent.choose(s)
        agent.observe(1,None)
        for v,m in agent.models.items():
            e=m.local.events[-1]
            self.assertEqual(e.action,dict(encode(s,v)[1])[handle])
            self.assertEqual(e.outcome.reward,1)
        self.assertEqual(sum(agent.counts.values()),1)
        agent.end()

    def test_cross_world_rename_transfer(self):
        a=RepresentationAgent(5,views=("relational",))
        run_scenes(a,RelationalChoice(3),400)
        rows=run_scenes(a,RelationalChoice(9,variant="renamed"),100)
        self.assertGreater(sum(x["transfer_weight"] for x in rows[:20]),0)
        self.assertGreater(sum(x["reward"] for x in rows)/100,0.65)

    def test_compositional_transfer(self):
        a=RepresentationAgent(5,views=("compositional",))
        run_scenes(a,RelationalChoice(3),400)
        rows=run_scenes(a,RelationalChoice(9,variant="distractors"),100)
        self.assertGreater(sum(x["transfer_weight"] for x in rows[:20]),0)
        self.assertGreater(sum(x["reward"] for x in rows)/100,0.65)

    def test_drift_recovery(self):
        a=RepresentationAgent(8,views=("relational",),local_capacity=128)
        rows=run_scenes(a,RelationalChoice(6,switch_at=300),650)
        self.assertGreater(sum(x["reward"] for x in rows[-100:])/100,0.6)

    def test_sequence_and_replay(self):
        a,b=RepresentationAgent(2),RepresentationAgent(2)
        self.assertEqual(run_scenes(a,RelationalSequence(5),160),run_scenes(b,RelationalSequence(5),160))

    def test_no_transfer(self):
        a=RepresentationAgent(3,transfer=False)
        run_scenes(a,RelationalChoice(3),80)
        rows=run_scenes(a,RelationalChoice(4,variant="renamed"),80)
        self.assertTrue(all(x["transfer_weight"]==0 for x in rows))
        self.assertTrue(all(not m.bank.events for m in a.models.values()))
