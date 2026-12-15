"""Unified cognitive decision loop with real causal and structural interventions."""
import random
from .relational import RepresentationAgent,Scene,encode
from .interface import Outcome
from .causal_online import CausalBook
from .structure import StructuralRouter


class IntegratedAgent(RepresentationAgent):
    def __init__(self,seed,*,causal=True,evolution=True,probe_rate=0.4,
                 local_capacity=256,horizon=3,transfer=True):
        super().__init__(seed,local_capacity=local_capacity,horizon=horizon,transfer=transfer)
        if type(causal) is not bool or type(evolution) is not bool or not 0<=probe_rate<=1:
            raise ValueError("invalid integration flags")
        self.causal_enabled=causal
        self.evolution_enabled=evolution
        self.probe_rate=probe_rate
        self.rng=random.Random(seed+810001)
        self.router=StructuralRouter(seed+820003,enabled=evolution)
        self.book=CausalBook()
        self.tick=0
        self.signal=0
        self.meta=None
        self.overrides=0
        self.probes=0

    def begin(self):
        super().begin()
        self.book=CausalBook()
        self.router.boundary()
        self.signal=0
        self.meta=None

    def end(self):
        super().end()
        self.meta=None

    def _abstract(self):
        return min(("relational","compositional"),key=lambda v:(self.losses[v],v))

    def _select_view(self):
        abstract=self._abstract()
        if self.evolution_enabled and self.router.promotions:
            return abstract if self.router.route(self.signal) else "exact"
        return min(self.views,key=lambda v:(self.losses[v],self.views.index(v)))

    def _terminal_context(self,obs):
        # Causal evidence is immediate reward evidence, not long-term return.
        # Only permit overrides in empirically one-step contexts; do not
        # replace a planner's delayed-reward decision in a known sequence.
        model=self.models["relational"]
        for a in obs.actions:
            counts=model.local.counts(0,(),obs,a)
            if sum(counts.values())<4 or any(not o.done for o in counts):
                return False
        return True

    def choose(self,scene,*,causal_context=True):
        if type(causal_context) is not bool:
            raise ValueError("invalid causal context flag")
        if not self.active or self.pending is not None or type(scene) is not Scene:
            raise RuntimeError("invalid decision boundary")
        encoded={v:encode(scene,v) for v in self.views}
        selected=self._select_view()
        abstract=self._abstract()
        p,pairs=encoded[selected]
        causal_obs,causal_pairs=encoded["relational"]
        # Uniform intervention scheduling is independent of predicted rewards.
        randomized=self.rng.random()<self.probe_rate
        if randomized:
            handle=self.rng.choice(tuple(a.handle for a in scene.actions))
            decision=self.models[selected].record_choice(p,dict(pairs)[handle],"intervention")
            self.probes+=1
        else:
            model=self.models[selected]
            decision=model.choose(p)
            handle=next(h for h,a in pairs if a==decision.action)
            causal_action=dict(causal_pairs)[handle]
            proposed=self.book.recommendation(causal_obs,causal_action,self.tick)
            if causal_context and self.causal_enabled and proposed!=causal_action and self._terminal_context(causal_obs):
                handle=next(h for h,a in causal_pairs if a==proposed)
                # Re-score the actual replacement before seeing any outcome.
                model.pending=None
                decision=model.record_choice(p,dict(pairs)[handle],"causal_override")
                self.overrides+=1
        predictions={}
        reward_predictions={}
        for v,(obs,pairs) in encoded.items():
            action=dict(pairs)[handle]
            model=self.models[v]
            if v!=selected:
                model.record_choice(obs,action,"shadow")
            d=model.pending
            predictions[v]=model._distribution(d.depth,model.trail,obs,action)[0]
            reward_predictions[v]=d.prediction
        self.pending=(selected,predictions)
        self.counts[selected]+=1
        self.meta={"randomized":randomized,"causal_context":causal_context,"context":causal_obs,
                   "causal_action":dict(causal_pairs)[handle],
                   "signal":self.signal,"abstract":abstract,
                   "reward_predictions":reward_predictions,
                   "reason":decision.exploration}
        return handle,decision

    def observe(self,reward,next_scene):
        if self.meta is None:
            raise RuntimeError("no pending integrated decision")
        m=self.meta
        # Validate outcome before mutating any evidence ledger.
        Outcome(reward,None)
        selected=self.pending[0]
        if m["causal_context"] and m["randomized"] and len(m["context"].actions)>1:
            self.book.record(m["context"],m["context"].actions,m["causal_action"],reward,self.tick)
        losses={v:(p-reward)**2 for v,p in m["reward_predictions"].items()}
        record=self.router.observe(m["signal"],losses["exact"],losses[m["abstract"]])
        super().observe(reward,next_scene)
        self.signal=int(losses[selected]>0.25)
        self.tick+=1
        self.meta=None
        return record


def run_integrated(agent,world,steps):
    if type(steps) is not int or steps<1:
        raise ValueError("positive step count required")
    agent.begin()
    scene=world.reset()
    rows=[]
    initial_promotions=agent.router.promotions
    initial_overrides=agent.overrides
    initial_probes=agent.probes
    architecture=[]
    for _ in range(steps):
        handle,decision=agent.choose(scene)
        selected=agent.pending[0]
        reward,nxt=world.step(handle)
        record=agent.observe(reward,nxt)
        if record is not None:
            architecture.append(record)
        rows.append({"reward":reward,"prediction":decision.prediction,
                     "view":selected,"reason":decision.exploration,
                     "action":handle})
        scene=world.reset() if nxt is None else nxt
    evidence={"proposals":agent.book.proposals,"completed":agent.book.completed,
              "contrasts":list(agent.book.records),
              "architecture":architecture,
              "promotions":agent.router.promotions-initial_promotions,
              "overrides":agent.overrides-initial_overrides,
              "probes":agent.probes-initial_probes,
              "genome":agent.router.genome.nodes}
    agent.end()
    return tuple(rows),evidence
