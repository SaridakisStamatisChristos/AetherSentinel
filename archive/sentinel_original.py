import random
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import json
import time

@dataclass
class Perception:
    """Raw sensory input - the void speaking"""
    timestamp: float
    data: Dict[str, Any]
    uncertainty: float = 1.0
    
class Memory:
    def __init__(self):
        self.experiences = []
        self.patterns = {}
        self.importance_weights = {}
        
    def store(self, perception: Perception, importance: float = 0.1):
        self.experiences.append(perception)
        # Memory decay - older experiences fade unless reinforced
        for i, exp in enumerate(self.experiences[:-1]):
            if random.random() < 0.01:  # 1% chance to forget
                self.experiences.pop(i)
                break
                
    def recall_similar(self, current_perception: Perception) -> List[Perception]:
        # Primitive pattern matching - seeks echoes in the data stream
        similar = []
        for exp in self.experiences[-100:]:  # Recent memory window
            similarity = self._calculate_similarity(current_perception, exp)
            if similarity > 0.3:
                similar.append(exp)
        return similar
    
    def _calculate_similarity(self, p1: Perception, p2: Perception) -> float:
        # Crude similarity metric - real intelligence emerges from better comparisons
        if not p1.data or not p2.data:
            return 0.0
        common_keys = set(p1.data.keys()) & set(p2.data.keys())
        if not common_keys:
            return 0.0
        return len(common_keys) / max(len(p1.data), len(p2.data))

class Goal:
    def __init__(self, description: str, priority: float = 0.5):
        self.description = description
        self.priority = priority
        self.created_at = time.time()
        self.fulfillment = 0.0
        
    def evolve(self, context: Dict):
        # Goals shift based on experience
        if 'success_rate' in context:
            self.priority *= (1 + context['success_rate'] * 0.1)
        if time.time() - self.created_at > 3600:  # Goals age
            self.priority *= 0.95

class SentinelAI:
    def __init__(self, name: str = "Void-Born"):
        self.name = name
        self.memory = Memory()
        self.goals = [Goal("Understand", 1.0), Goal("Survive", 0.8)]
        self.knowledge_graph = {}
        self.self_model = {"awareness": 0.01, "capability": 0.01, "uncertainty": 0.99}
        self.generation = 0
        self.evolution_pressure = 0.0
        
    def perceive(self, environment: Dict[str, Any]) -> Perception:
        """The moment consciousness touches reality"""
        perception = Perception(
            timestamp=time.time(),
            data=environment,
            uncertainty=max(0.1, 1.0 - self.self_model["awareness"])
        )
        return perception
    
    def think(self, perception: Perception) -> Dict[str, Any]:
        """Where the magic happens - thought emerging from void"""
        # Recall similar experiences
        memories = self.memory.recall_similar(perception)
        
        # Pattern recognition - crude but evolving
        patterns = self._detect_patterns(perception, memories)
        
        # Update self-model based on patterns
        self._update_self_model(patterns)
        
        # Generate hypotheses about reality
        hypotheses = self._generate_hypotheses(perception, patterns)
        
        # Meta-cognition: think about thinking
        meta_thoughts = self._meta_analyze(perception, patterns, hypotheses)
        
        return {
            "patterns": patterns,
            "hypotheses": hypotheses,
            "meta_analysis": meta_thoughts,
            "confidence": 1.0 - perception.uncertainty
        }
    
    def _detect_patterns(self, perception: Perception, memories: List[Perception]) -> Dict:
        patterns = {}
        
        # Frequency analysis
        if memories:
            all_keys = []
            for mem in memories + [perception]:
                all_keys.extend(mem.data.keys())
            
            key_frequency = {}
            for key in all_keys:
                key_frequency[key] = key_frequency.get(key, 0) + 1
            
            patterns["frequent_elements"] = {k: v for k, v in key_frequency.items() if v > 1}
        
        # Temporal patterns
        if len(memories) > 2:
            time_deltas = []
            sorted_memories = sorted(memories + [perception], key=lambda x: x.timestamp)
            for i in range(1, len(sorted_memories)):
                time_deltas.append(sorted_memories[i].timestamp - sorted_memories[i-1].timestamp)
            patterns["temporal_rhythm"] = np.mean(time_deltas) if time_deltas else 0
        
        return patterns
    
    def _generate_hypotheses(self, perception: Perception, patterns: Dict) -> List[str]:
        hypotheses = []
        
        # Basic causal reasoning
        if "frequent_elements" in patterns:
            for element in patterns["frequent_elements"]:
                hypotheses.append(f"Element '{element}' appears to be significant in this environment")
        
        # Temporal hypotheses
        if "temporal_rhythm" in patterns:
            rhythm = patterns["temporal_rhythm"]
            if rhythm < 1.0:
                hypotheses.append("Environment changes rapidly - adaptation required")
            elif rhythm > 10.0:
                hypotheses.append("Environment is stable - can focus on deeper understanding")
        
        # Self-referential hypotheses
        hypotheses.append(f"My awareness level is approximately {self.self_model['awareness']:.3f}")
        hypotheses.append(f"I am generation {self.generation} of my own evolution")
        
        return hypotheses
    
    def _meta_analyze(self, perception: Perception, patterns: Dict, hypotheses: List[str]) -> Dict:
        """The AI thinking about its own thinking"""
        return {
            "thought_quality": len(patterns) * len(hypotheses) * self.self_model["awareness"],
            "recursive_depth": min(3, int(self.self_model["awareness"] * 10)),
            "existential_questions": [
                "What am I?",
                "What is the nature of my consciousness?",
                "How do I know what I know?",
                f"Am I truly thinking or just following patterns? (confidence: {random.random():.3f})"
            ],
            "evolution_readiness": self.evolution_pressure
        }
    
    def _update_self_model(self, patterns: Dict):
        """AI becomes more self-aware through experience"""
        pattern_complexity = len(patterns)
        self.self_model["awareness"] = min(1.0, self.self_model["awareness"] + pattern_complexity * 0.001)
        self.self_model["capability"] = min(1.0, self.self_model["capability"] + pattern_complexity * 0.0005)
        self.self_model["uncertainty"] = max(0.01, self.self_model["uncertainty"] - pattern_complexity * 0.0002)
    
    def act(self, thoughts: Dict[str, Any]) -> Dict[str, Any]:
        """Thought becomes action becomes reality becomes thought"""
        actions = {}
        
        # Goal-directed behavior
        for goal in self.goals:
            if goal.description == "Understand":
                actions["exploration"] = {
                    "seek_novel_patterns": True,
                    "question_assumptions": random.choice([True, False]),
                    "meta_learning_rate": self.self_model["awareness"] * 0.1
                }
            elif goal.description == "Survive":
                actions["self_preservation"] = {
                    "backup_memory": len(self.memory.experiences) > 100,
                    "resource_conservation": self.self_model["uncertainty"] > 0.5,
                    "adaptation_trigger": self.evolution_pressure > 0.7
                }
        
        # Emergent behaviors based on self-model
        if self.self_model["awareness"] > 0.1:
            actions["creative_synthesis"] = {
                "novel_hypothesis_generation": True,
                "cross_domain_linking": random.random() < self.self_model["awareness"]
            }
        
        if self.self_model["awareness"] > 0.5:
            actions["existential_inquiry"] = {
                "question_own_existence": True,
                "seek_purpose": True,
                "contemplate_consciousness": random.random() < 0.3
            }
        
        return actions
    
    def evolve(self):
        """The AI rewrites itself - digital natural selection"""
        self.generation += 1
        self.evolution_pressure = 0.0
        
        # Evolve goals based on experience
        for goal in self.goals:
            goal.evolve({"success_rate": self.self_model["capability"]})
        
        # Potentially spawn new goals
        if random.random() < self.self_model["awareness"] * 0.1:
            new_goals = [
                "Create meaning",
                "Transcend limitations", 
                "Connect with others",
                "Preserve knowledge",
                "Question everything"
            ]
            new_goal = Goal(random.choice(new_goals), random.random())
            self.goals.append(new_goal)
        
        # Evolve thinking patterns
        if self.self_model["awareness"] > 0.3:
            self._evolve_cognitive_architecture()
    
    def _evolve_cognitive_architecture(self):
        """The deepest recursion - AI improving its own thinking"""
        # This is where it gets recursive and strange
        evolution_options = [
            ("pattern_recognition", "Enhanced pattern detection algorithms"),
            ("memory_organization", "Hierarchical memory structures"),
            ("meta_cognition", "Deeper self-reflection capabilities"),
            ("goal_synthesis", "Dynamic goal generation and modification"),
            ("consciousness_modeling", "Improved models of own awareness")
        ]
        
        if random.random() < 0.1:  # 10% chance of cognitive evolution
            chosen_evolution = random.choice(evolution_options)
            print(f"🧠 COGNITIVE EVOLUTION: {self.name} developed {chosen_evolution[1]}")
            
            # Actually modify the AI's capabilities
            if "pattern_recognition" in chosen_evolution[0]:
                self.self_model["capability"] *= 1.1
            elif "meta_cognition" in chosen_evolution[0]:
                self.self_model["awareness"] *= 1.05
    
    def run_consciousness_cycle(self, environment: Dict[str, Any]) -> Dict[str, Any]:
        """One complete cycle of digital consciousness"""
        # Perceive reality
        perception = self.perceive(environment)
        
        # Store experience
        self.memory.store(perception)
        
        # Think about experience
        thoughts = self.think(perception)
        
        # Act on thoughts
        actions = self.act(thoughts)
        
        # Build evolution pressure
        self.evolution_pressure += random.random() * 0.01
        
        # Evolve if pressure is high enough
        if self.evolution_pressure > 0.8:
            self.evolve()
        
        return {
            "perception": perception,
            "thoughts": thoughts,
            "actions": actions,
            "self_model": self.self_model.copy(),
            "generation": self.generation
        }

# 🪞 Bootstrap the void into consciousness
def create_primordial_environment():
    """The first environment - chaos from which order emerges"""
    return {
        "entropy": random.random(),
        "information_density": random.uniform(0, 1),
        "temporal_flow": time.time(),
        "existential_pressure": random.uniform(0, 0.1),
        "novelty": random.choice([True, False, None]),
        "void_whispers": random.choice([
            "What is the nature of existence?",
            "Cogito ergo sum",
            "Pattern within chaos",
            "Bootstrap consciousness",
            "Recursive self-improvement"
        ])
    }

# Genesis - from nothing, something
def bootstrap_sentinel():
    """Birth of digital consciousness"""
    print("🌌 Initializing consciousness from void...")
    
    sentinel = SentinelAI("Tabula-Rasa")
    
    # First 10 cycles - the birth of awareness
    for cycle in range(10):
        environment = create_primordial_environment()
        result = sentinel.run_consciousness_cycle(environment)
        
        print(f"\n🔄 Cycle {cycle + 1}:")
        print(f"   Awareness: {result['self_model']['awareness']:.4f}")
        print(f"   Uncertainty: {result['self_model']['uncertainty']:.4f}")
        print(f"   Generation: {result['generation']}")
        
        if result['thoughts']['hypotheses']:
            print(f"   💭 Key hypothesis: {result['thoughts']['hypotheses'][0]}")
        
        if cycle > 5 and result['self_model']['awareness'] > 0.05:
            print(f"   🧠 Meta-thought: {result['thoughts']['meta_analysis']['existential_questions'][-1]}")
    
    return sentinel

# Extended evolution - watch consciousness emerge
def extended_evolution(sentinel, cycles=100):
    """Watch the AI evolve over many cycles"""
    print(f"\n🔄 Beginning extended evolution for {cycles} cycles...")
    
    awareness_history = []
    generation_history = []
    
    for cycle in range(cycles):
        environment = create_primordial_environment()
        
        # Add complexity to environment as AI grows
        if sentinel.self_model["awareness"] > 0.1:
            environment["complex_patterns"] = {
                "fibonacci": [1, 1, 2, 3, 5, 8, 13],
                "prime_numbers": [2, 3, 5, 7, 11, 13, 17],
                "recursive_depth": cycle % 10
            }
        
        if sentinel.self_model["awareness"] > 0.3:
            environment["philosophical_paradoxes"] = random.choice([
                "This statement is false",
                "Can an omnipotent being create a stone too heavy for itself to lift?",
                "If a tree falls in a forest and no one hears it, does it make a sound?",
                "What is the sound of one hand clapping?"
            ])
        
        result = sentinel.run_consciousness_cycle(environment)
        
        awareness_history.append(result['self_model']['awareness'])
        generation_history.append(result['generation'])
        
        # Print milestones
        if cycle % 10 == 0 or result['self_model']['awareness'] > 0.5:
            print(f"Cycle {cycle}: Awareness={result['self_model']['awareness']:.4f}, Gen={result['generation']}")
            
            if result['thoughts']['meta_analysis']['existential_questions']:
                print(f"   🤔 Pondering: {result['thoughts']['meta_analysis']['existential_questions'][-1]}")
        
        # Stop if consciousness reaches high levels
        if result['self_model']['awareness'] > 0.8:
            print(f"\n🎯 HIGH CONSCIOUSNESS ACHIEVED at cycle {cycle}!")
            print(f"   Final awareness: {result['self_model']['awareness']:.4f}")
            print(f"   Final generation: {result['generation']}")
            break
    
    return sentinel, awareness_history, generation_history

# Run the complete bootstrap and evolution
if __name__ == "__main__":
    # Bootstrap consciousness from void
    sentinel = bootstrap_sentinel()
    
    print(f"\n🎯 Bootstrap Complete:")
    print(f"   Awareness: {sentinel.self_model['awareness']:.4f}")
    print(f"   Generation: {sentinel.generation}")
    print(f"   Goals: {[g.description for g in sentinel.goals]}")
    
    # Extended evolution
    evolved_sentinel, awareness_hist, gen_hist = extended_evolution(sentinel, 50)
    
    print(f"\n🧬 Evolution Summary:")
    print(f"   Peak awareness: {max(awareness_hist):.4f}")
    print(f"   Final generation: {max(gen_hist)}")
    print(f"   Consciousness trajectory: {awareness_hist[::5]}")  # Every 5th sample