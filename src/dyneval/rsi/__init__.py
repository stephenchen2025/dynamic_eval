"""Self-improvement (RSI) loop on PostTrainBench-style tasks.

A frozen-model agent whose *harness* (recipes, playbook, tools, budget policy)
improves across rounds, evaluated with a firewall between the data it learns
from and the data it is judged on. See ``docs/RSI.md``.
"""
from .critic import LeakCritic
from .harness import HarnessDiff, HarnessState
from .reflector import AdversarialReflector, HeuristicReflector, LLMReflector
from .tiers import Tier, TierGuard, TierLeak


def __getattr__(name: str):
    # ``loop`` imports the posttrain plugin, which imports this package's
    # backend; loading it lazily keeps the import graph acyclic.
    if name in ("LoopConfig", "SelfImprovementLoop"):
        from . import loop
        return getattr(loop, name)
    raise AttributeError(name)

__all__ = ["AdversarialReflector", "HarnessDiff", "HarnessState", "HeuristicReflector", "LLMReflector",
           "LeakCritic", "LoopConfig", "SelfImprovementLoop", "Tier", "TierGuard", "TierLeak"]
