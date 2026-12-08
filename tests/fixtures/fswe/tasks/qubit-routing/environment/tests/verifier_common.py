import os
import random


def verifier_instances():
    rng = random.Random(int(os.environ.get("QUBIT_ROUTING_VERIFIER_SEED", "90419")))
    return [rng.random() for _ in range(3)]
