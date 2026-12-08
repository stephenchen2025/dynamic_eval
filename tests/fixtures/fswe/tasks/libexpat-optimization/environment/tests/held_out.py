"""Fixture held-out workloads."""
from workloads import benchmark_workloads

# (kind, mode, KB, salt)
_BENCH = [
    ("tags", "ns1-oneshot", 128, 5011),
    ("attrs", "ns1-oneshot", 112, 5021),
    ("text", "ns0-chunked", 160, 5039),
    ("ns", "ns1-oneshot", 144, 5077),
    ("tags", "ns0-oneshot", 80, 5107),
]


def workloads():
    return benchmark_workloads(_BENCH)
