"""Fixture: same names and shapes as the upstream module, synthetic content."""
MODES = ("ns0-oneshot", "ns0-chunked", "ns1-oneshot", "ns1-chunked")


def _wl(kind, mode, kbytes, salt=0):
    return {"key": f"{kind}-{kbytes}k-{mode.replace('-', '')}", "kind": kind, "mode": mode,
            "bytes": kbytes * 1024, "salt": salt}


_PUBLIC = [
    ("tags", "ns0-oneshot", 96),
    ("attrs", "ns0-oneshot", 96),
    ("text", "ns0-oneshot", 128),
    ("ns", "ns1-oneshot", 96),
    ("tags", "ns0-chunked", 96),
]


def benchmark_workloads(specs=None):
    wls = [_wl(*spec) for spec in (specs or _PUBLIC)]
    keys = [w["key"] for w in wls]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate workload keys")
    return wls
