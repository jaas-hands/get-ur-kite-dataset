"""Byte-identity check for the prim generator (prim_x must not change prim output).

Rebuilds the given prim ids with build_prim.build_one into a temporary directory and compares hand.json, hand.xml and
template.npz byte for byte against an existing hands directory (default $GETKITE_DATASET/prim/hands). template.npz is
also compared array by array. Bodies whose stored template was later repaired in place by repair_prim_fps.py (listed in
fps_repair.json; P0036 in P0000-P0049) hold an extra "fps_plain" array and cannot be byte-identical to a fresh build;
they pass if hand.json / hand.xml are byte-identical and every array the generator writes is equal.

    python scripts/check_prim_identity.py --ids 0 50                 # P0000..P0049 through build_one
    python scripts/check_prim_identity.py --ids 0 50 --via-start     # through the --start code path (build_range)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kite_data import build_prim  # noqa: E402


def compare(ref: Path, new: Path) -> dict:
    out = {}
    for f in ("hand.json", "hand.xml", "template.npz"):
        out[f] = (ref / f).read_bytes() == (new / f).read_bytes()
    a, b = np.load(ref / "template.npz"), np.load(new / "template.npz")
    out["template_arrays"] = sorted(a.files) == sorted(b.files) and all(
        a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in a.files)
    # bodies repaired in place by repair_prim_fps.py (listed in <hands>/fps_repair.json) carry an extra "fps_plain" array
    # (their pre-repair fps) and were re-saved uncompressed; every array the generator writes must still be equal
    out["template_arrays_excl_fps_plain"] = sorted(set(a.files) - {"fps_plain"}) == sorted(b.files) and all(
        a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in b.files)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs=2, type=int, default=[0, 50], help="half-open index range")
    ap.add_argument("--ref", default=os.path.expandvars("$GETKITE_DATASET/prim/hands"))
    ap.add_argument("--via-start", action="store_true", help="build through build_prim.main(['hands', '--start', ...])")
    ap.add_argument("--out", default=None, help="optional JSON result")
    a = ap.parse_args()
    ref = Path(a.ref)
    with tempfile.TemporaryDirectory() as td:
        if a.via_start:
            build_prim.main(["hands", "--start", str(a.ids[0]), "--n", str(a.ids[1] - a.ids[0]), "--out", td, "--workers", "4"])
        else:
            for i in range(*a.ids):
                build_prim.build_one((i, build_prim.SEED, td))
        res = {f"P{i:04d}": compare(ref / f"P{i:04d}", Path(td) / f"P{i:04d}") for i in range(*a.ids)}
    keys = ("hand.json", "hand.xml", "template.npz", "template_arrays", "template_arrays_excl_fps_plain")
    summ = {k: sum(r[k] for r in res.values()) for k in keys} | {"n": len(res)}
    rep = ref / "fps_repair.json"
    repaired = set(json.loads(rep.read_text())) if rep.exists() else set()
    summ["fps_repaired_in_range"] = sorted(k for k in res if k in repaired)
    summ["all_bytes_identical"] = all(r["hand.json"] and r["hand.xml"] and r["template.npz"] for r in res.values())
    # pass: byte-identical, or (fps-repaired body) hand.json / hand.xml byte-identical and all generator arrays equal
    summ["pass"] = all(r["hand.json"] and r["hand.xml"] and (r["template.npz"] or (k in repaired and r["template_arrays_excl_fps_plain"]))
                       for k, r in res.items())
    print(json.dumps(summ))
    bad = {k: v for k, v in res.items() if not all(v.values())}
    if bad:
        print("differences:", json.dumps(bad)[:2000])
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summ, "per_hand": res}, indent=1))
    sys.exit(0 if summ["pass"] else 1)


if __name__ == "__main__":
    main()
