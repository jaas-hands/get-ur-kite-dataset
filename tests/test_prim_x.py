"""prim_x extended generator (kite_data.prim_hand.sample_spec_x; 2026-11-28)."""
import json

import mujoco
import numpy as np

from kite_data.build_prim import EXCLUDED_LAYOUTS, build_one_x
from kite_data.prim_hand import PRIM_X, PrimHand, joint_layout, sample_spec, sample_spec_x, spec_from_dict

SEED = 20261119


def test_prim_descriptor_has_no_prim_x_keys():
    for i in range(20):
        d = PrimHand(sample_spec(i, SEED)).descriptor()
        assert "variant" not in d and "variant" not in d["spec"] and "layout" not in d
        for f in d["spec"]["fingers"]:
            assert "axes" not in f and "palm_offset" not in f
        assert "prim_x" not in d["generator"]


def test_prim_x_deterministic_and_roundtrip():
    for i in range(20):
        a, b = sample_spec_x(i, SEED), sample_spec_x(i, SEED)
        da = PrimHand(a).descriptor()
        assert json.dumps(da) == json.dumps(PrimHand(b).descriptor())
        assert json.dumps(PrimHand(spec_from_dict(da["spec"])).descriptor()) == json.dumps(da)
        assert a.id == f"X{i:04d}" and a.variant == "prim_x"


def test_prim_x_stream_differs_from_prim():
    assert any(sample_spec_x(i, SEED).fingers[0].link_lengths != sample_spec(i, SEED).fingers[0].link_lengths for i in range(5))


def test_prim_x_fk_matches_mujoco_and_axes_unit():
    for i in range(15):
        h = PrimHand(sample_spec_x(i, SEED))
        for j in h.joints:
            assert abs(np.linalg.norm(j.axis) - 1) < 1e-12
        mm = mujoco.MjModel.from_xml_string(h.to_mjcf()); dd = mujoco.MjData(mm)
        q = np.random.default_rng(i).uniform(h.lower, h.upper)
        for j in h.joints:
            dd.qpos[mm.jnt_qposadr[mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, j.name)]] = q[j.dof]
        mujoco.mj_kinematics(mm, dd)
        T = h.fk(q)
        for l in h.links:
            b = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, l)
            assert np.abs(dd.xpos[b] - T[l][:3, 3]).max() < 1e-6


def test_palm_joint_zero_pose_puts_finger_at_knuckle():
    seen = 0
    for i in range(60):
        s = sample_spec_x(i, SEED)
        h = PrimHand(s)
        T = h.fk(np.zeros(h.n_dof))
        for f in s.fingers:
            if f.joint_types[0] != "cmc":
                continue
            seen += 1
            assert f.name != "thumb" and f.same_point[0] and f"{f.name}_l0" not in h.geom
            knuckle = T[f"{f.name}_l1"][:3, 3]
            assert knuckle[2] > f.mount_xyz[2] and abs(knuckle[1] - f.mount_xyz[1]) < 1e-9
            assert knuckle[2] >= s.palm_size[1] * (1 - PRIM_X["stagger"][1]) - 1e-12
    assert seen > 0


def test_build_one_x_respects_caps(tmp_path):
    for i in range(6):
        r = build_one_x((i, SEED, str(tmp_path)))
        d = json.loads((tmp_path / r["id"] / "hand.json").read_text())
        assert d["n_dof"] <= PRIM_X["max_dof"]
        assert tuple(d["layout"]) not in EXCLUDED_LAYOUTS
        assert tuple(d["layout"]) == joint_layout(spec_from_dict(d["spec"]))
