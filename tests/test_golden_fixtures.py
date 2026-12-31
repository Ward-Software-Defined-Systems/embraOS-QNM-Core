"""M0 verification tests for ``sandbox/export_golden_fixtures.py`` and ``fixtures/golden_v1``."""

from __future__ import annotations

import hashlib
import json

from sandbox.export_golden_fixtures import (
    DEFAULT_OUT_DIR,
    GOLDEN_SCHEMA,
    check_all,
    export_all,
)

EXPECTED_FILES = (
    "embra_algebra.json",
    "casimir_and_stress.json",
    "midpoint_trajectories.json",
    "h_theta_and_lifts.json",
    "readout_vectors.json",
)


def test_golden_v1_directory_is_present_and_byte_reproducible(tmp_path):
    assert DEFAULT_OUT_DIR.is_dir(), f"missing {DEFAULT_OUT_DIR} — run export_golden_fixtures"
    assert check_all(DEFAULT_OUT_DIR) == []

    fresh_digests = export_all(tmp_path)
    for fname in (*EXPECTED_FILES, "manifest.json"):
        committed = (DEFAULT_OUT_DIR / fname).read_bytes()
        regenerated = (tmp_path / fname).read_bytes()
        assert committed == regenerated, f"{fname} drifted from deterministic exporter"
        assert hashlib.sha256(committed).hexdigest() == fresh_digests[fname]


def test_golden_v1_manifest_checksums_and_schema_invariants():
    manifest = json.loads((DEFAULT_OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == GOLDEN_SCHEMA
    assert set(manifest["fixture_digests"]) == set(EXPECTED_FILES)

    for fname, expected_sha in manifest["fixture_digests"].items():
        raw_bytes = (DEFAULT_OUT_DIR / fname).read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == expected_sha
        raw_text = raw_bytes.decode("utf-8")
        assert "_comment" not in raw_text

    alg = json.loads((DEFAULT_OUT_DIR / "embra_algebra.json").read_text(encoding="utf-8"))
    assert alg["embra"]["n"] == 100
    assert alg["embra"]["m"] == 321
    assert alg["embra"]["rank_j0"] == 100
    assert alg["embra"]["index"] == 321
    assert alg["embra"]["perfect_matching"] is True
    assert alg["meridian"]["n"] == 100
    assert alg["meridian"]["m"] == 349

    cas = json.loads((DEFAULT_OUT_DIR / "casimir_and_stress.json").read_text(encoding="utf-8"))
    assert cas["non_perfect_matching_soul"]["vertex_casimir_dim"] == 3
    assert cas["so3_curved_leaf"]["max_casimir_drift_200"] < 1e-12
    assert cas["embra_dagger_and_stress"]["tangential_stress_report"]["normal_l2_stress"] == 0.0
    assert cas["embra_dagger_and_stress"]["active_stress_report"]["directional_stress"] > 0.0

    mid = json.loads((DEFAULT_OUT_DIR / "midpoint_trajectories.json").read_text(encoding="utf-8"))
    assert len(mid["free_h0"]["steps_0_to_16"]) == 17
    assert mid["free_h0"]["max_h0_drift_2000"] < 1e-12
    assert all(abs(s - 2.0) < 0.05 for s in mid["free_h0"]["slopes"])

    htheta = json.loads((DEFAULT_OUT_DIR / "h_theta_and_lifts.json").read_text(encoding="utf-8"))
    assert htheta["hidden"] == 32
    assert len(htheta["probes"]) == 8
    assert "64" in htheta["driven_rollout"]["snapshots"]
