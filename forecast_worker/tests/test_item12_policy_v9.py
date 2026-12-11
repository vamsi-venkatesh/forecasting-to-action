"""Item 12: interval policy v9 — issue-time radii on the latest published errors and a prequential range record as the
verdict, while frozen v8 / v7 / v6 contracts replay byte-identically (v8 hashes pinned from fb96df7-era code)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from forecast_worker import calibration as C                          # noqa: E402
from forecast_worker.tests.test_p5a_calibration import _cal          # noqa: E402
from forecast_worker.tests.test_p5c_calibration import V6_SHA, V7_SHA, _ho   # noqa: E402

V8_SHA = "7c7eed32b658ee9d0b672d8d650b5aeee055e82be1509fd0dfc917f4a9da297e"        # computed with the a318242 code
V8_AUDIT_SHA = "bae3854ff3ee5e9eafd4facc90491918c14b0a8a99fd1b07c49f208bd0f09d74"


def test_v8_v7_v6_contracts_replay_exactly_and_v9_is_the_default(tmp_path):
    cal = _cal({"calm": 1.0, "wild": 20.0, "mid": 5.0, "nat": 5.0, "tiny": 5.0}, native={"nat"}, short={"tiny"})
    ids = sorted(cal.unique_id.unique())
    v8 = C.fit(cal, tmp_path, "ets", "monthly", 1, 0, "2030-01-01", ids, policy=8)
    assert v8["sha256"] == V8_SHA
    assert hashlib.sha256(json.dumps(C.audit(v8, _ho()), sort_keys=True).encode()).hexdigest() == V8_AUDIT_SHA
    assert C.fit(cal, tmp_path, "ets", "monthly", 1, 0, "2030-01-01", ids, policy=7)["sha256"] == V7_SHA
    assert C.fit(_cal({"s1": 1.0, "s2": 2.0, "s3": 3.0}), tmp_path, "ets", "monthly", 1, 0, "2030-01-01", ["s1", "s2", "s3"], policy=6)["sha256"] == V6_SHA
    assert C.DEFAULT_POLICY["version"] == 9 and C.policy_record(9) is C.POLICY_V9 and C.policy_record(8) is C.POLICY_V8
    v9 = C.fit(cal, tmp_path, "ets", "monthly", 1, 0, "2030-01-01", ids, policy=9)
    assert v9["policy"]["version"] == 9 and v9["policy"]["construction"] == "recency_series" and v9["sha256"] != V8_SHA
    assert not C.needs_sigma(9, v9["policy"])


def _rows(n=60, jump=40, seed=1):
    """monthly origins, horizons 1-2, gap 0; errors sd 10 before origin `jump`, sd 1 after (a calmer regime)."""
    rng = np.random.default_rng(seed); out = []
    for k in range(n):
        o = pd.Timestamp("2020-01-01") + pd.DateOffset(months=k)
        for s in ("a", "b", "c"):
            for h in (1, 2):
                ds = o + pd.DateOffset(months=h)
                out.append({"unique_id": s, "origin": o, "horizon": h, "ds": ds, "yhat": 100.0,
                            "y": 100.0 + rng.normal(0, 10.0 if k < jump else 1.0),
                            "available_at": pd.Timestamp(ds + pd.DateOffset(months=1), tz="UTC")})
    return pd.DataFrame(out)


CUT = lambda o: pd.Timestamp(pd.Timestamp(o) + pd.DateOffset(months=1), tz="UTC")


def test_prequential_ranges_never_use_an_unpublished_error_and_are_nested():
    r = _rows()
    a = C.prequential_v9(r, CUT, C.POLICY_V9)
    assert len(a) and ((a.lo_90 <= a.lo_80) & (a.lo_80 <= a.lo_50) & (a.hi_50 <= a.hi_80) & (a.hi_80 <= a.hi_90)).all()
    p = r.copy(); p.loc[p.origin == p.origin.max(), "y"] = 1e9        # poison the last origin's actuals
    b = C.prequential_v9(p, CUT, C.POLICY_V9)
    cols = [c for c in a.columns if c.startswith(("lo_", "hi_"))]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


def test_record_is_the_verdict_and_states_its_size(tmp_path):
    r = _rows()
    rec = C.record_v9(C.prequential_v9(r, CUT, C.POLICY_V9), C.POLICY_V9, 2)
    s = rec["summary"]
    assert rec["record"] == "prequential" and s["n"] > 0 and s["text"] == f"held {s['coverage_pct']:.1f}% of {s['n']} past targets, nominal 80%"
    assert {x["horizon"] for x in rec["by_horizon"]} == {1, 2} and all("n_eff" in x and "p_holm" in x for x in rec["by_horizon"])
    assert [x["level"] for x in rec["by_level"]] == [50, 80, 90]


def test_issue_radii_use_the_latest_published_errors_and_are_hash_checked(tmp_path):
    r = _rows()
    cal_rows = r[r.origin < pd.Timestamp("2022-07-01")]                 # the block before a holdout (wide errors)
    frozen = C.fit(cal_rows.assign(origin=cal_rows.origin), tmp_path, "ets", "monthly", 2, 0,
                   str(pd.Timestamp("2022-09-01", tz="UTC")), ["a", "b", "c"], policy=9)
    issue = C.issue_calibration_v9(r, frozen, r.available_at.max())
    old = {(e["node"], e["horizon"]): e["radius"] for e in frozen["radii"] if e["kind"] == "leaf"}
    new = {(e["node"], e["horizon"]): e["radius"] for e in issue["radii"] if e["kind"] == "leaf"}
    assert [e for e in issue["radii"] if e["kind"] == "aggregate"] == [e for e in frozen["radii"] if e["kind"] == "aggregate"]
    assert all(new[k] < old[k] / 2 for k in old)                         # the calmer latest errors narrow the range
    assert all(e["method"] == "recency_conformal" and e["calibrated_through"] >= "2024-10-01" for e in issue["radii"] if e["kind"] == "leaf")
    contract = C.issue_contract_v9(frozen, issue)
    assert contract["issue_sha256"] == issue["sha256"] and contract["radii"] == issue["radii"]
    with pytest.raises(SystemExit):
        C.issue_contract_v9(frozen, {**issue, "radii": issue["radii"][:-1]})
    fc = pd.DataFrame({"unique_id": ["a", "b", "c"], "horizon": 1, "yhat": 100.0, "ds": pd.Timestamp("2025-02-01")})
    rec = C.record_v9(C.prequential_v9(r, CUT, C.POLICY_V9), C.POLICY_V9, 2)
    out = C.issue_ranges(C.apply_leaf(fc, contract), contract, rec, tmp_path)
    out = out[out.node.isin(["a", "b", "c"])]
    assert set(out.range_record) == {"prequential"} and (out.calibration_sha256 == issue["sha256"]).all()
    assert out.record_n.notna().all() and out.record_coverage_pct.notna().all()
    assert ((out.hi - out.lo) / 2 == [new[(n, 1)] for n in out.node]).all()
