# Platform-Stable HRF Library Fingerprint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `HrfLibrary.fingerprint` depend only on rounded candidate parameters, compare saved curves with a tolerance, and keep outputs written under the old curve-byte fingerprint loadable.

**Architecture:** `boldtailor.hrf_library` computes the fingerprint from `(id, kind, parameters rounded to 6 significant digits)` and exposes `legacy_fingerprint(library, curves)` that reproduces the old hash from saved curve bytes. The two example loaders that compare stored libraries, `multisession_inputs._library` and `session_hrf_import`, switch to `np.allclose` for curves and accept either the new or the legacy fingerprint from stored metadata.

**Tech Stack:** numpy, pandas, hashlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-platform-stable-hrf-library-fingerprint-design.md`

## Global Constraints

- Every command runs through `uv run`; tests first and watched RED; one-sentence docstrings on tests.
- Rounding is exactly `float(f"{p:.6g}")` per parameter; curve tolerance is exactly `np.allclose(a, b, rtol=0, atol=1e-9)`.
- Legacy hash is exactly `sha256(json.dumps([(c.id, c.kind, c.parameters) for c in candidates]).encode() + np.ascontiguousarray(curves, dtype=float).tobytes()).hexdigest()`, the pre-change formula.
- No estimate, design, or duplicate-parameter check changes.

## Review Focus

- Saved curves differing by platform noise (1e-13) with a legacy fingerprint in metadata: must load (Task 2 and Task 3 tests).
- Saved curves differing by 1e-3: must be rejected even when the fingerprint matches (Task 2 test).
- A fingerprint in metadata matching neither new nor legacy: rejected (Task 2 test).
- Two libraries whose parameters differ past the sixth significant digit: same fingerprint; differing in the fourth: different (Task 1 test).
- GLMsingle candidates, whose single integer parameter is the library index: rounding must leave them distinct and the from-table round trip exact (Task 1 test reuses `default_hrf_library(n_samples=8)` through the existing round-trip test, which keeps running).

---

### Task 1: Parameter-only fingerprint and `legacy_fingerprint`

**Files:**
- Modify: `src/boldtailor/hrf_library.py` (`HrfLibrary.__init__` digest at line ~240; add `_rounded(parameters)` near `_parameters` and public `legacy_fingerprint` after the class)
- Modify: `docs/api.md` line ~340 (HRF library row prose)
- Test: `tests/test_hrf_library.py`

**Interfaces:**
- Produces: `HrfLibrary.fingerprint` as described; `legacy_fingerprint(library: HrfLibrary, curves: np.ndarray) -> str` importable from `boldtailor.hrf_library`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_hrf_library.py`)

```python
def test_fingerprint_depends_on_parameters_rounded_to_six_significant_digits():
    """Ignore sub-rounding parameter noise and curve bytes; change with a real parameter change."""
    cls, _ = library_api()
    base = cls.from_parameters([[3.0, 10.0, 0.5, 0.5, 2.0, 0, 36]])
    noisy = cls.from_parameters([[3.0 * (1 + 1e-9), 10.0, 0.5 * (1 - 2e-12), 0.5, 2.0, 0, 36]])
    changed = cls.from_parameters([[3.001, 10.0, 0.5, 0.5, 2.0, 0, 36]])
    assert len(base.fingerprint) == 64
    assert noisy.fingerprint == base.fingerprint
    assert changed.fingerprint != base.fingerprint
    assert not np.array_equal(noisy.curves, base.curves)


def test_legacy_fingerprint_reproduces_the_curve_byte_hash():
    """Recompute the pre-change curve-byte fingerprint from supplied curves."""
    from hashlib import sha256
    import json
    from boldtailor.hrf_library import legacy_fingerprint

    cls, _ = library_api()
    library = cls.from_parameters([[3.0, 10.0, 0.5, 0.5, 2.0, 0, 36]])
    identity = [(c.id, c.kind, c.parameters) for c in library.candidates]
    expected = sha256(json.dumps(identity).encode() + library.curves.tobytes()).hexdigest()
    assert legacy_fingerprint(library, library.curves) == expected
    assert legacy_fingerprint(library, library.curves + 1e-13) != expected
    assert legacy_fingerprint(library, library.curves) != library.fingerprint
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_hrf_library.py -q -W error -k "six_significant or legacy_fingerprint"`
Expected: 2 failures: the first on `noisy.fingerprint == base.fingerprint`, the second with `ImportError` on `legacy_fingerprint`.

- [ ] **Step 3: Commit the tests**

```bash
git add tests/test_hrf_library.py
git commit -m "test: fingerprint HRF libraries by rounded parameters and reproduce the legacy curve hash"
```

- [ ] **Step 4: Implement**

In `HrfLibrary.__init__`: `identity = [(c.id, c.kind, _rounded(c.parameters)) for c in resolved]` and `digest = sha256(json.dumps(identity).encode()).hexdigest()`. Add `_rounded(parameters)` returning `[float(f"{p:.6g}") for p in parameters]`. Add `legacy_fingerprint(library, curves)` with the Global Constraints formula and a docstring saying it exists only to accept outputs written before the parameter-based fingerprint. Update the class docstring line about identity. In `docs/api.md` HRF library row, add: fingerprint hashes candidate kinds and parameters rounded to 6 significant digits, so it is stable across platforms; `legacy_fingerprint` recomputes the older curve-byte hash for stored outputs.

- [ ] **Step 5: Run the library tests and the direct consumers**

Run: `MPLBACKEND=Agg uv run pytest tests/test_hrf_library.py tests/test_glmsingle_hrf.py tests/test_sobol_hrf_library.py tests/test_hrf_timing.py tests/test_hrf_selection.py tests/test_selected_hrf_fit.py tests/test_hrf_glm.py tests/test_denoising.py -q -W error`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/boldtailor/hrf_library.py docs/api.md
git commit -m "feat: fingerprint HRF libraries by rounded parameters and expose the legacy curve hash"
```

---

### Task 2: Multisession loader tolerance and legacy acceptance

**Files:**
- Modify: `examples/bids_workflow/multisession_inputs.py:73-82` (`_library`)
- Modify: `examples/bids_workflow/README.md` ("Cortical surface figures" is unrelated; add one sentence to the multi-session section that describes loading saved sessions)
- Test: `examples/bids_workflow/test_multisession_analysis.py`

**Interfaces:**
- Consumes: `legacy_fingerprint` from Task 1.
- Produces: `_library(paths, metadata)` accepts curves within `atol=1e-9` and a metadata fingerprint equal to `library.fingerprint` or `legacy_fingerprint(library, saved_curves)`; otherwise raises `ValueError("Saved HRF library is inconsistent: ...")` as today.

- [ ] **Step 1: Write the failing tests** (append; `saved_sessions` yields `(root, sessions, library, brain)`; add `import numpy as np` and `from boldtailor.hrf_library import legacy_fingerprint` at the top if missing)

```python
def _rewrite_library(root, session, curves, fingerprint):
    base = root / f"sub-07/{session}/func/sub-07_{session}_task-nsdcore"
    npz = base.with_name(base.name + "_desc-HRF_library.npz")
    with np.load(npz) as archive:
        times = archive["times"]
    np.savez_compressed(npz, times=times, curves=curves)
    meta_path = base.with_name(base.name + "_desc-boldtailor_metadata.json")
    meta = json.loads(meta_path.read_text())
    meta["library_fingerprint"] = fingerprint
    meta_path.write_text(json.dumps(meta))


def test_platform_noise_in_saved_curves_with_a_legacy_fingerprint_loads(saved_sessions):
    """Accept curves within tolerance when metadata holds the pre-change curve-byte fingerprint."""
    root, sessions, library, _ = saved_sessions
    noisy = library.curves + 1e-13
    _rewrite_library(root, sessions[0], noisy, legacy_fingerprint(library, noisy))
    record = api("inputs").load_one_session(root, "sub-07", sessions[0], ["OLS"])
    assert record["library"].fingerprint == library.fingerprint


@pytest.mark.parametrize("case", ["curves", "fingerprint"])
def test_saved_library_beyond_tolerance_or_with_unknown_fingerprint_is_rejected(
    saved_sessions, case
):
    """Reject curves that differ by more than noise, and fingerprints matching neither form."""
    root, sessions, library, _ = saved_sessions
    curves = library.curves + (1e-3 if case == "curves" else 0.0)
    fingerprint = library.fingerprint if case == "curves" else "0" * 64
    _rewrite_library(root, sessions[0], curves, fingerprint)
    with pytest.raises(ValueError, match="inconsistent"):
        api("inputs").load_one_session(root, "sub-07", sessions[0], ["OLS"])
```

- [ ] **Step 2: Run to verify failure**

Run: `MPLBACKEND=Agg uv run pytest examples/bids_workflow/test_multisession_analysis.py -q -W error -k "legacy_fingerprint_loads or unknown_fingerprint"`
Expected: the legacy-loads test FAILS with `ValueError: Saved HRF library is inconsistent`; the two rejection cases PASS already (they pin behavior that must survive).

- [ ] **Step 3: Commit the tests**

```bash
git add examples/bids_workflow/test_multisession_analysis.py
git commit -m "test: load saved HRF libraries with curve tolerance and legacy fingerprints in the multi-session example"
```

- [ ] **Step 4: Implement `_library`**

Load `archive["curves"]` and `archive["times"]` inside the `with`; `same = np.allclose(library.curves, curves, rtol=0, atol=1e-9) and np.allclose(library.times, times, rtol=0, atol=1e-9)`; `accepted = {library.fingerprint, legacy_fingerprint(library, curves)}`; raise unless `same and metadata["library_fingerprint"] in accepted`. Keep the function under 15 lines; shape mismatches must raise the same `ValueError` (guard with a shape check before `allclose`). README: one sentence in the multi-session section that saved sessions from another machine load because library identity is parameter-based and curves are compared with a tolerance.

- [ ] **Step 5: Run the module tests**

Run: `MPLBACKEND=Agg uv run pytest examples/bids_workflow/test_multisession_analysis.py examples/bids_workflow/test_multisession_workflow.py -q -W error`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add examples/bids_workflow/multisession_inputs.py examples/bids_workflow/README.md
git commit -m "feat: load saved HRF libraries with curve tolerance and legacy fingerprints in the multi-session example"
```

---

### Task 3: Session HRF import tolerance and legacy acceptance

**Files:**
- Modify: `examples/bids_workflow/session_hrf_import.py` (`_same_library` 40-52, `_matching_provenance` 55-95, `_compatible_export` 112-121, `_import_from` 140-154)
- Test: `examples/bids_workflow/test_session_hrf.py`

**Interfaces:**
- Consumes: `legacy_fingerprint` from Task 1.
- Produces: `_same_library(root, stem, library) -> frozenset[str] | None`: the accepted fingerprints `{library.fingerprint, legacy_fingerprint(library, saved_curves)}` when the saved table rebuilds to `library.fingerprint` and saved curves/times are within `atol=1e-9`, else `None`. `_compatible_export(directory, settings, expected, limit, n_features, accepted)` compares `library_fingerprint` with `in accepted` and the other `METADATA_KEYS` with equality. `_matching_provenance(records, runs, root, library, maps, limit, task_model, accepted)` checks `activity["library_fingerprint"] in accepted`. `_import_from` calls `_same_library` first and threads `accepted` through.

- [ ] **Step 1: Write the failing test** (append to `test_session_hrf.py`; it already has `json`, `np`, `session_api`, `workflow_export`, `library`, `session_data`)

```python
def test_exports_with_platform_noise_and_legacy_fingerprints_are_reused(
    session_data, library, tmp_path, monkeypatch, workflow_export
):
    """Reuse a full-workflow export whose curves carry platform noise and whose metadata holds the legacy fingerprint."""
    from boldtailor.hrf_library import legacy_fingerprint

    root, prep = session_data
    npz = next(workflow_export.rglob("*_desc-HRF_library.npz"))
    with np.load(npz) as archive:
        noisy, times = archive["curves"] + 1e-13, archive["times"]
    np.savez_compressed(npz, times=times, curves=noisy)
    legacy = legacy_fingerprint(library, noisy)
    meta_path = next(workflow_export.rglob("*_desc-boldtailor_metadata.json"))
    meta = json.loads(meta_path.read_text())
    meta["library_fingerprint"] = legacy
    meta_path.write_text(json.dumps(meta))
    prov_path = next(workflow_export.rglob("*_desc-HRF_provenance.json"))
    records = json.loads(prov_path.read_text())
    for block in records:
        for activity in block["scopes"]["all"]["selection_provenance"]["activities"]:
            activity["library_fingerprint"] = legacy
    prov_path.write_text(json.dumps(records))
    monkeypatch.setattr(
        session_api(), "fit_session", lambda *a, **k: pytest.fail("should import")
    )
    result = session_api().estimate_sessions(
        root, prep, tmp_path / "output", library=library,
        sessions=["ses-nsd10"], reuse_roots=[workflow_export],
    )
    assert result[0].reused_from is not None
```

- [ ] **Step 2: Run to verify failure**

Run: `MPLBACKEND=Agg uv run pytest examples/bids_workflow/test_session_hrf.py -q -W error -k legacy_fingerprints_are_reused`
Expected: FAIL with `Failed: should import` (the export is treated as incompatible and refitted).

- [ ] **Step 3: Commit the test**

```bash
git add examples/bids_workflow/test_session_hrf.py
git commit -m "test: reuse session HRF exports with curve tolerance and legacy fingerprints"
```

- [ ] **Step 4: Implement** per Interfaces. `_same_library` returns `None` on a fingerprint or tolerance failure. In `_compatible_export`, `saved["library_fingerprint"] in accepted` and `all(saved[k] == expected[k] for k in METADATA_KEYS if k != "library_fingerprint")`. Reorder `_import_from`: `accepted = _same_library(...)`; `if accepted is None: return None`; then `_compatible_export(..., accepted)`; pass `accepted` to `_matching_provenance`.

- [ ] **Step 5: Run the session tests**

Run: `MPLBACKEND=Agg uv run pytest examples/bids_workflow/test_session_hrf.py -q -W error`
Expected: all pass, including the existing damaged/partial/mismatch refits.

- [ ] **Step 6: Run integration and commit**

Run: `MPLBACKEND=Agg uv run pytest -m integration -q -W error`
Expected: all pass.

```bash
git add examples/bids_workflow/session_hrf_import.py
git commit -m "feat: reuse session HRF exports with curve tolerance and legacy fingerprints"
```
