# Platform-stable HRF library fingerprint — design

Date: 2026-12-02. Size: small change.

## Intent

`HrfLibrary.fingerprint` currently hashes the candidate parameters together with
the raw bytes of the 0.1 s curves. The curves come from `scipy.stats.gamma.pdf`
and nilearn's `spm_hrf`, whose last bits differ between platforms (observed:
2e-16 to 2e-14 between an x86_64 Linux server and an arm64 Mac). Outputs fitted
on one machine therefore fail the library consistency check on another, even
though the parameters round-trip exactly through the saved TSV. The timing-space
sampler is also not bit-reproducible across platforms (parameters differ by up
to 2e-12 relative), so even a library rebuilt from the same seed gets a new
fingerprint elsewhere.

## Goals

- A library's identity depends only on what defines it: candidate IDs, kinds,
  and parameters rounded to 6 significant digits. Curve bytes are not hashed.
- Loaders that compare saved curves with locally rebuilt curves use a tolerance
  (`atol=1e-9`, unit-peak curves) instead of bit equality.
- Outputs written before this change remain loadable: a `legacy_fingerprint`
  helper recomputes the old hash from the saved curve bytes plus exact
  parameters, and loaders accept either value from stored metadata.
- The multisession NSD notebook loads the ten existing server-fitted sessions on
  the Mac without rewriting any files.

## Non-goals

- Making the sampler itself bit-reproducible across platforms.
- Migrating the session-HRF reliability caches (`desc-sessionHRF<id>` files).
  Their file names embed a request ID that includes the old fingerprint, so old
  caches become misses and are recomputed; results are unaffected. Flagged for
  the user; can be added later if those caches matter.
- Changing any estimate, design, or the duplicate-parameter check.

## Anti-goals

- Accepting a library whose parameters genuinely differ (beyond 6 significant
  digits) as the same library.
- Accepting saved curves that differ from the rebuilt ones by more than
  floating-point noise.

## Constraints

- Every stored fingerprint changes; the legacy path is what keeps old outputs
  usable. Tests that assert equality/inequality of fingerprints under parameter
  changes must still hold.
- Tests first, `uv run`, pytest functions with one-sentence docstrings.

## Approaches considered

1. Hash rounded parameters only, tolerance on curves, legacy acceptance.
   Chosen by the user. Fixes every check at the root and absorbs the sampler's
   cross-platform noise (6 significant digits versus 2e-12 relative noise: zero
   of 512 default candidates would straddle a rounding boundary).
2. Loosen only the multisession loader. Smaller, but leaves the session-HRF
   import and cross-session checks brittle across machines.
3. Hash the recipe (library kind, sample count, seed). Rejected: a sampler code
   change would leave the fingerprint unchanged while the content changed.

## Decisions

- `HrfLibrary.__init__`: `digest = sha256(json.dumps(identity).encode())` where
  `identity = [(c.id, c.kind, [float(f"{p:.6g}") for p in c.parameters]) ...]`.
- New module-level `legacy_fingerprint(library, curves)` in
  `boldtailor.hrf_library`: `sha256(json.dumps([(id, kind, parameters)]).encode()
  + np.ascontiguousarray(curves, dtype=float).tobytes())`.
- `examples/bids_workflow/multisession_inputs._library`: curves and times
  compared with `np.allclose(..., rtol=0, atol=1e-9)`; the metadata fingerprint
  must equal `library.fingerprint` or `legacy_fingerprint(library, saved curves)`.
- `examples/bids_workflow/session_hrf_import._same_library`: same tolerance;
  returns the set of acceptable fingerprints (new and legacy from the saved
  curves) or `None`, and `_matching_provenance` accepts a stored
  `library_fingerprint` in that set.
- `docs/api.md` (HRF library row) states the definition in one sentence;
  `examples/bids_workflow/README.md` notes that outputs from other machines load
  because identity is parameter-based with tolerance on curves.

## Left to the builder

- Where the rounding helper lives (a small private function next to
  `_parameters`).
- Exact test data for the tolerance tests (perturb saved curves by 1e-13 to
  accept, by 1e-3 to reject).
