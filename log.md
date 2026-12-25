# Work Log — PC-3928

1. Verified via GitHub API that no existing `PC-3928` submission from `xiaohuang-6` exists on `OpenRSI-Foundation/physics-commons`.
2. Retrieved posed `PC-003928` problem statement (`problem.json`, Scalliet–Guiselin–Berthier PRX 2022 `2207.00491`, restated open in Simon–Barrat–Berthier PRX 2026 `2506.21290` Sec. IV.1). Confirmed `data/solve.cpp.gz` is byte-identical (`SHA-256: 24a4db060dd094b7087dbbfc86e64e87a51523a75b9b6ba2fd54089057bc28ed`) to the multi-problem `Sample` driver in `PC-1366` `#7334`.
3. Performed line-by-line audit of `solve.cpp` (`pc==3928` branch, lines 170–203) and all 4 archived shards (`512` replicas, `0` NaN/Inf, `5221.2` sweeps):
   - Found `orig_bkl` (`alg=1`) is `9.70×–17.84×` slower than `orig_metrop` (`alg=0`).
   - Found `orig_metrop` wastes exactly `3.500×` `pair_calls` by calling `update(m/6)` (all 6 directions) per single-direction proposal.
   - Found `:nan`/`:inf` substring guard misses every observable inside `chains` arrays (elements follow `[` or `,`, not `:`).
   - Found `int clock` + `generate_canonical` edge case, missing `6000`-sweep endpoint, `5.41–5.47×` neighbor over-updating from global `d² < 6.0`, COM drift inflation, shared `T=0.065` non-equilibrated prep, and unused `L/2`-truncated `peak()` bias.
   - Investigated archive short-time fluctuations (`idx=0` pooled `z_E = -3.03`, `T=0.115, N=216` `z_Fs = -4.12 @ 3.56 sw`) with a dedicated 512-replica test.
4. Built and ran `diag_kmc.cpp` (`OMP_NUM_THREADS=4`): verified `C^2` continuity, cutoff geometry (`max (r_c+s)² = 4.41012 < 6.0`), geometric clock (`|z| ≤ 1.18`), DB reversibility (`1.11e-16` / `2.22e-16`), zero BKL cache drift (`0.0`), 512-replica paired equivalence (`all |z| < 3.0`), discrete-vs-continuous Boltzmann equivalence (`|ΔE/N| = 0.00010`, `mean |Δg| = 0.00339`, `Q6_g = 0.0480` vs. `0.0471`), `peak()` shift vs. reciprocal `S(q)`, and `com_msd_6000sw = 0.10301` (`exp(-k²MSD/6) = 0.4312`).
5. Built and ran `solve_fixed.cpp` (`std::isfinite()`, `int64_t` clock, safe `[0,1)` RNG, exact `6000`-sweep endpoint, `fs_com`, `fair_metrop`, and Fenwick + Verlet + incremental-delta `fast_bkl`):
   - First run caught and fixed a stale-`sig_mat` table bug in `solve_fixed.cpp`'s `exchange()` (elevated `E_ref`).
   - Second run verified exact equilibrium `E_ref`, `max_cache_err ≤ 2.98e-14`, `fast_bkl` speedup `64.6×–107.1×` vs. `orig_bkl` and `1.14×–63.60×` vs. `fair_metrop` (`2.01×–131.15×` fewer `pair_calls`), and `τ_com / τ_raw = 2.210×` (`N=125`) / `1.473×` (`N=216`) at `T=0.140`.
6. Verified all 7 references directly from primary APIs (arXiv API: `cond-mat/0610253`, `1704.08864`, `1811.12837`, `2103.01569`, `2207.00491`, `2506.21290`; Crossref API: `10.1016/0021-9991(75)90060-1`). Rejected misattributed `arXiv:2202.07368` (astrophysics quasar paper).
7. Packaged 10 deterministic `.gz` files (`data/manifest.json`, `1,017,067` bytes gz / `2,517,934` raw), wrote pure-stdlib `verify.py` + `verify.sh` (`10/10` fail-closed tamper tests, byte-identical ×2 `check_output.txt` SHA-256 `559fe6749e854257912474ad5f3092f6d9ad74293dc5311e93625329be283f1f`), `summary.json`, `README.md`, `proof.md`, and top-level `manifest.json`.
