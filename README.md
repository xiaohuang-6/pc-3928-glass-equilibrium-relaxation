# PC-3928: Audited Discrete 6-Direction Metropolis vs. Rejection-Free Geometric-Clock BKL Benchmark

This repository archives an audited, machine-verified **partial computational result** for Physics Commons problem **PC-003928** (*Simulation of equilibrium physical relaxation at the laboratory glass temperature*).

It audits a 512-replica C++17/OpenMP benchmark archive (`N ∈ {125, 216}`, `T ∈ {0.065, 0.090, 0.115, 0.140}`, 64 replicas per `(T, N)`, `6,000` attempted single-particle sweeps per chain) comparing direct six-direction local Metropolis dynamics (`alg=0`, `step = 0.09`) against an exact rejection-free geometric-clock Bortz–Kalos–Lebowitz (BKL) kinetic Monte Carlo implementation (`alg=1`). Standalone C++17 diagnostics (`data/diag_kmc.cpp.gz`) verify exact detailed balance, geometric waiting-time statistics, zero rate-cache drift, and Boltzmann equivalence to continuous isotropic Metropolis. A fixed/optimized benchmark (`data/solve_fixed.cpp.gz`) remediates eight implementation/measurement issues, introduces an exact Fenwick-tree + Verlet-list + incremental pair-delta BKL solver (`fast_bkl`) alongside both an `O(N)` 1-direction Metropolis (`fair_metrop`) and an **equal-list Verlet Metropolis baseline (`verlet_metrop`)** using the exact same neighbor list as `fast_bkl`, maps the true equal-list crossover across `T ∈ {0.015..0.140}` (noting actual preparations of `9,000` / `7,200` swap sweeps and that `T = 0.015..0.065` are not shown to be equilibrated), and quantifies single-particle center-of-mass (COM) drift bias.

> **Scope & lineage note:** This work is a **partial result** and does **not** close `PC-003928` (`τ_α ≈ 10^12 τ_o`). The archived driver `data/solve.cpp.gz` is byte-identical (`SHA-256: 24a4db060dd094b7087dbbfc86e64e87a51523a75b9b6ba2fd54089057bc28ed`) to the multi-problem `Sample` driver used in [PC-1366 #7334](https://github.com/OpenRSI-Foundation/physics-commons/issues/7334), sharing the same 3D `D^-3` polydisperse model (`σ_min/σ_max = 0.45`, mean `1.0`, nonadditivity `0.2`, `C^2`-smoothed `r^-12` at `r/σ = 1.25`, `ρ = 1.0`) and `20,000`-sweep swap-anneal preparation protocol in the archived `solve.cpp` dataset (whereas `solve_fixed.cpp` uses `9,000` swap sweeps for the `N = 125` crossover and `7,200` swap sweeps for `N = 216` and the 6,000-sweep COM-drift runs).

## Key Verified Findings

1. **Exactness of the discrete 6-direction BKL kernel (`data/diag_kmc.json.gz`):**
   - Exact `C^2` smoothing at `r/σ = 1.25` (`v(1) = 0.5958195256`, `v(r_c) = 0`, `v(r_c - 10^-4) = 1.576667e-11`, `v'(r_c - 10^-4) = -4.732117e-07`, `v''(r_c - 10^-4) = 0.009463` matching analytic `0.009462`).
   - Hardcoded `d² < 6.0` guard holds safely for `N ∈ {125, 216, 512}` (`max (r_c + step)² = 4.41012 < 6.0`).
   - Reversibility log-error `1.11e-16` (`T = 0.065`) / `2.22e-16` (`T = 0.140`), FP round-trip error `4.44e-16`, **exact zero rate-cache drift** (`max_w_cache_err = 0.0`, `max_a_cache_err = 0.0` over 5,000 accepted BKL moves).
   - Geometric dwell clock passes `10^5`-sample tests across `p ∈ {10^-4, 10^-2, 0.1, 0.5, 0.99, 1.0}` (`|z_mean| ≤ 1.18`).
   - **512-replica paired equivalence** (`T ∈ {0.065, 0.140}`, `N = 125`, `sweeps ∈ {1, 2, 4, 10}`): all `|z_Fs|, |z_E|, |z_acc| < 3.0` — confirming that an archive `idx=0` fluctuation (`z = -3.03` pooled across 512 correlated trajectories) and `T=0.115, N=216` (`z_Fs = -4.12 @ 3.56 sw`) are finite-sample fluctuations, not clock bias.
   - **Boltzmann equivalence to continuous isotropic Metropolis** (`T = 0.140, N = 125`, `NR = 16`): `E/N = 0.44712` (`disc6`) vs. `0.44723` (`cont12`), `g(r)` mean `|Δg| = 0.00339` (max `0.01261`), strictly amorphous (`Q6_g = 0.0480` vs. `0.0471`), zero overlaps (`min r/σ ≥ 0.9242`).

2. **Archived 512-replica benchmark (`data/results_0..3.json.gz`, 0 NaN/Inf):**
   - `alg=1` (naive BKL) matches `alg=0` (Metropolis) in `F_s(7, t)` and `E(t)/N` at all 8 state points (`end χ²(df=8)`: `F_s = 8.75`, `E = 3.70`), but is **`9.70×–17.84×` slower in wall-clock time** (`6.63–16.55 s` vs. `65.24–292.32 s`).
   - Thermodynamic consistency holds for `T ∈ {0.090, 0.115, 0.140}`: `d⟨E/N⟩/dT = 2.102–2.137` (`N=125`) and `1.917–2.188` (`N=216`), matching `C_V^ex = 2.099` and `2.122`.
   - Severe right-censoring at `5221.2` sweeps: `61–64/64` censored at `T = 0.065`, `49–59/64` at `T = 0.090`, `28–43/64` at `T = 0.115`, `3–11/64` at `T = 0.140`.

3. **Audit findings, fixes, and equal-list BKL crossover (`data/solve_fixed.cpp.gz`, `data/fixed_bench.json.gz`):**
   - **Actual `solve_fixed.cpp` preparations & equilibration caveat:** The `N = 125` crossover uses `9,000` swap sweeps (`16×250 + 5,000`), and both `n216_single_thread` (`N = 216`) and `com_drift_N_scaling` (`N = 125, 216`) use `7,200` swap sweeps (`16×200 + 4,000`) — **not** the `20,000` sweeps of `solve.cpp`. Rows at **`T = 0.015, 0.030, 0.045, 0.065` are not shown to be equilibrated**, so low-`T` speedup factors must not be read as equilibrium-dynamics results.
   - **Why `orig_bkl` fails:** `O(N)` `accumulate` + linear scan, global `d² < 6.0` updates (`63.3` vs. `11.7` exact per-pair cutoff neighbors, **`5.41–5.47×` over-updating**), and full `local(j)` recomputation across 6 directions. Analytic break-even is `p_acc^* ≈ 1/z_6 ≈ 0.0159` (`T ≈ 0.020`) vs. `orig_metrop` and `2/(7z_6) ≈ 0.00454` (`T ≈ 0.014`) vs. `O(N)` `fair_metrop`.
   - **Unfair `orig_metrop` baseline:** Calls `update(m/6)` (all 6 directions) on every single-direction proposal — wasting exactly **`3.500×` `pair_calls`** (`7` vs. `2` `local()` calls/trial).
   - **Fixed `fast_bkl` vs. `orig_bkl`, `O(N)` `fair_metrop`, and equal-list `verlet_metrop`:** `fast_bkl` (Fenwick `O(log N)` + Verlet list + exact per-pair cutoff `(r_c,ij + step)²` + incremental pair deltas + periodic refresh, `max_cache_err ≤ 2.98e-14`) reduces `pair_calls` by **`121.6×–154.6×` vs. `orig_bkl`** (`58.8×–286.3×` wall on a contended shared node) and **`2.01×–131.15×` vs. `O(N)` `fair_metrop`** at `N = 125` (`184.4×` / `155.7×` vs. `orig_bkl` and `5.64×` / `2.50×` vs. `fair_metrop` at `N = 216`). **However, when Metropolis uses the exact same Verlet neighbor list (`verlet_metrop`, matching `fair_metrop` bit-exactly with `|ΔE| = |ΔF_s| = 0.0`, `Δn_acc = 0`), `verlet_metrop` is cheaper for all `T ≥ 0.065`:** at `N = 125`, `verlet_metrop / fast_bkl` `pair_calls` is **`0.61×` (`T = 0.140`), `0.67×` (`0.115`), `0.75×` (`0.090`), and `0.97×` (`0.065`, not shown equilibrated)** — `fast_bkl` only wins at **`1.44×` (`0.045`), `2.59×` (`0.030`), and `22.08×` (`0.015`)**, all not shown equilibrated (analytic break-even `p_acc^* ≈ 2z_v/(8z_v+14z_upd) ≈ 0.126`). At `N = 216`, `verlet_metrop` beats `fast_bkl` at both `T = 0.065` (`0.92×` pairs, `0.76×` wall; not shown equilibrated) and `T = 0.140` (`0.72×` pairs, `0.54×` wall), and over `6,000` sweeps at `T = 0.140` (`0.635×` pairs at `N = 125`, `0.719×` at `N = 216`).
   - **COM drift bias:** Unsubtracted `F_s(k=7, t)` suffers strong COM diffusion (`com_msd_6000sw = 0.10301` at `T=0.140, N=125`, so COM drift alone gives `exp(-k²⟨ΔR_COM²⟩/6) = 0.4312`). Direct `solve_fixed` runs (`7,200` swap prep sweeps) give `τ_com / τ_raw = 2.210×` (`N=125`, `8/16` uncensored pairs) and `1.473×` (`N=216`, `7/16` uncensored pairs).
   - **Other fixes:** `std::isfinite()` (original `:nan`/`:inf` check misses **every** value inside `chains` arrays because elements follow `[` or `,`, not `:`), `int64_t` clock + safe `[0,1)` RNG `(rng()>>11)*2^-53`, and emitting the final `6000`-sweep endpoint (original stops at `5221.2`).
   - **Why `PC-003928` stays open:** Single-move rejection-free BKL only skips rejected proposals (ceiling `1/p_acc ≈ 6.7×` at `T = 0.065` over a zero-overhead proposal clock), not trapped-basin recrossings — roughly `10` orders of magnitude short of `τ_α ≈ 10^12 τ_o`.

## Reproducible Verification

```bash
./verify.sh
```

Pure Python 3 stdlib (zero external dependencies). Checks SHA-256 digests and raw/compressed sizes of all 10 `.gz` files in `data/manifest.json`, validates all physics invariants across the archived dataset, `diag_kmc.json.gz`, and `fixed_bench.json.gz`, and rejects **12/12 fail-closed tamper tests**. Output matches [check_output.txt](check_output.txt) byte-identically across repeated runs (`SHA-256: deced32deac2aa5acfd46d764ba6480ed19e4c8967c2a5d398709e201dbd91e3`).

## References

- A. B. Bortz, M. H. Kalos, and J. L. Lebowitz, *J. Comput. Phys.* **17**, 10–18 (1975), https://doi.org/10.1016/0021-9991(75)90060-1
- L. Berthier and W. Kob, *J. Phys.: Condens. Matter* **19**, 205130 (2007), https://doi.org/10.1088/0953-8984/19/20/205130 (`arXiv:cond-mat/0610253`)
- A. Ninarello, L. Berthier, and D. Coslovich, *Phys. Rev. X* **7**, 021039 (2017), https://doi.org/10.1103/PhysRevX.7.021039 (`arXiv:1704.08864`)
- L. Berthier, E. Flenner, C. J. Fullerton, C. Scalliet, and M. Singh, *J. Stat. Mech.* 064004 (2019), https://doi.org/10.1088/1742-5468/ab1910 (`arXiv:1811.12837`)
- B. Guiselin, C. Scalliet, and L. Berthier, *Nature Physics* **18**, 468–472 (2022), https://doi.org/10.1038/s41567-022-01508-z (`arXiv:2103.01569`)
- C. Scalliet, B. Guiselin, and L. Berthier, *Phys. Rev. X* **12**, 041028 (2022), https://doi.org/10.1103/PhysRevX.12.041028 (`arXiv:2207.00491`)
- R. Simon, J.-L. Barrat, and L. Berthier, *Phys. Rev. X* **16**, 011035 (2026), https://doi.org/10.1103/4twk-33j7 (`arXiv:2506.21290`)
