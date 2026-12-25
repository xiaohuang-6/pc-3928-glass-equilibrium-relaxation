# Technical Report — PC-3928: Discrete 6-Direction Metropolis vs. Rejection-Free Geometric-Clock BKL

## 1. Problem Statement & Shared Lineage

**PC-003928** (*Simulation of equilibrium physical relaxation at the laboratory glass temperature*, posed in Scalliet, Guiselin, and Berthier, *Phys. Rev. X* **12**, 041028 (2022), `arXiv:2207.00491`; restated as open in Simon, Barrat, and Berthier, *Phys. Rev. X* **16**, 011035 (2026), `arXiv:2506.21290`, Sec. IV.1) asks for an accelerated simulation scheme that starts from equilibrium at the laboratory glass temperature $T_g$ and propagates the chosen physical dynamics through $\tau_\alpha \approx 10^{12} \tau_o$ ($\sim 100\text{ s}$ for $\tau_o \sim 10^{-10}\text{ s}$), far beyond the cited $\sim 3 \times 10^8 \tau_o$ ($\sim 30\text{ ms}$) benchmark, reproducing the physical clock, intermediate scattering function, and spatial correlations of relaxation with controlled errors.

**Shared lineage disclosure:** The archived solver `data/solve.cpp.gz` (`SHA-256: 24a4db060dd094b7087dbbfc86e64e87a51523a75b9b6ba2fd54089057bc28ed`) is byte-identical to the multi-problem C++17/OpenMP `Sample` driver archived in [PC-1366 #7334](https://github.com/OpenRSI-Foundation/physics-commons/issues/7334). Both study the 3D continuous $D^{-3}$ polydisperse soft-sphere glass former of Ninarello, Berthier, and Coslovich (2017) with:
- diameters $a_i \propto [1 - (i + 0.5)/N \cdot (1 - 0.45^2)]^{-1/2}$, rescaled to $\langle a \rangle = 1$ ($\delta \approx 0.2293$);
- nonadditive mixing $\sigma_{ij} = \frac{1}{2}(a_i + a_j)(1 - 0.2 |a_i - a_j|)$ at number density $\rho = 1.0$;
- $C^2$-smoothed inverse-12th-power pair potential in squared distance $r = |\mathbf{r}_{ij}|^2/\sigma_{ij}^2$ with cutoff $c = 1.25^2 = 1.5625$:
  $$v(r) = r^{-6} - c^{-6}\left(28 - 48 \frac{r}{c} + 21 \frac{r^2}{c^2}\right), \qquad r < c;$$
- swap-anneal preparation in the archived `solve.cpp` 512-replica dataset: 16 geometric cooling steps from $T = 0.5$ to target $T$ ($500$ sweeps/step, $p_{\mathrm{swap}} = 0.25$, cubic step $0.12$), followed by $12{,}000$ swap-MC sweeps at target $T$ ($20{,}000$ sweeps total). *(The fixed benchmark `solve_fixed.cpp` uses shorter preparations: $16 \times 250 + 5{,}000 = 9{,}000$ swap sweeps for the $N=125$ crossover, and $16 \times 200 + 4{,}000 = 7{,}200$ swap sweeps for the $N=216$ benchmark and for both $N \in \{125, 216\}$ 6,000-sweep COM-drift runs; see Sec. 5. In `diag_kmc.cpp`, `rate_cache_and_db`, `structure_checks`, and `pacc_spectrum` use $20{,}000$, `eq_disc_vs_cont_T0140_N125` uses $7{,}200$, and `paired_equiv_test` uses $16 \times 150 + 2{,}000 = 4{,}400$.)*

This submission audits the `pc==3928` branch (lines 170–203 of `solve.cpp`), which benchmarks a discrete 6-direction local Metropolis walk ($\pm s \hat{\mathbf{e}}_\alpha$, $s = 0.09$, $\alpha \in \{x,y,z\}$) against a rejection-free Bortz–Kalos–Lebowitz (BKL) geometric-clock implementation (`alg=1`) over `attempts = 6000 * N` proposed single-particle moves. It is strictly a **partial result** and does **not** achieve $\tau_\alpha \approx 10^{12}\tau_o$.

## 2. Line-by-Line Audit of `solve.cpp`

| Location | Finding | Severity | Fix in `solve_fixed.cpp` |
|---|---|---|---|
| Line 27 | `s.find(":nan") \|\| s.find(":inf")` misses `:-nan`, `:-inf`, and **every observable in `chains`** (`[[t,fs,E,wall]]` elements follow `[` or `,`, never `:`). | High | `std::isfinite()` guard on every emitted observable. |
| Lines 174, 191 | `int clock` can overflow if `dt` hits `min(1e9, ...)` near large `attempts`; `generate_canonical<double,53>` can round up to `1.0` in libstdc++, making `log(1-un()) = -inf`. | Medium | `int64_t clock` + `u = (rng() >> 11) * 0x1.0p-53` strictly in `[0, 1)`. |
| Line 196 | `checkpoint` advances via `+= max(1, checkpoint/5)` from `N`, stopping at $1.2^{47} = 5221.2$ sweeps; `while(clock < attempts)` omits the `6000`-sweep endpoint. | Low | Emit exact endpoint at `clock = attempts`. |
| Line 194 | `alg=0` (`orig_metrop`) calls `update(m/6)`, evaluating **all 6 directions** (`1 + 6 = 7` `local()` calls) just to test 1 proposal, inflating baseline cost by exactly **`3.500×`** (`7/2`). | High | Fair 1-direction `fair_metrop` (`2` `O(N)` `local()` calls/trial) and equal-list `verlet_metrop` (exact same Verlet neighbor list as `fast_bkl`). |
| Lines 189, 192, 199 | `alg=1` (`orig_bkl`) recomputes total rate $a$ via `std::accumulate` ($O(6N)$), selects via linear scan ($O(6N)$), refreshes all `j` with $d^2 < 6.0$ (`63.3` neighbors vs. `11.7` exact per-pair cutoff neighbors, **`5.41–5.47×` over-updating**), and calls full $O(N)$ `local(j)` across 6 directions. | High | `fast_bkl`: Fenwick tree ($O(\log 6N)$), Verlet neighbor list, exact per-pair cutoff $(1.25\sigma_{ij}+s)^2$, incremental pair-energy deltas, periodic full refresh every `2048` accepted moves. |
| Line 196 | `fs(ref, 7)` lacks center-of-mass (COM) drift subtraction; single-particle moves induce diffusive COM motion that artificially accelerates decay of raw $F_s(k,t)$ at finite $N$. | High | Track `fs_com(ref, 7)` alongside `fs_raw(ref, 7)`. |
| Lines 102–106 | Shared $20{,}000$-sweep swap-anneal prep is **not equilibrated at $T = 0.065$** (demonstrated in PC-1366 #7334 extended runs: $E_{20k}\to E_{68k}: 0.29964 \to 0.28603$ at $N=125$; $E_{20k}\to E_{100k}: 0.28516 \to 0.27823$ at $N=216$). Swap-free local chains at $T = 0.065$ remain frozen (`61–64/64` censored). | High | Documented explicitly; local dynamics cannot detect this prep bias because $E_{Q4}-E_{\mathrm{ref}}$ is flat. |
| Lines 66–70 | Unused `Sample::peak()` truncates Debye sums at $r < L/2$, shifting $k = 6.50$ ($N=125$) vs. $7.25$ ($N=216$). | Low | Verified via reciprocal-lattice $S(q)$ (`6.875–7.125`); hardcoded `k = 7.0` in `fs(ref, 7)` is accurate. |

**Note on `d² < 6.0` safety:** Across $N \in \{125, 216, 512\}$, $\sigma_{\max} = 1.5986, 1.6038, 1.6080$, so $(r_{c,\max} + s)^2 = 4.3607, 4.3881, 4.4101 < 6.0$. Thus `pair()` and `update(j)` never miss an interacting pair.

## 3. Exactness Verification (`data/diag_kmc.json.gz`)

- **$C^2$ potential continuity:** At $r_c - 10^{-4}$, measured $(v, v', v'') = (1.576667\times 10^{-11}, -4.732117\times 10^{-7}, 0.0094628)$, matching analytic $(1.576642\times 10^{-11}, -4.730293\times 10^{-7}, 0.0094621)$ and $v'''(r_c)(-10^{-4}) = 0.0094576$ ($v(r_c) = v'(r_c) = v''(r_c) = 0$).
- **Detailed balance & rate cache (5,000 accepted BKL moves, $N=125$):**
  - $T = 0.065$: `max_db_log_err = 1.11e-16`, `max_roundtrip_err = 4.44e-16`, `max_w_cache_err = 0.0`, `max_a_cache_err = 0.0`, `min_rs = 0.9779`, `max_local_E = 2.108`.
  - $T = 0.140$: `max_db_log_err = 2.22e-16`, `max_roundtrip_err = 4.44e-16`, `max_w_cache_err = 0.0`, `max_a_cache_err = 0.0`, `min_rs = 0.9602`, `max_local_E = 3.023`.
- **Geometric waiting-time distribution ($10^5$ samples each):** For $p \in \{10^{-4}, 10^{-2}, 0.1, 0.5, 0.99, 1.0\}$, empirical means match $1/p$ with $|z_{\mathrm{mean}}| \le 1.18$ (`p=1.0` exact deterministic `mean=1, var=0`).
- **512-replica paired equivalence (`alg=0` vs. `alg=1`, $N=125$, `sweeps ∈ {1, 2, 4, 10}`):**
  - $T = 0.065$: `z_Fs` in $[-0.08, +1.83]$, `z_E` in $[-0.93, +0.85]$, `z_acc` in $[-1.27, -0.19]$.
  - $T = 0.140$: `z_Fs` in $[+0.55, +1.15]$, `z_E` in $[+0.02, +1.83]$, `z_acc` in $[-2.46, -0.18]$.
  - This confirms that the archive's `idx=0` pooled `z(alg1-alg0) = -3.03` and `T=0.115, N=216` `z_Fs = -4.12 @ 3.56 sw` (correlated across neighboring checkpoints in a cumulative trajectory) were finite-sample fluctuations, not a kernel defect.
- **Boltzmann equivalence to continuous isotropic Metropolis ($T = 0.140, N = 125, \mathrm{NR}=16$):**
  - `disc6` ($s=0.09$): `E/N = 0.44712`, `Cv_ex = 1.586`, `Q6_g = 0.0480`, `q6_l = 0.3532`, `min_rs = 0.9242`.
  - `cont12` (cube $0.12$): `E/N = 0.44723`, `Cv_ex = 1.487`, `Q6_g = 0.0471`, `q6_l = 0.3525`, `min_rs = 0.9259`.
  - Pair correlation difference: mean $|\Delta g(r)| = 0.00339$, max $0.01261$.
- **Structure & `peak()` bias:** `structure_checks` confirm amorphous packing (`Q6_g = 0.0434, 0.0348, 0.0309`) and zero overlaps (`min_rs = 1.0077, 0.9923, 0.9483`). Truncated `peak()` returns `6.50` ($N=125$) vs. `7.25` ($N=216$), while true reciprocal-lattice $S(q)$ peaks at `7.125` across all three (`6.875` in the 16-replica $T=0.140, N=125$ ensemble).

## 4. Archived 512-Replica Results (`data/results_0..3.json.gz`)

Dedicated-node timings (64 replicas per $(T, N)$, `5221.2` sweeps recorded, `0` NaN/Inf):

| $T$ | $N$ | $\langle E_{\mathrm{ref}}/N\rangle \pm \mathrm{SE}$ | $C_V^{\mathrm{ex}}$ | $F_s^{(0)}, F_s^{(1)}$ (end) | Censored | $z(F_s)$ | $z(E)$ | Wall `alg0` / `alg1` (s) | `alg1/alg0` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.065 | 125 | $0.28784 \pm 0.00116$ | 2.553 | 0.7158, 0.6744 | 64, 61 / 64 | −2.18 | +0.11 | 6.63, 65.24 | **9.84×** |
| 0.065 | 216 | $0.28752 \pm 0.00084$ | 2.316 | 0.7532, 0.7479 | 64, 64 / 64 | −0.37 | −0.74 | 15.80, 153.28 | **9.70×** |
| 0.090 | 125 | $0.34129 \pm 0.00149$ | 2.190 | 0.4953, 0.5322 | 49, 53 / 64 | +1.23 | +0.78 | 6.76, 89.62 | **13.26×** |
| 0.090 | 216 | $0.34218 \pm 0.00123$ | 2.577 | 0.5939, 0.6009 | 58, 59 / 64 | +0.34 | −0.30 | 16.08, 210.66 | **13.10×** |
| 0.115 | 125 | $0.39384 \pm 0.00180$ | 1.958 | 0.3746, 0.3344 | 32, 28 / 64 | −1.36 | +1.09 | 6.94, 108.77 | **15.67×** |
| 0.115 | 216 | $0.39688 \pm 0.00146$ | 2.230 | 0.4244, 0.4176 | 43, 40 / 64 | −0.31 | −0.07 | 16.30, 254.55 | **15.62×** |
| 0.140 | 125 | $0.44725 \pm 0.00229$ | 2.150 | 0.2236, 0.2142 | 9, 3 / 64 | −0.46 | +0.38 | 6.97, 124.37 | **17.84×** |
| 0.140 | 216 | $0.44480 \pm 0.00149$ | 1.559 | 0.2608, 0.2557 | 8, 11 / 64 | −0.30 | −1.05 | 16.55, 292.32 | **17.67×** |

End-point $\chi^2(\mathrm{df}=8)$: `Fs = 8.75`, `E = 3.70` (full consistency between `alg=0` and `alg=1`). Thermodynamic check across $T \in [0.090, 0.140]$: $d\langle E/N\rangle/dT = 2.102, 2.137$ vs. $\overline{C_V^{\mathrm{ex}}} = 2.099$ ($N=125$); $2.188, 1.917$ vs. $2.122$ ($N=216$). Note that $T=0.065$ shows flat $E_{Q4}-E_{\mathrm{ref}}$ ($|z| \le 0.58$) solely because local dynamics is arrested without swaps, not because the $20\text{k}$-sweep prep is equilibrated.

## 5. Fixed Benchmark & Equal-List BKL Crossover (`data/fixed_bench.json.gz`)

**Preparation actually used in `solve_fixed.cpp`:** Although `Sample::anneal_prep` has default arguments `(500, 12000)` ($20{,}000$ sweeps), it is never called with defaults:
- `crossover` ($N=125$, `500` sweeps, $T \in \{0.015\text{–}0.140\}$): `anneal_prep(T, 250, 5000)` = **$9{,}000$ swap sweeps** ($16\times 250 + 5{,}000$).
- `n216_single_thread` ($N=216$, `250` sweeps, $T \in \{0.065, 0.140\}$): `anneal_prep(T, 200, 4000)` = **$7{,}200$ swap sweeps** ($16\times 200 + 4{,}000$).
- `com_drift_N_scaling` ($N \in \{125, 216\}$, `6,000` sweeps, $T = 0.140$, `NR=16`): `anneal_prep(T, 200, 4000)` = **$7{,}200$ swap sweeps** ($16\times 200 + 4{,}000$).

**Equilibration caveat:** Rows at **$T = 0.015, 0.030, 0.045, 0.065$ are NOT shown to be equilibrated** (even $20{,}000$ swap sweeps in the archived dataset fails to equilibrate $T = 0.065$). Thus the large low-$T$ `fast_bkl` factors at $T = 0.015\text{–}0.045$ must **not** be read as results for equilibrium dynamics. Only $T \in \{0.090, 0.115, 0.140\}$ lie in the archived equilibrium-checked temperature range (and `solve_fixed.cpp` used shorter $9{,}000$- / $7{,}200$-sweep preparations there, though $E_{\mathrm{ref}}$ agrees with the archive within $\sim 2\,\mathrm{SE}$).

**Equal-list baseline (`verlet_metrop`):** In revision 1, `solve_fixed.cpp` adds `verlet_metrop` (`alg=4`), a 1-direction Metropolis kernel using the **exact same Verlet neighbor list** as `fast_bkl` (`skin = 0.25`, `r_list_pad = 2*skin + 0.09 = 0.59`, rebuild when $|\mathbf{x}_i - \mathbf{x}_{\mathrm{ref},i}| > \mathrm{skin} - 0.09 = 0.16$, identical `pair_calls` accounting of $N(N-1)/2$ per rebuild). Paired with the same RNG seed as `fair_metrop`, `verlet_metrop` reproduces `fair_metrop` **bit-exactly** across every benchmark point (`|ΔE_end| = 0.0`, `|ΔF_s| = 0.0`, `Δn_acc = 0`).

Single-thread back-to-back comparison at $N=125$, `500` sweeps (`9,000` swap-MC prep sweeps; exact hardware-independent `pair_calls` shown as primary alongside shared-node `wall_s`):

| $T$ | Equil.? | $E_{\mathrm{ref}}/N$ | $p_{\mathrm{acc}}$ | `orig_bkl` (pairs / wall) | `fair_metrop` $O(N)$ (pairs / wall) | `verlet_metrop` (pairs / wall) | `fast_bkl` (pairs / wall) | `ob/fb` (pairs / wall) | `vm/fb` (pairs / wall) | Winner (equal list) | `max_err` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0.015 | **not shown** | 0.1936 | 0.0062 | 18.23M / 0.6792 s | 15.50M / 0.4154 s | 2.61M / 0.1104 s | **0.12M / 0.0024 s** | 154.3× / 286.3× | **22.08× / 46.53×** | `fast_bkl` (non-equil.) | 0.00 |
| 0.030 | **not shown** | 0.2394 | 0.0481 | 164.45M / 5.6983 s | 15.50M / 0.5069 s | 2.76M / 0.1166 s | **1.06M / 0.0877 s** | 154.6× / 65.0× | **2.59× / 1.33×** | `fast_bkl` (non-equil.) | 2.22e−15 |
| 0.045 | **not shown** | 0.2520 | 0.0925 | 318.15M / 14.2899 s | 15.50M / 0.6953 s | 3.02M / 0.2152 s | **2.09M / 0.2003 s** | 152.1× / 71.4× | **1.44× / 1.07×** | `fast_bkl` (non-equil.) | 6.33e−15 |
| 0.065 | **not shown** | 0.3081 | 0.1440 | 507.58M / 44.0977 s | 15.50M / 1.3018 s | **3.51M / 0.5848 s** | 3.61M / 0.6102 s | 140.4× / 72.3× | **0.97× / 0.96×** | **`verlet_metrop`** | 7.11e−15 |
| 0.090 | archive $T$ (`9k` prep) | 0.3406 | 0.1996 | 679.08M / 32.2002 s | 15.50M / 0.5276 s | **4.04M / 0.2054 s** | 5.39M / 0.3716 s | 125.9× / 86.6× | **0.75× / 0.55×** | **`verlet_metrop`** | 1.33e−14 |
| 0.115 | archive $T$ (`9k` prep) | 0.3905 | 0.2391 | 833.75M / 47.0801 s | 15.50M / 0.8229 s | **4.33M / 0.4140 s** | 6.43M / 0.8013 s | 129.6× / 58.8× | **0.67× / 0.52×** | **`verlet_metrop`** | 1.02e−14 |
| 0.140 | archive $T$ (`9k` prep) | 0.4519 | 0.2720 | 938.98M / 24.4236 s | 15.50M / 0.3250 s | **4.72M / 0.2032 s** | 7.72M / 0.3629 s | 121.6× / 67.3× | **0.61× / 0.56×** | **`verlet_metrop`** | 8.55e−15 |

*(For completeness, `orig_metrop` performs exactly $54.25\text{M}$ `pair_calls` at every $T$ — $3.500\times$ `fair_metrop`'s $15.50\text{M}$ — with shared-node wall times $1.6879\text{–}4.6005\text{ s}$. Adding the Verlet list to Metropolis cuts `pair_calls` by **`3.28×–5.94×`** vs. `O(N)` `fair_metrop`.)*

At **$N = 216$ (`250` sweeps, `7,200` swap-MC prep sweeps, single-thread)**:
- $T = 0.065$ (**not shown equilibrated**): `orig_metrop` `81.27M` (`2.5722 s`), `orig_bkl` `759.85M` (`15.2650 s`), `fair_metrop` `23.22M` (`0.2467 s`), `verlet_metrop` **`3.80M` (`0.0638 s`)**, `fast_bkl` `4.12M` (`0.0834 s`) — `ob/fb = 184.4×` pairs (`183.1×` wall), **`vm/fb = 0.92×` pairs (`0.76×` wall)** (`verlet_metrop` cheaper; `fm/vm = 6.12×` pairs; `max_cache_err = 8.55e-15`).
- $T = 0.140$ (archive $T$ range, `7.2k` prep): `orig_metrop` `81.27M` (`0.8859 s`), `orig_bkl` `1444.60M` (`15.6796 s`), `fair_metrop` `23.22M` (`0.2581 s`), `verlet_metrop` **`6.65M` (`0.1033 s`)**, `fast_bkl` `9.28M` (`0.1900 s`) — `ob/fb = 155.7×` pairs (`82.5×` wall), **`vm/fb = 0.72×` pairs (`0.54×` wall)** (`verlet_metrop` cheaper; `fm/vm = 3.49×` pairs; `max_cache_err = 9.55e-15`).

**Key takeaway:** Comparing `fast_bkl` against the $O(N)$ `fair_metrop` made `fast_bkl` appear faster across all $T \in \{0.015\text{–}0.140\}$ (`2.01×–131.15×` fewer `pair_calls` at $N=125$, `2.50×–5.64×` at $N=216$). Once Metropolis receives the **exact same Verlet neighbor list** (`verlet_metrop`), **`verlet_metrop` wins across every temperature $T \ge 0.065$** — including all three archive equilibrium-range temperatures ($T = 0.090, 0.115, 0.140$) and both $N=216$ points. Note also that `fast_bkl`'s `wall_s` includes an uncounted $O(N^2)$ cache verification every `2,048` accepted moves, whereas the hardware-independent `pair_calls` ratios exclude that check (and `full_refresh()` itself adds only a few percent to `fast_bkl`'s `pair_calls`).

**Analytic break-even laws:**
1. **`orig_bkl` vs. Metropolis:** With mean $z_6 \approx 63$ particles inside $d^2 < 6.0$ and $7$ `local()` calls per updated neighbor, `orig_bkl` performs $\approx 7 z_6 p_{\mathrm{acc}}$ times more `local()` calls per proposal than a 1-`local()` step, breaking even only below $p_{\mathrm{acc}}^* \approx 1/z_6 \approx 0.0159$ ($T \approx 0.020$) vs. `orig_metrop` and $2/(7z_6) \approx 0.00454$ ($T \approx 0.014$) vs. `fair_metrop`. This matches local hardware-independent `orig_bkl / orig_metrop` `pair_calls` (`0.34×` at $T=0.015$, `3.03×` at `0.030`, `9.36×` at `0.065`, `17.31×` at `0.140`) and the dedicated archive wall-clock (`9.84×` at `0.065`, `17.84×` at `0.140`).
2. **`fast_bkl` vs. equal-list `verlet_metrop`:** Per proposal, `verlet_metrop` evaluates $2 z_{\mathrm{v}}$ pair energies ($z_{\mathrm{v}} \approx 20.9$ at $N=125$, low $T$). Per accepted move, `fast_bkl` evaluates $7 z_{\mathrm{v}}$ (recomputing particle $i$), $z_{\mathrm{v}}$ (distance scan), and $14 z_{\mathrm{upd}}$ (incremental base + 6-direction deltas for $z_{\mathrm{upd}} \approx 11.7$ cutoff neighbors), yielding $p_{\mathrm{acc}}^* \approx 2 z_{\mathrm{v}} / (8 z_{\mathrm{v}} + 14 z_{\mathrm{upd}}) \approx 41.8/331 \approx 0.126$ (slightly shifted by rebuild/refresh amortization). This matches the observed $N=125$ crossover between $T = 0.045$ ($p_{\mathrm{acc}} = 0.0925$, `vm/fb = 1.44×`) and $T = 0.065$ ($p_{\mathrm{acc}} = 0.1440$, `vm/fb = 0.97×`) — entirely inside the low-$T$ regime not shown to be equilibrated.

## 6. Center-of-Mass Drift Inflation & Relation to Literature

Because single-particle MC does not conserve momentum, $\mathbf{R}_{\mathrm{COM}}$ diffuses. At $T = 0.140, N = 125$, `disc6` produces $\langle |\Delta\mathbf{R}_{\mathrm{COM}}(6000\text{ sw})|^2 \rangle = 0.10301$ (`1.70×` larger than `cont12`'s `0.06061`, reflecting larger step variance $0.09^2 = 0.0081$ vs. $0.12^2/4 = 0.0036$). At $k = 7.0$, COM drift alone yields $\exp(-k^2 \langle \Delta R_{\mathrm{COM}}^2 \rangle / 6) = 0.4312$, nearly hitting $1/e = 0.3679$.

In `solve_fixed.cpp` (`T = 0.140`, `6000` sweeps, `NR = 16`, `7,200` swap-MC prep sweeps at both $N=125$ and $N=216$), measuring paired `(τ_raw, τ_com)` on uncensored pairs gives:
- **$N = 125$ (`8/16` uncensored pairs):** `τ_raw = 1758.2`, `τ_com = 3625.1`, mean per-replica ratio **`τ_com / τ_raw = 2.210×`** (note conditional selection bias: requiring `τ_com ≤ 6000` selects the faster half of replicas, which is why `τ_raw = 1758.2` is lower than the archive's `2363.8` on `57/64` uncensored replicas). Over `6,000` sweeps, equal-list `verlet_metrop` also beats `fast_bkl` (`57.59M` vs. `90.77M` `pair_calls`, `vm/fb = 0.635×` pairs, `0.45×` wall; `|ΔE| = |ΔF_s| = 0.0`, `Δn_acc = 0`).
- **$N = 216$ (`7/16` uncensored pairs):** `τ_raw = 3106.3`, `τ_com = 4201.1`, mean per-replica ratio **`τ_com / τ_raw = 1.473×`**. Over `6,000` sweeps, equal-list `verlet_metrop` beats `fast_bkl` (`157.85M` vs. `219.49M` `pair_calls`, `vm/fb = 0.719×` pairs, `0.62×` wall; `|ΔE| = |ΔF_s| = 0.0`, `Δn_acc = 0`).

Compared to Berthier & Kob (2007, `cond-mat/0610253`), standard local MC faithfully reproduces Newtonian relaxation shapes up to a constant time-scale prefactor and short-time vibrational suppression, making it ~10–30× faster than Brownian/stochastic dynamics—not $10^{12}\times$. Achieving equilibrium sampling near $T_g$ in Scalliet, Guiselin & Berthier (2022, `2207.00491`), Guiselin, Scalliet & Berthier (2022, `2103.01569`), and Simon, Barrat & Berthier (2026, `2506.21290`) requires either massive multi-CPU physical MD initialized from swap-MC equilibrium (reaching $\sim 3 \times 10^8\tau_o$) or genuinely nonlocal cluster/flip moves—whereas single-particle BKL (Bortz, Kalos & Lebowitz 1975) is bounded by $1/p_{\mathrm{acc}} \approx 6.7\times$ at $T = 0.065$ because rejected proposals are eliminated while basin-trapped recrossings remain.

## 7. Explicit Scope Limits & Open Caveats

1. **Non-equilibration at $T \le 0.065$ and shorter `solve_fixed.cpp` prep:** Archived `PC-3928` configs at $T = 0.065$ share the $20\text{k}$-sweep swap-MC prep known from `PC-1366` `#7334` to be non-equilibrated; local swap-free runs cannot relax away from it. In `solve_fixed.cpp`, the actual preparations are **$9{,}000$ swap sweeps** (`crossover`, $N=125$) and **$7{,}200$ swap sweeps** (`n216_single_thread` at $N=216$ and `com_drift_N_scaling` at $N \in \{125, 216\}$), and all $T \in \{0.015, 0.030, 0.045, 0.065\}$ rows are **not shown to be equilibrated**.
2. **Wall-clock vs. `pair_calls`:** Dedicated archive timings (`results_0..3.json.gz`) are contention-free; local `fixed_bench.json.gz` revision-1 timings ran on a heavily contended shared login node (and `fast_bkl`'s timed loop includes an uncounted $O(N^2)$ cache verification every `2,048` accepted moves), so exact hardware-independent `pair_calls` ratios are primary (local `orig_bkl/orig_metrop` `pair_calls` matches the dedicated archive wall-clock within `~5%`: `9.36×` vs `9.84×`, `17.31×` vs `17.84×`).
3. **Finite size & unarchived coordinates:** The archived dataset covers $N \in \{125, 216\}$ and does not store trajectories, so COM subtraction is quantified via `solve_fixed.cpp` rather than retroactively applied to the archived curves.
4. **Full `PC-003928` remains open:** Neither `orig_bkl` nor `fast_bkl` provides an algorithm capable of propagating physical equilibrium dynamics to $\tau_\alpha \approx 10^{12}\tau_o$.
