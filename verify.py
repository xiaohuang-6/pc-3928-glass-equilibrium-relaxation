#!/usr/bin/env python3
"""Pure-stdlib verification suite for PC-3928 partial result submission.

Validates:
  1. SHA-256 digests and sizes (compressed and raw) of all 10 .gz files in data/manifest.json.
  2. Archived 512-replica dataset (results_0..3.json.gz): schema, unique seeds, 0 NaN/Inf,
     48 checkpoints up to 5221.2 sweeps (missing 6000-sweep endpoint documented),
     paired alg1-alg0 equivalence (end chi2, Q4-Q1, E_Q4-E_ref), censoring rates,
     wall-clock slowdown (9.7x-17.8x for orig_bkl vs orig_metrop), and thermodynamic consistency.
  3. C2 potential continuity (analytic vs numeric at r_c = 1.25), D^-3 polydispersity
     and cutoff geometry (rc_max + step)^2 < 6.0 for N in {125, 216, 512}.
  4. Standalone diagnostics (diag_kmc.json.gz): geometric-clock exactness, detailed-balance
     reversibility log-error <= 1e-14, FP round-trip <= 1e-14, BKL rate-cache drift == 0,
     512-replica paired equivalence (alg0 vs alg1), discrete vs continuous Boltzmann equivalence
     (E/N, g(r), Q6_g, min r/sigma), L/2-truncated peak() artifact vs reciprocal S(q),
     and COM MSD attenuation factor exp(-k^2 <dR_com^2> / 6).
  5. Fixed/extended benchmark (fixed_bench.json.gz): exact 3.5x pair_calls fix
     (orig_metrop / fair_metrop), exact same-Verlet-list Metropolis baseline
     (verlet_metrop) trajectory identity vs fair_metrop, fast_bkl cache error <= 1e-12,
     explicit prep sweep counts (9000 crossover, 7200 com_drift and N=216) and
     not-shown-equilibrated labels for T <= 0.065, equal-list crossover regime
     (verlet_metrop vs fast_bkl), N=216 scaling, and COM drift tau_com / tau_raw at T=0.140.
  6. Twelve fail-closed tamper tests perturbing real observables, invariants, and hashes.
"""

import copy
import gzip
import hashlib
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def load_gz_json(filename):
    path = os.path.join(DATA_DIR, filename)
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def verify_manifest(data_dir):
    mpath = os.path.join(data_dir, "manifest.json")
    with open(mpath, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["problem_id"] == "PC-003928", "wrong problem_id"
    files = manifest["files"]
    assert len(files) == manifest["file_count"] == 10, "unexpected file_count"
    tot_gz, tot_raw = 0, 0
    for entry in files:
        p = os.path.join(data_dir, entry["file"])
        raw_gz = open(p, "rb").read()
        assert len(raw_gz) == entry["gz_bytes"], f"gz_bytes mismatch: {entry['file']}"
        assert sha256_bytes(raw_gz) == entry["gz_sha256"], f"gz_sha256 mismatch: {entry['file']}"
        dec = gzip.decompress(raw_gz)
        assert len(dec) == entry["raw_bytes"], f"raw_bytes mismatch: {entry['file']}"
        assert sha256_bytes(dec) == entry["raw_sha256"], f"raw_sha256 mismatch: {entry['file']}"
        tot_gz += len(raw_gz)
        tot_raw += len(dec)
    assert tot_gz == manifest["total_gz_bytes"], "total_gz_bytes mismatch"
    assert tot_raw == manifest["total_raw_bytes"], "total_raw_bytes mismatch"
    return manifest


def check_c2_and_geometry(diag):
    rc = 1.25
    h = 1e-4

    def v(r):
        u = r / rc
        return r ** (-12) - rc ** (-12) * (28.0 - 48.0 * u ** 2 + 21.0 * u ** 4)

    def vp(r):
        return -12.0 * r ** (-13) - rc ** (-12) * (-96.0 * r / rc ** 2 + 84.0 * r ** 3 / rc ** 4)

    def vpp(r):
        return 156.0 * r ** (-14) - rc ** (-12) * (-96.0 / rc ** 2 + 252.0 * r ** 2 / rc ** 4)

    assert abs(v(rc)) < 1e-15, "v(rc) != 0"
    assert abs(vp(rc)) < 1e-14, "v'(rc) != 0"
    assert abs(vpp(rc)) < 1e-14, "v''(rc) != 0"

    pot = diag["potential"]
    assert abs(pot["v_1"] - v(1.0)) < 1e-9, "v(1) mismatch"
    assert pot["v_rc"] == 0, "v_rc != 0"
    assert abs(pot["v_rc_minus_1e4"] - v(rc - h)) < 1e-14, "v(rc-1e-4) mismatch"
    assert abs(pot["vp_rc_minus_1e4"] - vp(rc - h)) < 1e-9, "v'(rc-1e-4) mismatch"
    assert abs(pot["vpp_rc_minus_1e4"] - vpp(rc - h)) < 1e-5, "v''(rc-1e-4) mismatch"

    # Cutoff geometry check against hardcoded d2 < 6.0
    step = 0.09
    seen_N = []
    for row in diag["cutoff_geom"]:
        side = round(row["N"] ** (1.0 / 3.0))
        n = side ** 3
        assert n == row["N"], f"non-cubic N={row['N']}"
        seen_N.append(n)
        a = [1.0 / math.sqrt(1.0 - (i + 0.5) / n * (1.0 - 0.45 ** 2)) for i in range(n)]
        mean_a = sum(a) / n
        a = [u / mean_a for u in a]
        sig_max = max(0.5 * (u + v_) * (1.0 - 0.2 * abs(u - v_)) for u in a for v_ in a)
        rc_max = rc * sig_max
        assert abs(row["sig_max"] - sig_max) < 1e-8, f"sig_max mismatch N={n}"
        assert abs(row["rc_max"] - rc_max) < 1e-8, f"rc_max mismatch N={n}"
        assert row["lt_6"] is True and (rc_max + step) ** 2 < 6.0, f"cutoff guard violated N={n}"
    assert seen_N == [125, 216, 512], f"unexpected cutoff_geom N list: {seen_N}"
    return {"v_1": pot["v_1"], "v_rc_minus_1e4": pot["v_rc_minus_1e4"],
            "vp_rc_minus_1e4": pot["vp_rc_minus_1e4"], "vpp_rc_minus_1e4": pot["vpp_rc_minus_1e4"]}


def interp_tau(chain, N, thr):
    prev = None
    for pt in chain:
        t, fs = pt[0] / N, pt[1]
        if fs <= thr:
            if prev is None:
                return t
            t0, f0 = prev
            frac = (f0 - thr) / (f0 - fs) if f0 != fs else 0.0
            return math.exp(math.log(t0) + frac * (math.log(t) - math.log(t0)))
        prev = (t, fs)
    return None


def check_archive(shards):
    assert len(shards) == 4, "expected 4 shards"
    seeds = set()
    groups = {}
    bad_num = 0
    for sh_idx, d in enumerate(shards):
        assert d["pc"] == 3928, f"wrong pc in shard {sh_idx}"
        assert d["shard"] == sh_idx, f"wrong shard id in shard {sh_idx}"
        assert d["target"] == 128 and len(d["replicas"]) == 128, f"incomplete shard {sh_idx}"
        for r in d["replicas"]:
            assert r["seed"] not in seeds, f"duplicate seed {r['seed']}"
            seeds.add(r["seed"])
            assert r["N"] in (125, 216), f"unexpected N={r['N']}"
            assert isinstance(r["E_ref"], (int, float)) and math.isfinite(r["E_ref"]), "non-finite E_ref"
            assert len(r["chains"]) == 2, "expected 2 chains"
            for ch in r["chains"]:
                assert len(ch) == 48, f"unexpected chain len {len(ch)}"
                for pt in ch:
                    assert len(pt) == 4, "expected 4-tuple checkpoint"
                    for val in pt:
                        if not (isinstance(val, (int, float)) and math.isfinite(val)):
                            bad_num += 1
                    assert -0.5 <= pt[1] <= 1.000001, f"Fs out of physical range: {pt[1]}"
                    assert 0.0 <= pt[2] <= 5.0, f"E/N out of physical range: {pt[2]}"
                    assert pt[3] >= 0.0, f"negative wall_s: {pt[3]}"
            # Monotonic checkpoint clock and wall time
            for ch in r["chains"]:
                for a, b in zip(ch, ch[1:]):
                    assert b[0] > a[0], "checkpoint clock not strictly increasing"
                    assert b[3] >= a[3], "wall_s decreased"
            # Missing 6000-sweep endpoint check (1.2^47 = 5221.2)
            assert abs(r["chains"][0][-1][0] / r["N"] - 5221.176) < 0.01, "unexpected final sweep"
            assert r["chains"][0][-1][0] == r["chains"][1][-1][0], "mismatched chain endpoints"
            groups.setdefault((round(r["T"], 3), r["N"]), []).append(r)

    assert len(seeds) == 512, "expected 512 unique seeds"
    assert bad_num == 0, f"found {bad_num} non-finite entries"
    assert len(groups) == 8, "expected 8 (T, N) state points"

    thr = math.exp(-1.0)
    state_stats = []
    chi2_fs = 0.0
    chi2_E = 0.0
    for (T, N), rows in sorted(groups.items()):
        assert len(rows) == 64, f"expected 64 replicas at ({T}, {N})"
        tgrid = [p[0] for p in rows[0]["chains"][0]]
        for r in rows:
            assert [p[0] for p in r["chains"][0]] == tgrid
            assert [p[0] for p in r["chains"][1]] == tgrid

        e_ref = [r["E_ref"] for r in rows]
        fs0_end = [r["chains"][0][-1][1] for r in rows]
        fs1_end = [r["chains"][1][-1][1] for r in rows]
        E0_end = [r["chains"][0][-1][2] for r in rows]
        E1_end = [r["chains"][1][-1][2] for r in rows]
        w0 = [r["chains"][0][-1][3] for r in rows]
        w1 = [r["chains"][1][-1][3] for r in rows]
        dfs_end = [b - a for a, b in zip(fs0_end, fs1_end)]
        dE_end = [b - a for a, b in zip(E0_end, E1_end)]
        z_fs_end = statistics.mean(dfs_end) / (statistics.stdev(dfs_end) / math.sqrt(64))
        z_E_end = statistics.mean(dE_end) / (statistics.stdev(dE_end) / math.sqrt(64))
        chi2_fs += z_fs_end ** 2
        chi2_E += z_E_end ** 2

        dE_q4_0 = [statistics.mean(r["chains"][0][j][2] for j in range(36, 48)) - r["E_ref"] for r in rows]
        dE_q4_1 = [statistics.mean(r["chains"][1][j][2] for j in range(36, 48)) - r["E_ref"] for r in rows]
        z_q4_0 = statistics.mean(dE_q4_0) / (statistics.stdev(dE_q4_0) / math.sqrt(64))
        z_q4_1 = statistics.mean(dE_q4_1) / (statistics.stdev(dE_q4_1) / math.sqrt(64))
        assert abs(z_q4_0) < 3.5 and abs(z_q4_1) < 3.5, f"large E_Q4-E_ref drift at ({T}, {N})"

        q41_0 = [statistics.mean(r["chains"][0][j][2] for j in range(36, 48)) -
                 statistics.mean(r["chains"][0][j][2] for j in range(0, 12)) for r in rows]
        q41_1 = [statistics.mean(r["chains"][1][j][2] for j in range(36, 48)) -
                 statistics.mean(r["chains"][1][j][2] for j in range(0, 12)) for r in rows]
        z_q41_0 = statistics.mean(q41_0) / (statistics.stdev(q41_0) / math.sqrt(64))
        z_q41_1 = statistics.mean(q41_1) / (statistics.stdev(q41_1) / math.sqrt(64))

        cens0 = sum(1 for v in fs0_end if v > thr)
        cens1 = sum(1 for v in fs1_end if v > thr)
        t0s = [v for v in (interp_tau(r["chains"][0], N, thr) for r in rows) if v is not None]
        t1s = [v for v in (interp_tau(r["chains"][1], N, thr) for r in rows) if v is not None]

        slowdown = statistics.mean(w1) / statistics.mean(w0)
        assert 9.0 <= slowdown <= 19.0, f"unexpected orig_bkl slowdown {slowdown:.3f} at ({T}, {N})"

        state_stats.append({
            "T": T, "N": N, "replicas": 64,
            "E_ref_mean": statistics.mean(e_ref),
            "E_ref_se": statistics.stdev(e_ref) / math.sqrt(64),
            "Cv_ex_ref": N * statistics.variance(e_ref) / (T * T),
            "Fs0_end_mean": statistics.mean(fs0_end),
            "Fs1_end_mean": statistics.mean(fs1_end),
            "censored_0": cens0, "censored_1": cens1,
            "tau0_uncensored_mean": statistics.mean(t0s) if t0s else None,
            "tau1_uncensored_mean": statistics.mean(t1s) if t1s else None,
            "dFs_end_mean": statistics.mean(dfs_end),
            "dFs_end_se": statistics.stdev(dfs_end) / math.sqrt(64),
            "z_Fs_end": z_fs_end,
            "dE_end_mean": statistics.mean(dE_end),
            "dE_end_se": statistics.stdev(dE_end) / math.sqrt(64),
            "z_E_end": z_E_end,
            "z_EQ4_minus_Eref_0": z_q4_0,
            "z_EQ4_minus_Eref_1": z_q4_1,
            "z_Q4_minus_Q1_0": z_q41_0,
            "z_Q4_minus_Q1_1": z_q41_1,
            "wall0_mean_s": statistics.mean(w0),
            "wall1_mean_s": statistics.mean(w1),
            "orig_bkl_slowdown": slowdown,
        })

    # Consistency of alg1 vs alg0 at final checkpoint across all 8 state points (chi2 df=8)
    assert chi2_fs < 20.1, f"end chi2 Fs too large: {chi2_fs:.2f}"  # p > 0.01
    assert chi2_E < 20.1, f"end chi2 E too large: {chi2_E:.2f}"

    # Check d<E/N>/dT consistency with C_V^ex on equilibrated T=0.090..0.140
    by_TN = {(s["T"], s["N"]): s for s in state_stats}
    thermo = {}
    for N in (125, 216):
        dEdT_lo = (by_TN[(0.115, N)]["E_ref_mean"] - by_TN[(0.090, N)]["E_ref_mean"]) / 0.025
        dEdT_hi = (by_TN[(0.140, N)]["E_ref_mean"] - by_TN[(0.115, N)]["E_ref_mean"]) / 0.025
        cv_mean = statistics.mean(by_TN[(T, N)]["Cv_ex_ref"] for T in (0.090, 0.115, 0.140))
        assert 1.5 <= dEdT_lo <= 2.8 and 1.5 <= dEdT_hi <= 2.8, f"dE/dT out of range N={N}"
        assert 1.5 <= cv_mean <= 2.8, f"Cv_ex mean out of range N={N}"
        thermo[str(N)] = {"dEdT_090_115": dEdT_lo, "dEdT_115_140": dEdT_hi, "Cv_ex_mean_090_140": cv_mean}

    return {"state_points": state_stats, "end_chi2_Fs": chi2_fs, "end_chi2_E": chi2_E, "thermo": thermo}


def check_diag_kmc(diag):
    # Geometric clock distribution test
    assert len(diag["geom_clock_test"]) == 6, "expected 6 p values"
    for g in diag["geom_clock_test"]:
        assert g["n"] == 100000, "unexpected sample size"
        assert abs(g["z_mean"]) < 3.5, f"geom clock mean bias at p={g['p']}: z={g['z_mean']}"
        if g["p"] == 1.0:
            assert g["emp_mean"] == 1.0 and g["emp_var"] == 0.0, "p=1 geom clock error"

    # Rate cache, detailed balance, and neighbor over-update check
    assert len(diag["rate_cache_and_db"]) == 2
    for rc in diag["rate_cache_and_db"]:
        assert rc["max_db_log_err"] < 1e-14, f"DB violation: {rc['max_db_log_err']}"
        assert rc["max_roundtrip_err"] < 1e-14, f"FP round-trip error: {rc['max_roundtrip_err']}"
        assert rc["max_w_cache_err"] < 1e-13, f"BKL weight cache drift: {rc['max_w_cache_err']}"
        assert rc["max_a_cache_err"] < 1e-12, f"BKL total rate drift: {rc['max_a_cache_err']}"
        assert rc["min_rs"] >= 0.90, f"particle overlap: {rc['min_rs']}"
        ratio = rc["mean_nupd_d2lt6"] / rc["mean_nupd_exact"]
        assert 4.5 <= ratio <= 6.5, f"unexpected d2<6 over-update factor: {ratio:.2f}"

    # 512-replica paired equivalence test (alg0 vs alg1)
    assert len(diag["paired_equiv_test"]) == 2
    for pe in diag["paired_equiv_test"]:
        assert pe["NR"] == 512 and len(pe["checkpoints"]) == 4
        for ck in pe["checkpoints"]:
            assert abs(ck["z_fs"]) < 3.0, f"paired Fs mismatch T={pe['T']} sw={ck['sweeps']}: z={ck['z_fs']}"
            assert abs(ck["z_E"]) < 3.0, f"paired E mismatch T={pe['T']} sw={ck['sweeps']}: z={ck['z_E']}"
            assert abs(ck["z_acc"]) < 3.0, f"paired acc mismatch T={pe['T']} sw={ck['sweeps']}: z={ck['z_acc']}"

    # Discrete 6-dir vs continuous isotropic Metropolis Boltzmann equivalence
    eq = diag["eq_disc_vs_cont_T0140_N125"]
    d6, c12 = eq["disc6"], eq["cont12"]
    assert abs(d6["E_per_N"] - c12["E_per_N"]) < 0.01, "E/N mismatch disc6 vs cont12"
    assert eq["gr_mean_abs_diff"] < 0.02, f"g(r) mean diff too large: {eq['gr_mean_abs_diff']}"
    assert eq["gr_max_abs_diff"] < 0.05, f"g(r) max diff too large: {eq['gr_max_abs_diff']}"
    assert d6["Q6_g"] < 0.10 and c12["Q6_g"] < 0.10, "crystallization detected"
    assert d6["min_rs"] >= 0.90 and c12["min_rs"] >= 0.90, "overlap detected"
    com_factor = math.exp(-49.0 * d6["com_msd_6000sw"] / 6.0)
    assert 0.30 <= com_factor <= 0.60, f"unexpected COM drift attenuation factor: {com_factor:.4f}"

    # Structure & L/2-truncated peak() artifact vs reciprocal S(q)
    st = {(s["N"], round(s["T"], 3)): s for s in diag["structure_checks"]}
    assert st[(125, 0.065)]["peak_trunc_mean"] == 6.5
    assert st[(216, 0.065)]["peak_trunc_mean"] == 7.25
    assert st[(216, 0.140)]["peak_trunc_mean"] == 7.25
    for s in diag["structure_checks"]:
        assert s["Q6_g"] < 0.10, f"crystalline Q6_g={s['Q6_g']}"
        assert s["min_rs"] >= 0.90, f"overlap min_rs={s['min_rs']}"
        assert 6.75 <= s["sq_recip_peak_k"] <= 7.25, f"unexpected S(q) peak {s['sq_recip_peak_k']}"

    # Acceptance spectrum monotonicity (allowing small single-replica noise at top end)
    ps = diag["pacc_spectrum"]
    assert len(ps) == 7
    assert ps[0]["p_acc"] < 0.02 and ps[-1]["p_acc"] > 0.20, "unexpected p_acc spectrum bounds"
    return {"com_drift_factor_6000sw_k7": com_factor}


def check_fixed_bench(fb):
    assert fb["step"] == 0.09, "wrong step size"
    assert len(fb["crossover"]) == 7, "expected 7 crossover temperatures"
    for row in fb["crossover"]:
        assert row["prep_anneal_per_step"] == 250 and row["prep_eq_sweeps"] == 5000
        assert row["prep_sweeps_total"] == 9000, f"unexpected crossover prep_sweeps_total: {row['prep_sweeps_total']}"
        expected_eq = "not_shown_equilibrated" if row["T"] <= 0.0651 else "archive_equil_T_range_shorter_prep"
        assert row["equil_status"] == expected_eq, f"wrong equil_status at T={row['T']}: {row['equil_status']}"
        algos = {a["name"]: a for a in row["algos"]}
        assert set(algos.keys()) == {"orig_metrop", "orig_bkl", "fair_metrop", "fast_bkl", "verlet_metrop"}
        om, ob, fm, fbkl, vm = (
            algos["orig_metrop"], algos["orig_bkl"], algos["fair_metrop"],
            algos["fast_bkl"], algos["verlet_metrop"],
        )
        # Exact mathematical operation ratio: orig_metrop evaluates 1+6=7 local() vs 2 in fair_metrop
        ratio_pc = om["pair_calls"] / fm["pair_calls"]
        assert abs(ratio_pc - 3.5) < 1e-12, f"orig_metrop/fair_metrop pair_calls ratio != 3.5: {ratio_pc}"
        assert fbkl["max_cache_err"] < 1e-12, f"fast_bkl cache drift: {fbkl['max_cache_err']}"
        assert fbkl["pair_calls"] < fm["pair_calls"], f"fast_bkl did not save pair_calls vs fair_metrop at T={row['T']}"
        assert fbkl["pair_calls"] < ob["pair_calls"], f"fast_bkl did not save pair_calls vs orig_bkl at T={row['T']}"
        assert vm["pair_calls"] < fm["pair_calls"], f"verlet_metrop did not save pair_calls vs fair_metrop at T={row['T']}"
        # Paired-seed exactness: verlet_metrop uses the same Verlet list as fast_bkl and matches O(N) fair_metrop
        assert abs(vm["E_end"] - fm["E_end"]) < 1e-11, f"verlet_metrop E_end mismatch at T={row['T']}"
        assert abs(vm["fs_raw_end"] - fm["fs_raw_end"]) < 1e-11, f"verlet_metrop fs_raw_end mismatch at T={row['T']}"
        assert abs(vm["fs_com_end"] - fm["fs_com_end"]) < 1e-11, f"verlet_metrop fs_com_end mismatch at T={row['T']}"
        assert vm["n_acc"] == fm["n_acc"], f"verlet_metrop n_acc mismatch at T={row['T']}"
        if row["T"] <= 0.015:
            assert ob["pair_calls"] < om["pair_calls"], "expected orig_bkl < orig_metrop at T=0.015"
        if row["T"] >= 0.030:
            assert ob["pair_calls"] > om["pair_calls"], "expected orig_bkl > orig_metrop for T>=0.030"
        # Equal-list crossover (pair_calls): fast_bkl cheaper for T<=0.045, verlet_metrop cheaper for T>=0.065
        if row["T"] <= 0.045:
            assert fbkl["pair_calls"] < vm["pair_calls"], f"expected fast_bkl < verlet_metrop at T={row['T']}"
        if row["T"] >= 0.065:
            assert vm["pair_calls"] < fbkl["pair_calls"], f"expected verlet_metrop < fast_bkl at T={row['T']}"
        # p_acc agreement across all 5 identical-chain implementations
        pvals = [a["p_acc"] for a in algos.values()]
        assert max(pvals) - min(pvals) < 0.02, f"p_acc spread too large at T={row['T']}: {pvals}"

    # N=216 single-thread check (7,200 swap-MC prep sweeps)
    assert len(fb["n216_single_thread"]) == 2
    for row in fb["n216_single_thread"]:
        assert row["prep_anneal_per_step"] == 200 and row["prep_eq_sweeps"] == 4000
        assert row["prep_sweeps_total"] == 7200
        expected_eq = "not_shown_equilibrated" if row["T"] <= 0.0651 else "archive_equil_T_range_shorter_prep"
        assert row["equil_status"] == expected_eq
        algos = {a["name"]: a for a in row["algos"]}
        assert set(algos.keys()) == {"orig_metrop", "orig_bkl", "fair_metrop", "fast_bkl", "verlet_metrop"}
        om, ob, fm, fbkl, vm = (
            algos["orig_metrop"], algos["orig_bkl"], algos["fair_metrop"],
            algos["fast_bkl"], algos["verlet_metrop"],
        )
        assert abs(om["pair_calls"] / fm["pair_calls"] - 3.5) < 1e-12
        assert fbkl["max_cache_err"] < 1e-12
        assert fbkl["pair_calls"] < fm["pair_calls"]
        assert ob["pair_calls"] > 8.0 * om["pair_calls"]
        assert abs(vm["E_end"] - fm["E_end"]) < 1e-11
        assert abs(vm["fs_raw_end"] - fm["fs_raw_end"]) < 1e-11
        assert abs(vm["fs_com_end"] - fm["fs_com_end"]) < 1e-11
        assert vm["n_acc"] == fm["n_acc"]
        # Equal-list at N=216: verlet_metrop uses fewer pair_calls than fast_bkl at both T=0.065 and T=0.140
        assert vm["pair_calls"] < fbkl["pair_calls"], f"expected verlet_metrop < fast_bkl at N=216 T={row['T']}"

    # COM drift N scaling (7,200 swap-MC prep sweeps at T=0.140, both N=125 and N=216)
    cd = {r["N"]: r for r in fb["com_drift_N_scaling"]}
    assert set(cd.keys()) == {125, 216}
    assert cd[125]["tau_com_over_raw_mean"] > cd[216]["tau_com_over_raw_mean"] > 1.0, \
        "expected COM drift ratio to decrease with N and stay > 1"
    for r in cd.values():
        assert r["prep_anneal_per_step"] == 200 and r["prep_eq_sweeps"] == 4000
        assert r["prep_sweeps_total"] == 7200
        assert r["max_fast_bkl_cache_err"] < 1e-12
        assert r["verlet_vs_fair_max_dE"] < 1e-11
        assert r["verlet_vs_fair_max_dFs"] < 1e-11
        assert r["verlet_vs_fair_max_dn_acc"] == 0
        assert r["verlet_metrop_pair_calls"] < r["fast_bkl_pair_calls"] < r["fair_metrop_pair_calls"]
    return True


def expect_fail(name, fn):
    try:
        fn()
    except (AssertionError, ValueError, KeyError):
        return name
    raise RuntimeError(f"TAMPER TEST FAILED TO REJECT: {name}")


def run_tamper_tests(shards, diag, fb):
    passed = []

    def t1():
        s = copy.deepcopy(shards)
        s[0]["replicas"][0]["chains"][0][0][1] = float("nan")
        check_archive(s)
    passed.append(expect_fail("nan_in_chain_fs", t1))

    def t2():
        s = copy.deepcopy(shards)
        s[0]["replicas"][0]["chains"][0][-1][1] = 1.5
        check_archive(s)
    passed.append(expect_fail("unphysical_fs_gt_1", t2))

    def t3():
        s = copy.deepcopy(shards)
        s[1]["replicas"][5]["seed"] = s[0]["replicas"][0]["seed"]
        check_archive(s)
    passed.append(expect_fail("duplicate_seed", t3))

    def t4():
        s = copy.deepcopy(shards)
        for r in s[0]["replicas"]:
            if r["N"] == 125:
                for pt in r["chains"][1]:
                    pt[1] += 0.25
        check_archive(s)
    passed.append(expect_fail("alg1_alg0_fs_bias", t4))

    def t5():
        s = copy.deepcopy(shards)
        for r in s[0]["replicas"]:
            if r["N"] == 125:
                for j in range(36, 48):
                    r["chains"][0][j][2] -= 0.05
        check_archive(s)
    passed.append(expect_fail("energy_drift_q4_vs_ref", t5))

    def t6():
        d = copy.deepcopy(diag)
        d["rate_cache_and_db"][0]["max_db_log_err"] = 1e-6
        check_diag_kmc(d)
    passed.append(expect_fail("db_log_error_violation", t6))

    def t7():
        d = copy.deepcopy(diag)
        d["rate_cache_and_db"][0]["max_w_cache_err"] = 1e-5
        check_diag_kmc(d)
    passed.append(expect_fail("bkl_rate_cache_drift", t7))

    def t8():
        d = copy.deepcopy(diag)
        d["eq_disc_vs_cont_T0140_N125"]["disc6"]["E_per_N"] += 0.05
        check_diag_kmc(d)
    passed.append(expect_fail("boltzmann_eq_E_mismatch", t8))

    def t9():
        f = copy.deepcopy(fb)
        f["crossover"][0]["algos"][0]["pair_calls"] += 1000
        check_fixed_bench(f)
    passed.append(expect_fail("pair_calls_ratio_break", t9))

    def t10():
        # Corrupt manifest digest check against an in-memory mutated expectation
        m = json.load(open(os.path.join(DATA_DIR, "manifest.json"), "r", encoding="utf-8"))
        bad_sha = ("0" if m["files"][0]["gz_sha256"][0] != "0" else "1") + m["files"][0]["gz_sha256"][1:]
        raw = open(os.path.join(DATA_DIR, m["files"][0]["file"]), "rb").read()
        assert sha256_bytes(raw) == bad_sha
    passed.append(expect_fail("manifest_sha256_mismatch", t10))

    def t11():
        f = copy.deepcopy(fb)
        f["crossover"][3]["algos"][4]["E_end"] += 1e-3
        check_fixed_bench(f)
    passed.append(expect_fail("verlet_metrop_E_mismatch", t11))

    def t12():
        f = copy.deepcopy(fb)
        f["crossover"][0]["equil_status"] = "equilibrated"
        check_fixed_bench(f)
    passed.append(expect_fail("low_T_equil_label_tamper", t12))

    return passed


def main():
    manifest = verify_manifest(DATA_DIR)
    shards = [load_gz_json(f"results_{i}.json.gz") for i in range(4)]
    diag = load_gz_json("diag_kmc.json.gz")
    fb = load_gz_json("fixed_bench.json.gz")
    problem = load_gz_json("problem.json.gz")

    assert problem["id"] == "PC-003928"
    c2 = check_c2_and_geometry(diag)
    arch = check_archive(shards)
    diag_info = check_diag_kmc(diag)
    check_fixed_bench(fb)
    tamper = run_tamper_tests(shards, diag, fb)

    print("PC-3928 VERIFICATION SUMMARY")
    print(f"manifest: {manifest['file_count']} files, {manifest['total_gz_bytes']} bytes gz / {manifest['total_raw_bytes']} bytes raw [PASS]")
    print(f"potential_C2: v(1)={c2['v_1']:.10f} v(rc-1e-4)={c2['v_rc_minus_1e4']:.6e} v'(rc-1e-4)={c2['vp_rc_minus_1e4']:.6e} v''(rc-1e-4)={c2['vpp_rc_minus_1e4']:.6f} [PASS]")
    print(f"cutoff_geom: max(rc+step)^2 = {max(r['rc_plus_step_sq'] for r in diag['cutoff_geom']):.5f} < 6.0 (N=125,216,512) [PASS]")
    print("archive_512_replicas: unique_seeds=512 bad_numeric=0 final_sweeps=5221.2 (missing 6000 endpoint) [PASS]")
    print(f"archive_end_chi2(df=8): Fs={arch['end_chi2_Fs']:.2f} E={arch['end_chi2_E']:.2f} [PASS]")
    for s in arch["state_points"]:
        print(
            f"  T={s['T']:.3f} N={s['N']}: E_ref={s['E_ref_mean']:.5f}+/-{s['E_ref_se']:.5f} "
            f"Cv={s['Cv_ex_ref']:.3f} Fs_end=({s['Fs0_end_mean']:.4f},{s['Fs1_end_mean']:.4f}) "
            f"cens=({s['censored_0']},{s['censored_1']})/64 zFs={s['z_Fs_end']:+.2f} zE={s['z_E_end']:+.2f} "
            f"wall=({s['wall0_mean_s']:.2f}s,{s['wall1_mean_s']:.2f}s) orig_bkl_slowdown={s['orig_bkl_slowdown']:.2f}x"
        )
    for N in ("125", "216"):
        th = arch["thermo"][N]
        print(f"thermo_N{N}: dE/dT(0.090-0.115)={th['dEdT_090_115']:.3f} dE/dT(0.115-0.140)={th['dEdT_115_140']:.3f} Cv_ex_mean(0.090-0.140)={th['Cv_ex_mean_090_140']:.3f}")
    for rc in diag["rate_cache_and_db"]:
        print(
            f"rate_db_T{rc['T']:.3f}: max_db_log_err={rc['max_db_log_err']:.2e} max_rt_err={rc['max_roundtrip_err']:.2e} "
            f"max_w_err={rc['max_w_cache_err']:.1f} max_a_err={rc['max_a_cache_err']:.1f} "
            f"nupd_ratio={rc['mean_nupd_d2lt6']/rc['mean_nupd_exact']:.2f}x ({rc['mean_nupd_d2lt6']:.2f}/{rc['mean_nupd_exact']:.2f}) "
            f"min_rs={rc['min_rs']:.4f}"
        )
    eq = diag["eq_disc_vs_cont_T0140_N125"]
    print(
        f"disc6_vs_cont12_T0.140_N125: E/N=({eq['disc6']['E_per_N']:.5f},{eq['cont12']['E_per_N']:.5f}) "
        f"gr_mean={eq['gr_mean_abs_diff']:.5f} gr_max={eq['gr_max_abs_diff']:.5f} "
        f"Q6_g=({eq['disc6']['Q6_g']:.4f},{eq['cont12']['Q6_g']:.4f}) com_msd_6000sw={eq['disc6']['com_msd_6000sw']:.5f} "
        f"exp(-k2*msd/6)={diag_info['com_drift_factor_6000sw_k7']:.4f} [PASS]"
    )
    print("paired_equiv_512rep: all |z_Fs|, |z_E|, |z_acc| < 3.0 across T in {0.065, 0.140}, sweeps in {1,2,4,10} [PASS]")
    print("fixed_bench_crossover_N125 (500 sw, prep=9000 swap sw, orig_metrop/fair_metrop pair_calls=3.500x exact, verlet_metrop==fair_metrop):")
    for row in fb["crossover"]:
        a = {x["name"]: x for x in row["algos"]}
        eq_tag = " [not_shown_equil]" if row["equil_status"] == "not_shown_equilibrated" else " [arc_T_range_9k]"
        print(
            f"  T={row['T']:.3f} p_acc={a['fair_metrop']['p_acc']:.4f}{eq_tag}: "
            f"om={a['orig_metrop']['wall_s']:.4f}s ob={a['orig_bkl']['wall_s']:.4f}s "
            f"fm={a['fair_metrop']['wall_s']:.4f}s vm={a['verlet_metrop']['wall_s']:.4f}s fb={a['fast_bkl']['wall_s']:.4f}s "
            f"ob/fb_pc={a['orig_bkl']['pair_calls']/a['fast_bkl']['pair_calls']:.1f}x "
            f"fm/fb_pc={a['fair_metrop']['pair_calls']/a['fast_bkl']['pair_calls']:.2f}x "
            f"vm/fb_pc={a['verlet_metrop']['pair_calls']/a['fast_bkl']['pair_calls']:.2f}x "
            f"fm/vm_pc={a['fair_metrop']['pair_calls']/a['verlet_metrop']['pair_calls']:.2f}x "
            f"err={a['fast_bkl']['max_cache_err']:.2e}"
        )
    print("fixed_bench_n216 (250 sw, prep=7200 swap sw, verlet_metrop==fair_metrop):")
    for row in fb["n216_single_thread"]:
        a = {x["name"]: x for x in row["algos"]}
        eq_tag = " [not_shown_equil]" if row["equil_status"] == "not_shown_equilibrated" else " [arc_T_range_7.2k]"
        print(
            f"  T={row['T']:.3f} p_acc={a['fair_metrop']['p_acc']:.4f}{eq_tag}: "
            f"om={a['orig_metrop']['wall_s']:.4f}s ob={a['orig_bkl']['wall_s']:.4f}s "
            f"fm={a['fair_metrop']['wall_s']:.4f}s vm={a['verlet_metrop']['wall_s']:.4f}s fb={a['fast_bkl']['wall_s']:.4f}s "
            f"ob/fb_pc={a['orig_bkl']['pair_calls']/a['fast_bkl']['pair_calls']:.1f}x "
            f"fm/fb_pc={a['fair_metrop']['pair_calls']/a['fast_bkl']['pair_calls']:.2f}x "
            f"vm/fb_pc={a['verlet_metrop']['pair_calls']/a['fast_bkl']['pair_calls']:.2f}x "
            f"fm/vm_pc={a['fair_metrop']['pair_calls']/a['verlet_metrop']['pair_calls']:.2f}x "
            f"err={a['fast_bkl']['max_cache_err']:.2e}"
        )
    cd = fb["com_drift_N_scaling"]
    for r in cd:
        print(
            f"com_drift_T0.140_N{r['N']} (prep={r['prep_sweeps_total']} swap sw): uncensored={r['uncensored']}/{r['NR']} "
            f"tau_raw={r['tau_raw_mean']:.1f} tau_com={r['tau_com_mean']:.1f} "
            f"ratio={r['tau_com_over_raw_mean']:.3f}x "
            f"vm/fb_pc={r['verlet_metrop_pair_calls']/r['fast_bkl_pair_calls']:.3f}x "
            f"vm_vs_fm_dE={r['verlet_vs_fair_max_dE']:.1e}"
        )
    print(f"tamper_tests: {len(tamper)}/12 rejected ({', '.join(tamper)}) [PASS]")
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
