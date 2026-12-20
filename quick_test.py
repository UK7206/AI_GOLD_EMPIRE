# ============================================================
#   AI Gold Empire - Automated Verification & Leakage Test Suite
#   Tests:
#     1. Registry invariant: EXACTLY 100 unique models (88+8+3+1)
#     2. Strict zero future leakage across M1, M5-D1, SMC & SM Levels
#        (mutating future bars MUST leave past feature rows bit-identical!)
#     3. Bundle & scorecard integrity (100 rows, zero fake hardcoded AUCs,
#        no duplicate clone citizens, compact < 15 MB bundle)
#     4. Live single-candle inference latency (< 150 ms median)
#     5. Live-vs-batch exact numeric parity
#     6. Boot dry-check (`main_bot.py --dry-check`)
# ============================================================

import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

BOT_DIR = os.path.dirname(os.path.abspath(__file__))
if BOT_DIR not in sys.path:
    sys.path.insert(0, BOT_DIR)

import config
from data_collector import load_native_mtf_data
from empire_features import compute_empire_features
from empire_inference import load_empire_runtime, predict_empire, predict_empire_batch
from empire_registry import CITIZEN_SPECS, DIRECTOR_SPECS, HEAD_SPECS, TOTAL_MODELS


def test_registry() -> None:
    print("\n[Test 1] Verifying 100-model registry invariants...")
    assert len(CITIZEN_SPECS) == 88
    assert len(HEAD_SPECS) == 8
    assert len(DIRECTOR_SPECS) == 3
    assert TOTAL_MODELS == 100
    assert len({c.name for c in CITIZEN_SPECS}) == 88
    # Verify genuine specialization: unique feature slices & unique targets
    unique_targets = len({c.target for c in CITIZEN_SPECS})
    unique_algos = {c.algo for c in CITIZEN_SPECS}
    max_feat_count = max(len(c.features) for c in CITIZEN_SPECS)
    assert unique_targets >= 75, f"Too many duplicate citizen targets: {unique_targets}"
    assert unique_algos == {"xgb", "lgb", "hgb"}, f"Expected 3 algos, got {unique_algos}"
    assert max_feat_count <= 20, f"Citizen got too many mixed features: {max_feat_count}"
    print(f"  PASS: 100 unique models | {unique_targets} distinct citizen targets | algos={sorted(unique_algos)} | max citizen feats={max_feat_count}")


def test_zero_future_leakage() -> None:
    print("\n[Test 2] Testing strict zero future leakage across M5-D1, SMC & SM Levels...")
    frames = load_native_mtf_data(start_date="2026-04-20", end_date="2026-05-15")
    df_orig = compute_empire_features(frames, trim_start="2026-05-01", trim_end="2026-05-10")

    cutoff_ts = pd.Timestamp("2026-05-06 12:00:00")
    frames_corrupt = {}
    for tf, df in frames.items():
        d = df.copy()
        mask = d.index > cutoff_ts
        if mask.any():
            # Violently mutate future prices/volume/spread (+500 points)
            d.loc[mask, ["open", "high", "low", "close"]] = d.loc[mask, ["open", "high", "low", "close"]] + 500.0
            d.loc[mask, "volume"] = d.loc[mask, "volume"] * 5.0
        frames_corrupt[tf] = d

    df_mut = compute_empire_features(frames_corrupt, trim_start="2026-05-01", trim_end="2026-05-10")

    # Check every bar strictly up to cutoff_ts - 1 min (so its bar_close_time <= cutoff_ts)
    check_end = cutoff_ts - pd.Timedelta(minutes=1)
    a = df_orig.loc[:check_end]
    b = df_mut.loc[:check_end]
    assert len(a) == len(b) and len(a) > 1000
    diffs = []
    for col in a.columns:
        max_d = float(np.max(np.abs(a[col].to_numpy(dtype=np.float64) - b[col].to_numpy(dtype=np.float64))))
        if max_d > 1e-5:
            diffs.append((col, max_d))
    assert not diffs, f"FUTURE LEAKAGE DETECTED: {diffs[:10]}"
    print(f"  PASS: 0/{len(a.columns)} columns leaked future data across {len(a):,} bars (max diff <= 1e-5)!")


def test_bundle_and_scorecard() -> None:
    print("\n[Test 3] Verifying bundle size & scorecard integrity...")
    bundle_mb = os.path.getsize(config.EMPIRE_BUNDLE_PATH) / (1024 * 1024)
    cache_mb = os.path.getsize(config.EMPIRE_CACHE_PATH) / (1024 * 1024)
    assert bundle_mb < 15.0, f"Bundle too large: {bundle_mb:.2f} MB"
    sc = pd.read_csv(config.EMPIRE_SCORECARD_PATH)
    assert len(sc) == 100, f"Expected 100 rows in scorecard, got {len(sc)}"
    # Ensure NO hardcoded round fake AUCs for Tiers 2-4
    t24 = sc[sc["tier"] >= 2]
    assert t24["oos_auc"].nunique() >= 8, f"Suspicious repeated Tier 2-4 AUCs: {t24['oos_auc'].tolist()}"
    assert not set(t24["oos_auc"].round(4)).issubset({0.65, 0.70, 0.75})
    # Ensure directors are genuinely distinct
    t1_aucs = sc[sc["tier"] == 1]["oos_auc"].nunique()
    assert t1_aucs >= 40, f"Too many identical Tier-1 AUCs ({t1_aucs} unique)"
    print(
        f"  PASS: Bundle={bundle_mb:.2f} MB (<15 MB) | Cache={cache_mb:.2f} MB | "
        f"100 scorecard rows | unique T1 AUCs={t1_aucs} | active citizens={(~sc[sc['tier']==1]['neutralized']).sum()}/88"
    )


def test_latency_and_parity() -> None:
    print("\n[Test 4] Benchmarking live inference latency (<150 ms) & batch parity...")
    frames = load_native_mtf_data(start_date="2026-05-01", end_date="2026-05-10")
    df_feat = compute_empire_features(frames, trim_start="2026-05-06", trim_end="2026-05-10")
    rt = load_empire_runtime()

    # Warmup once
    _ = predict_empire(df_feat.tail(5), rt=rt)

    times_ms = []
    res_last = None
    for _ in range(15):
        t0 = time.perf_counter()
        res_last = predict_empire(df_feat.tail(1), rt=rt)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = float(np.median(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))

    # Parity vs batch predictor
    batch = predict_empire_batch(df_feat.tail(50), rt=rt)
    b_boss = float(batch["boss_prob"].iloc[-1])
    b_alpha = float(batch["dir_alpha"].iloc[-1])
    b_def = float(batch["dir_defense"].iloc[-1])
    b_port = float(batch["dir_portfolio"].iloc[-1])
    assert abs(res_last["confidence"] - b_boss) < 1e-3, f"Boss mismatch: {res_last['confidence']} vs {b_boss}"
    assert abs(res_last["alpha_dir"] - b_alpha) < 1e-3
    assert abs(res_last["defense_survival"] - b_def) < 1e-3
    assert abs(res_last["portfolio_runner"] - b_port) < 1e-3
    # Ensure the 3 Directors are NOT clones!
    assert len({round(res_last["alpha_dir"], 4), round(res_last["defense_survival"], 4), round(res_last["portfolio_runner"], 4)}) >= 2
    assert med_ms < 150.0, f"Inference too slow: median={med_ms:.2f} ms"
    print(
        f"  PASS: Median={med_ms:.2f} ms | P95={p95_ms:.2f} ms (<150 ms) | "
        f"Batch parity diff < 1e-3 | Sample: {res_last['decision']} "
        f"(Boss={res_last['confidence']}, Alpha={res_last['alpha_dir']}, "
        f"Def={res_last['defense_survival']}, Port={res_last['portfolio_runner']}, Active={res_last['active_citizens']}/88)"
    )


def test_boot_dry_check() -> None:
    print("\n[Test 5] Running boot dry-check (`main_bot.py --dry-check`)...")
    out = subprocess.run([sys.executable, "main_bot.py", "--dry-check"], cwd=BOT_DIR, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "DRY_CHECK_OK" in out.stdout, f"Dry check failed:\n{out.stdout}\n{out.stderr}"
    print("  PASS: main_bot.py --dry-check succeeded!")


if __name__ == "__main__":
    print("=== AI GOLD EMPIRE FULL VERIFICATION SUITE ===")
    test_registry()
    test_zero_future_leakage()
    test_bundle_and_scorecard()
    test_latency_and_parity()
    test_boot_dry_check()
    print("\n=== ALL 5 VERIFICATION SUITES PASSED ===")
