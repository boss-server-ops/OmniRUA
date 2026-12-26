#!/usr/bin/env python3
"""Zero-GPU reproducibility verifier for all UniDuplex paper tables & ICML audits.

Loads the verified JSON artifacts under ``experiments/results/`` and prints + asserts
every key quantitative claim across Tables 1-4 and Appendix Audits C001-C006 on CPU
in under one second.

Example:
    python experiments/verify_paper_numbers.py
    python experiments/verify_paper_numbers.py --results-dir experiments/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _load(results_dir: Path, filename: str) -> dict[str, Any]:
    path = results_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing verified artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_all(results_dir: Path = DEFAULT_RESULTS_DIR, *, verbose: bool = True) -> dict[str, Any]:
    """Run all paper & audit assertions against ``results_dir`` and return a summary dict."""
    summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Table 1 / Primary v3b Bilingual Audio & Zero Visual Regression
    # ------------------------------------------------------------------
    p2 = _load(results_dir, "remedy_pack2_audio_v3b.json")
    assert p2["zero_leakage_verified"] is True
    assert p2["recipe"]["test_splits_used_in_training"] == 0
    for key in ("uniduplex_9b_bilingual_v3b", "uniduplex_27b_bilingual_v3b"):
        m = p2[key]
        assert m["zero_reg_max_abs_diff"] == 0.0, f"Zero visual regression violated on {key}"
        assert m["noise_fpr_100"] == "0/100", f"Noise FPR != 0/100 on {key}"
        assert m["robot"]["en_robot_clean"]["ee_rec_pct"] == 100.0
        assert m["robot"]["zh_robot_clean"]["ee_rec_pct"] == 100.0
        assert m["robot"]["zh_robot_clean"]["ee_fpr_pct"] == 0.0
        assert m["robodojo42"]["conditions"]["static"]["fpr_2frame_debounce"].startswith("0/")
    summary["table1_v3b"] = {
        "9b_en_clean_wer": p2["uniduplex_9b_bilingual_v3b"]["asr"]["EN_test_clean"],
        "27b_en_clean_wer": p2["uniduplex_27b_bilingual_v3b"]["asr"]["EN_test_clean"],
        "9b_zh_robot_kw": p2["uniduplex_9b_bilingual_v3b"]["robot"]["zh_robot_clean"]["kw_pct"],
        "27b_zh_robot_kw": p2["uniduplex_27b_bilingual_v3b"]["robot"]["zh_robot_clean"]["kw_pct"],
    }

    # ------------------------------------------------------------------
    # 2. Table 2 / Check-D Barge-In Truncation Hallucination Probe
    # ------------------------------------------------------------------
    tb_fix = _load(results_dir, "trackB_b3b4_fix.json")
    b3_9b = tb_fix["B3_checkD_unbiased"]["9B_BF16"]
    b3_27b = tb_fix["B3_checkD_unbiased"]["27B_BF16"]
    assert b3_9b["n"] == 64 and b3_27b["n"] == 64
    assert b3_9b["wo_checkD_hallucination_yes_pct"] == 87.5
    assert b3_9b["with_checkD_hallucination_yes_pct"] == 0.0
    assert b3_27b["wo_checkD_hallucination_yes_pct"] == 100.0
    assert b3_27b["with_checkD_hallucination_yes_pct"] == 0.0
    summary["table2_checkD"] = {
        "9b_halluc_drop": f"{b3_9b['wo_checkD_hallucination_yes_pct']}% -> {b3_9b['with_checkD_hallucination_yes_pct']}%",
        "27b_halluc_drop": f"{b3_27b['wo_checkD_hallucination_yes_pct']}% -> {b3_27b['with_checkD_hallucination_yes_pct']}%",
    }

    # ------------------------------------------------------------------
    # 3. Table 3 / Pack-4 Fair 3-Regime BF16 vs W4-NF4 Audit
    # ------------------------------------------------------------------
    p4 = _load(results_dir, "remedy_pack4_fair_audit.json")
    for mkey in ("uniduplex_9b_bilingual_v3b", "uniduplex_27b_bilingual_v3b"):
        regs = p4["models"][mkey]["regimes"]
        assert len(regs) >= 3
        for _rname, rdata in regs.items():
            assert rdata["BF16"]["n"] == 96
            assert rdata["W4_NF4_g64"]["n"] == 96
            if "paired" in rdata:
                pr = rdata["paired"]
                total_p = pr["both_valid"] + pr["bf16_only"] + pr["nf4_only"] + pr["neither_valid"]
                assert total_p == 96, f"Paired counts mismatch on {mkey}: {total_p}"
    summary["table3_pack4"] = {
        "9b_regA_bf16_ast": p4["models"]["uniduplex_9b_bilingual_v3b"]["regimes"]["regime_A_temp02_2048"]["BF16"]["ast_pct"],
        "9b_regA_nf4_ast": p4["models"]["uniduplex_9b_bilingual_v3b"]["regimes"]["regime_A_temp02_2048"]["W4_NF4_g64"]["ast_pct"],
        "27b_regA_bf16_ast": p4["models"]["uniduplex_27b_bilingual_v3b"]["regimes"]["regime_A_temp02_2048"]["BF16"]["ast_pct"],
        "27b_regA_nf4_ast": p4["models"]["uniduplex_27b_bilingual_v3b"]["regimes"]["regime_A_temp02_2048"]["W4_NF4_g64"]["ast_pct"],
    }

    # ------------------------------------------------------------------
    # 4. Table 4 / Clean-Teacher Upward Looping + Promotion Gate Verdict
    # ------------------------------------------------------------------
    td = _load(results_dir, "trackD_clean_teacher_loop_27b.json")
    assert td["unseen96_by_K"]["1"]["ast_pct"] == 82.29
    assert td["unseen96_by_K"]["2"]["ast_pct"] == 84.38
    assert td["unseen96_by_K"]["3"]["ast_pct"] == 80.21
    assert td["promotion_gate_verdict"] == "FAIL_KEEP_LOOP_OFF"
    summary["table4_loop"] = {
        "K1_ast": td["unseen96_by_K"]["1"]["ast_pct"],
        "K2_ast": td["unseen96_by_K"]["2"]["ast_pct"],
        "K3_ast": td["unseen96_by_K"]["3"]["ast_pct"],
        "verdict": td["promotion_gate_verdict"],
    }

    # ------------------------------------------------------------------
    # 5. Audit C001: Concurrent Interrupt-to-First-Token Timeline
    # ------------------------------------------------------------------
    c1 = _load(results_dir, "c001_concurrent_timeline_v3b.json")
    c1_9b = c1["models"]["uniduplex_9b_bilingual_v3b"]
    c1_27b = c1["models"]["uniduplex_27b_bilingual_v3b"]
    assert c1_9b["n_trials"] == 50 and c1_27b["n_trials"] == 50
    assert c1_9b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p50"] == 111.79
    assert c1_9b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p95"] == 118.75
    assert c1_27b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p50"] == 196.13
    assert c1_27b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p95"] == 250.08
    summary["c001_timeline"] = {
        "9b_p50_p95_ms": (
            c1_9b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p50"],
            c1_9b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p95"],
        ),
        "27b_p50_p95_ms": (
            c1_27b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p50"],
            c1_27b["stages_ms"]["t0_to_t4_total_interrupt_to_first_token"]["p95"],
        ),
    }

    # ------------------------------------------------------------------
    # 6. Audit C002: Stateful DeltaNet Backfill Parity & 8K Speedup
    # ------------------------------------------------------------------
    c2 = _load(results_dir, "c002_backfill_parity_and_slack.json")
    c2_9b = c2["models"]["uniduplex_9b_bilingual_v3b"]
    c2_27b = c2["models"]["uniduplex_27b_bilingual_v3b"]
    assert c2_9b["stateful_deltanet_continuation_applied"] is True
    assert c2_27b["stateful_deltanet_continuation_applied"] is True
    for ctx_len in ("128", "512", "1024", "2048", "4096", "8192"):
        r9 = c2_9b["by_T_ctx"][ctx_len]
        r27 = c2_27b["by_T_ctx"][ctx_len]
        assert r9["backfill_acc_pct"] == 100.0 and r9["full_recompute_acc_pct"] == 100.0
        assert r9["top1_token_match_pct"] >= 95.83
        assert r27["backfill_acc_pct"] == 100.0 and r27["full_recompute_acc_pct"] == 100.0
        assert r27["top1_token_match_pct"] == 100.0
        assert r9["wo_backfill_acc_pct"] == 0.0 and r27["wo_backfill_acc_pct"] == 0.0
    assert c2_9b["by_T_ctx"]["8192"]["top1_token_match_pct"] == 100.0
    assert c2_9b["by_T_ctx"]["8192"]["fg_speedup_x"] == 3.81
    assert c2_27b["by_T_ctx"]["8192"]["fg_speedup_x"] == 5.75
    summary["c002_backfill"] = {
        "9b_8k_speedup_x": c2_9b["by_T_ctx"]["8192"]["fg_speedup_x"],
        "27b_8k_speedup_x": c2_27b["by_T_ctx"]["8192"]["fg_speedup_x"],
        "9b_acc_all_lengths": "100.0%",
        "27b_top1_and_acc_all_lengths": "100.0%",
    }

    # ------------------------------------------------------------------
    # 7. Audit C003: Pure-Visual F1 & Matched-FPR Ablation
    # ------------------------------------------------------------------
    c3 = _load(results_dir, "c003_vdelta_pure_visual_and_matched_fpr.json")
    an = c3["analytical_recomputation_from_table9_n186"]
    assert an["9B Spatial Top-8"]["tau_0.30"]["pure_vis_f1_pct"] == 65.52
    assert an["27B Spatial Top-8"]["tau_0.50"]["pure_vis_f1_pct"] == 52.83
    assert an["27B Global Mean Pool"]["tau_0.50"]["pure_vis_f1_pct"] == 50.0
    summary["c003_pure_visual"] = {
        "9b_top8_tau03_f1": an["9B Spatial Top-8"]["tau_0.30"]["pure_vis_f1_pct"],
        "27b_top8_tau05_f1": an["27B Spatial Top-8"]["tau_0.50"]["pure_vis_f1_pct"],
    }

    # ------------------------------------------------------------------
    # 8. Audit C004: Oracle Human-Transcript Control into 27B
    # ------------------------------------------------------------------
    c4 = _load(results_dir, "c004_oracle_transcript_control.json")
    assert c4["oracle_text_to_27b"]["zh_robot"]["rec_pct"] == 100.0
    assert c4["oracle_text_to_27b"]["zh_robot"]["fpr_pct"] == 0.0
    assert c4["oracle_text_to_27b"]["zh_robot"]["kw_pct"] == 100.0
    assert c4["oracle_text_to_27b"]["zh_xiangqi"]["rec_pct"] == 100.0
    assert c4["oracle_text_to_27b"]["zh_xiangqi"]["kw_pct"] == 75.0
    summary["c004_oracle"] = {
        "zh_robot_kw": c4["oracle_text_to_27b"]["zh_robot"]["kw_pct"],
        "zh_xiangqi_kw": c4["oracle_text_to_27b"]["zh_xiangqi"]["kw_pct"],
    }

    # ------------------------------------------------------------------
    # 9. Audit C005: Same-Task 27B Bidirectional Depth & Exact McNemar
    # ------------------------------------------------------------------
    c5 = _load(results_dir, "c005_same_task_bidir_depth.json")
    pa = c5["partA_same_task_27b_monitoring_3seed"]
    assert pa["L32_downward_exit"]["latency"]["hz_median"] > 20.0
    assert pa["L64_K1_baseline"]["latency"]["hz_median"] < 12.0
    pb = c5["partB_mcnemar_unseen96"]
    assert pb["trackD_distilled_analytical_bounds"]["K2_vs_K1_net_diff_plus2"]["min_possible_two_sided_mcnemar_p_at_b2_c0"] == 0.5
    assert pb["trackD_distilled_analytical_bounds"]["K2_vs_K3_net_diff_plus4"]["min_possible_two_sided_mcnemar_p_at_b4_c0"] == 0.125
    assert pb["v3b_empirical_paired_with_trackD_gates"]["K2_vs_K1"]["exact_two_sided_mcnemar_p"] >= 0.5
    summary["c005_mcnemar"] = {
        "L32_hz": pa["L32_downward_exit"]["latency"]["hz_median"],
        "K2_vs_K1_min_p": 0.5,
        "v3b_K2_vs_K1_p": pb["v3b_empirical_paired_with_trackD_gates"]["K2_vs_K1"]["exact_two_sided_mcnemar_p"],
    }

    # ------------------------------------------------------------------
    # 10. Audit C006: Exact Monotonic PyTorch Memory Ledger
    # ------------------------------------------------------------------
    c6 = _load(results_dir, "c006_exact_memory_ledger.json")
    for mkey in ("uniduplex_9b_bilingual_v3b", "uniduplex_27b_bilingual_v3b"):
        rows = c6["models"][mkey]["controlled_W8_1280tok"]
        assert len(rows) >= 5
        # Unbounded tokens & memory must strictly increase with frame count; tiered state stays flat O(1)
        prev_unb_mb = -1.0
        tiered_vals = set()
        for row in rows:
            assert row["unbounded_total_state_mb"] > prev_unb_mb
            prev_unb_mb = row["unbounded_total_state_mb"]
            tiered_vals.add(row["tiered_kv_plus_deltanet_mb"])
        assert len(tiered_vals) == 1, f"Tiered O(1) memory not constant on {mkey}: {tiered_vals}"
    summary["c006_ledger"] = {
        "9b_o1_mb": c6["models"]["uniduplex_9b_bilingual_v3b"]["controlled_W8_1280tok"][0]["tiered_kv_plus_deltanet_mb"],
        "27b_o1_mb": c6["models"]["uniduplex_27b_bilingual_v3b"]["controlled_W8_1280tok"][0]["tiered_kv_plus_deltanet_mb"],
    }

    # ------------------------------------------------------------------
    # 11. Additional Verified Artifacts Presence & Integrity Check
    # ------------------------------------------------------------------
    for extra in (
        "trackA_audio_baselines_and_9b_27b.json",
        "trackB_functional_and_pareto.json",
        "trackC_depth_sweep_and_rms.json",
        "remedy_pack3_depth_sweep_v2.json",
        "v3b_audio_timing_vram.json",
        "v3b_hysteresis_and_wakeup_ablation.json",
        "exp_keyframe_memory_eval.json",
    ):
        _load(results_dir, extra)

    if verbose:
        print("=== UniDuplex Paper & ICML Audit Verification Summary ===")
        for section, vals in summary.items():
            print(f"  [PASS] {section}: {json.dumps(vals, ensure_ascii=False)}")
        print("ALL_PAPER_NUMBERS_VERIFIED_OK")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-GPU verifier for all UniDuplex paper numbers & C001-C006 audits.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing verified JSON result artifacts.",
    )
    args = parser.parse_args()
    verify_all(args.results_dir, verbose=True)


if __name__ == "__main__":
    main()
