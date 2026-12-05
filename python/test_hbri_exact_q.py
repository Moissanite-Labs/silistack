#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Exact-Q Plato's Key & HBRI Benchmark Suite (0 bare asserts, -I safe)."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_hbri_exact_q as vhbri


class HBRIExactQBenchmarkTests(unittest.TestCase):
    def test_ast_purity_and_hardened_bypass_detection(self) -> None:
        counts = vhbri.audit_self_ast_pure_q()
        self.assertEqual(
            counts,
            {"asserts": 0, "floats": 0, "divs": 0, "pows": 0, "forbidden_calls": 0},
        )
        bypass_snippets = (
            "import math\nx = math.pow(2, 3)\n",
            "import math\nx = math.sqrt(2)\n",
            "import operator\nx = operator.truediv(1, 2)\n",
            "x = getattr(1, '__pow__')\n",
            "x = round(1)\n",
            "x = f'{1:.2f}'\n",
            "from fractions import Fraction\nx = Fraction.from_float(1)\n",
        )
        for snippet in bypass_snippets:
            with self.assertRaises(vhbri.ProbeError) as ctx:
                vhbri.audit_source_ast_pure_q(snippet, filename="<bypass_test>")
            self.assertEqual(ctx.exception.code, "ERR_AST_IMPURE")

    def test_sym_sqrt_exact_residual_and_domain_boundary(self) -> None:
        rot = vhbri.random_cayley_so_q(3, 999)
        diag_lam = [
            [Fraction(4, 9), Fraction(0, 1), Fraction(0, 1)],
            [Fraction(0, 1), Fraction(25, 4), Fraction(0, 1)],
            [Fraction(0, 1), Fraction(0, 1), Fraction(16, 1)],
        ]
        sigma = vhbri.mat_mul_q(vhbri.mat_mul_q(rot, diag_lam), vhbri.mat_transpose_q(rot))
        s_mat, s_inv, res_sq = vhbri.sym_sqrt_exact_q(sigma)
        self.assertEqual(res_sq, Fraction(0, 1))
        self.assertEqual(vhbri.mat_mul_q(s_mat, s_mat), sigma)
        self.assertEqual(vhbri.mat_mul_q(s_mat, s_inv), vhbri.mat_eye_q(3))
        with self.assertRaises(vhbri.ProbeError) as ctx:
            vhbri.sym_top_r_eigenbasis_q(
                [[Fraction(2, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(2, 1)]],
                2,
            )
        self.assertEqual(ctx.exception.code, "ERR_NON_SQUARE_Q")

    def test_fit_platos_key_fail_closed_zero_silent_fallback(self) -> None:
        with self.assertRaises(vhbri.ProbeError) as ctx:
            vhbri.fit_platos_key_q(
                [[Fraction(1, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(-1, 1)]],
                [[Fraction(1, 1), Fraction(1, 1)], [Fraction(2, 1), Fraction(-2, 1)]],
            )
        self.assertEqual(ctx.exception.code, "ERR_NON_SQUARE_Q")

    def test_t1_noiseless_reduction_cca_boundary_and_outlier_wall(self) -> None:
        t1 = vhbri.run_suite_t1_scale_and_outlier()
        self.assertEqual(t1["noiseless_reduction_residual_frob_sq_q"], "0")
        self.assertEqual(t1["omega_i4_r2_canonical_hbri_vs_cca_diff_frob_sq_q"], "0")
        self.assertEqual(t1["omega_i4_r2_varpca_vs_cca_diff_frob_sq_q"], "4")
        self.assertEqual(t1["donor_frob_spike_ratio_q"], "313/25")
        self.assertEqual(t1["s_pk_clean_q"], "2")
        self.assertEqual(t1["s_ls_clean_q"], "98/625")
        self.assertEqual(t1["pk_clean_recall_q"], "1")
        self.assertEqual(t1["ls_scale_recall_q"], "0")
        self.assertEqual(t1["s_pk_outlier_q"], "50/313")
        self.assertEqual(t1["pk_outlier_recall_q"], "0")
        self.assertEqual(t1["hbri_outlier_recall_q"], "1")
        self.assertEqual(t1["hbri_aniso_outlier_recall_q"], "1")
        self.assertEqual(t1["sigma_sqrt_residual_frob_sq_q"], "0")
        self.assertEqual(t1["aniso_sigma_sqrt_residual_frob_sq_q"], "0")

    def test_t2_nongauge_fullrank_h32_zero_oracle_mknn_and_cca_separation(self) -> None:
        t2_mini = vhbri.run_suite_t2_multiseed_observability(100, 3)
        self.assertLess(vhbri.q_from_str(t2_mini["mean_mknn_l1_q"], "E"), Fraction(1, 1))
        self.assertGreater(
            vhbri.q_from_str(t2_mini["mean_mknn_l1_q"], "E"),
            vhbri.q_from_str(t2_mini["mean_mknn_l2_q"], "E"),
        )
        self.assertEqual(t2_mini["mknn_selected_shallow_rate_q"], "1")
        self.assertEqual(t2_mini["mknn_nonzero_phi_trials"], 24)
        self.assertGreater(vhbri.q_from_str(t2_mini["mknn_min_phi_norm_sq_q"], "E"), Fraction(0, 1))
        self.assertLessEqual(vhbri.q_from_str(t2_mini["mknn_transfer_acc_q"], "E"), Fraction(1, 5))
        self.assertLessEqual(vhbri.q_from_str(t2_mini["pk_pca3_transfer_acc_q"], "E"), Fraction(1, 4))
        self.assertLessEqual(vhbri.q_from_str(t2_mini["cca_rank3_transfer_acc_q"], "E"), Fraction(1, 4))
        self.assertEqual(t2_mini["hbri_rank3_transfer_acc_q"], "1")
        self.assertEqual(t2_mini["hbri_misspec_template_head_acc_q"], "0")
        self.assertLessEqual(vhbri.q_from_str(t2_mini["null_shuffled_hbri_acc_q"], "E"), Fraction(1, 4))
        self.assertLessEqual(vhbri.q_from_str(t2_mini["null_shuffled_ols_acc_q"], "E"), Fraction(1, 4))

    def test_t3_csr_spmm_unsupervised_vecmap_darkmem_and_causal_edits(self) -> None:
        t3 = vhbri.run_suite_t3_csr_ladybug_bridge()
        self.assertEqual(t3["vecmap_cal_unique_columns_clean"], 16)
        self.assertEqual(t3["vecmap_unsupervised_init_acc_clean_q"], "1")
        self.assertEqual(t3["vecmap_csls_induced_dict_acc_clean_q"], "1")
        self.assertEqual(t3["vecmap_unsupervised_init_acc_nuis_q"], "1")
        self.assertGreaterEqual(t3["spmm_max_composed_degree"], 2)
        self.assertGreaterEqual(t3["spmm_max_composed_weight"], 2)
        self.assertEqual(t3["spmm_branch_multi_target_acc_q"], "1")
        self.assertLessEqual(vhbri.q_from_str(t3["naive_csr_1hop_acc_q"], "E"), Fraction(3, 4))
        self.assertEqual(t3["cca_clean_1hop_acc_q"], "1")
        self.assertEqual(t3["vecmap_dewhitened_clean_1hop_acc_q"], "1")
        self.assertEqual(t3["hbri_csr_1hop_acc_q"], "1")
        self.assertLessEqual(vhbri.q_from_str(t3["cca_nuis_rank3_1hop_acc_q"], "E"), Fraction(1, 2))
        self.assertLessEqual(vhbri.q_from_str(t3["vecmap_nuis_rank3_1hop_acc_q"], "E"), Fraction(1, 2))
        self.assertEqual(t3["hbri_nuis_rank3_1hop_acc_q"], "1")
        self.assertEqual(t3["greedy_1edge_2hop_acc_q"], "0")
        self.assertEqual(t3["hbri_csr_2hop_spmm_acc_q"], "1")
        self.assertEqual(t3["dark_memory_stored_canonical_acc_q"], "1")
        self.assertLessEqual(vhbri.q_from_str(t3["dark_memory_own_acc_q"], "E"), Fraction(1, 4))
        self.assertEqual(t3["dark_memory_hbri_unlock_acc_q"], "1")
        self.assertEqual(t3["dense_edit_canonical_acc_q"], "1")
        self.assertGreater(vhbri.q_from_str(t3["dense_unedited_collateral_l2_sq_q"], "E"), Fraction(0, 1))
        self.assertGreater(vhbri.q_from_str(t3["dense_unedited_flip_rate_q"], "E"), Fraction(0, 1))
        self.assertTrue(t3["csr_frozen_weights_unchanged"])
        self.assertEqual(t3["csr_edit_canonical_acc_q"], "1")
        self.assertEqual(t3["csr_edit_acronym_acc_q"], "1")
        self.assertEqual(t3["csr_edit_2hop_affected_acc_q"], "1")
        self.assertGreater(vhbri.q_from_str(t3["csr_edit_mean_edited_logit_delta_l2_sq_q"], "E"), Fraction(0, 1))
        self.assertEqual(t3["csr_unedited_collateral_l2_sq_q"], "0")
        self.assertEqual(t3["csr_unedited_flip_rate_q"], "0")
        self.assertEqual(t3["csr_unedited_2hop_flip_rate_q"], "0")

    def test_t4_bottleneck_disjoint_heldout_and_fitted_loop_holonomy(self) -> None:
        t4 = vhbri.run_suite_t4_cocycle_holonomy(tamper_hub=False)
        self.assertEqual(t4["d_a"], 6)
        self.assertEqual(t4["d_b"], 4)
        self.assertEqual(t4["d_c"], 6)
        self.assertEqual(t4["pk_bottleneck_holonomy_frob_sq_q"], "8/145")
        self.assertEqual(t4["pk_heldout_path_divergence_frob_sq_q"], "3984/145")
        self.assertEqual(t4["hbri_hub_complement_nonidentity_frob_sq_q"], "2")
        self.assertEqual(t4["hbri_disjoint_split_heldout_error_frob_sq_q"], "0")
        self.assertEqual(t4["hbri_rank_deficient_hub_defect_frob_sq_q"], "1")
        self.assertGreater(vhbri.q_from_str(t4["hbri_rank_deficient_heldout_error_frob_sq_q"], "E"), Fraction(0, 1))
        self.assertEqual(t4["noncommuting_fitted_loop_holonomy_frob_sq_q"], "8/325")
        self.assertEqual(t4["noncommuting_projector_loop_holonomy_frob_sq_q"], "1081517/3570125")

    def test_t5_stepwise_monotone_ramp_and_linear_xor_proof(self) -> None:
        t5 = vhbri.run_suite_t5_honest_walls()
        self.assertEqual(t5["neutral_placeholder_acc_q"], "1")
        self.assertTrue(t5["ramp_monotone_nonincreasing"])
        self.assertEqual(t5["conflicted_monotone_ramp_curve_q"], ["1", "1", "1/2", "1/4", "0"])
        self.assertEqual(t5["conflicted_monotone_ramp_mean_acc_q"], "11/20")
        self.assertEqual(t5["conflicted_monotone_ramp_terminal_acc_q"], "0")
        self.assertEqual(t5["homogeneous_linear_xor_universal_max_acc_q"], "1/2")
        self.assertEqual(t5["affine_linear_xor_universal_max_acc_q"], "3/4")

    def test_mknn_layer_selection_fail_closed_no_pca3_fallback(self) -> None:
        r_l1 = vhbri.mat_eye_q(2)
        w_l1_l2 = [
            [Fraction(3, 1), Fraction(0, 1)],
            [Fraction(0, 1), Fraction(5, 1)],
        ]
        za = [Fraction(2, 1), Fraction(-1, 1)]
        for bad_l1, bad_l2 in (
            (Fraction(1, 3), Fraction(1, 2)),
            (Fraction(1, 2), Fraction(1, 2)),
        ):
            with self.assertRaises(vhbri.ProbeError) as ctx:
                vhbri.select_mknn_transfer_vector_q(
                    bad_l1, bad_l2, r_l1, Fraction(2, 1), w_l1_l2, za
                )
            self.assertEqual(ctx.exception.code, "ERR_MKNN_LAYER_SELECTION")
        out = vhbri.select_mknn_transfer_vector_q(
            Fraction(2, 3), Fraction(1, 2), r_l1, Fraction(2, 1), w_l1_l2, za
        )
        self.assertEqual(out, [Fraction(12, 1), Fraction(-10, 1)])

    def test_all_25_negative_controls_and_duplicate_edit_indices(self) -> None:
        spec = vhbri.parse_strict_json(vhbri.read_regular_utf8_nofollow(vhbri.SPEC_PATH))
        neg = vhbri.run_negative_controls(spec)
        self.assertEqual(len(neg), 25)
        self.assertEqual([row["control"] for row in neg], list(spec["required_negative_controls"]))
        for row in neg:
            self.assertEqual(row["status"], "REJECTED_AS_EXPECTED")
        with self.assertRaises(vhbri.ProbeError) as ctx:
            vhbri.evaluate_multi_entity_edit_leakage_q(
                vhbri.build_v24_non_antipodal_sphere_entities_q(),
                list(range(24)),
                [0, 0],
                [1, 2],
                vhbri.mat_eye_q(3),
                vhbri.mat_eye_q(3),
                vhbri.mat_zeros_q(24, 3),
                vhbri.mat_eye_q(24),
                [[Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]],
            )
        self.assertEqual(ctx.exception.code, "ERR_EDIT_EVAL_DEGENERATE")


if __name__ == "__main__":
    unittest.main()
