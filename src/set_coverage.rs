//! Set-coverage and success-complementarity scans over instance-matrix panels.

use crate::contracts::{
    csv_cell, loads_no_nonfinite, render_compact_sorted_json, render_report_json, scan_public_value,
};
use crate::paired_discordance::{
    PanelKey, SUCCESS_RULE_NOT_EMBEDDED, load_panels, scan_panels_for_privacy, source_labels,
    success_rule_provenance_summary,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub const SET_COVERAGE_SCHEMA_VERSION: &str = "telltail.set_coverage.v1";
pub const SET_COVERAGE_CLAIM_BOUNDARY: &str = "descriptive observed set-coverage over exported complete instance-matrix panels; not a leaderboard, not a deployable router, not a causal claim, not an out-of-sample model-selection claim, and not a cost-quality claim";
pub const SET_COVERAGE_CONFIRM_SCHEMA_VERSION: &str = "telltail.set_coverage_confirm.v1";
pub const SET_COVERAGE_CONFIRM_CLAIM_BOUNDARY: &str = "measurement of a fixed user-declared policy set's observed union coverage on the evaluated complete instance-matrix panel; confirmatory only conditional on the declared set truly having been fixed before contact with the evaluated panel, which Telltail records as a user assertion and cannot verify; not a leaderboard, not a deployable router, not a causal claim, and no out-of-sample guarantee beyond the evaluated panel";

pub const CONFIRMATORY_IF_SET_PREDECLARED: &str = "confirmatory_if_set_predeclared";
pub const IN_SAMPLE_REUSE_NOT_CONFIRMATORY: &str = "in_sample_reuse_not_confirmatory";
pub const NOT_CONFIRMATORY_SELECTION_PANEL_UNDECLARED: &str =
    "not_confirmatory_selection_panel_undeclared";
pub const PREDECLARATION_BASIS: &str = "user_assertion_not_verified_by_telltail";
pub const SET_COVERAGE_CONFIRM_COMMAND_HINT: &str = "telltail set-coverage confirm <held-out-instance-matrix.jsonl> --policies <declared set> --selection-panel <panel that drove selection, or 'same'> --out OUT";

pub const GREEDY_TIE_BREAK: &str = "max marginal newly covered instances, then higher total observed success count, then lexicographic policy label";
pub const EXACT_K_TIE_BREAK: &str =
    "max union coverage, then lexicographic selected-policy tuple order";
pub const POLICY_LABEL_ORDERING: &str =
    "policy labels are lexicographically sorted; no leaderboard role is implied";
pub const DEFAULT_MAX_EXACT_COMBINATIONS: usize = 2_000_000;
pub const EXACT_K_MAX_EMITTED_TIES: usize = 1_000;

pub const PAIR_COMPLEMENTARITY_FIELDS: &[&str] = &[
    "source_label",
    "source_report",
    "benchmark",
    "task",
    "policy_a",
    "policy_b",
    "policy_label_ordering",
    "success_rule_provenance",
    "success_rule_provenance_status",
    "n_instances",
    "n_witness_rows",
    "a_success_n",
    "b_success_n",
    "a_success_rate",
    "b_success_rate",
    "n11_both_success",
    "n10_a_only_success",
    "n01_b_only_success",
    "n00_both_fail",
    "union_success_n",
    "union_success_rate",
    "gain_over_stronger_n",
    "gain_over_stronger_rate",
    "balanced_complementarity_n",
    "balanced_complementarity_rate",
    "raw_success_discordance_n",
    "raw_success_discordance_rate",
    "method",
    "warning_tags",
    "claim_boundary",
];

pub const GREEDY_COVERAGE_FIELDS: &[&str] = &[
    "source_label",
    "source_report",
    "benchmark",
    "task",
    "k",
    "policy_added",
    "selected_policies",
    "success_rule_provenance",
    "success_rule_provenance_status",
    "n_instances",
    "n_policies",
    "policy_added_success_n",
    "policy_added_success_rate",
    "marginal_gain_count",
    "marginal_gain_rate",
    "greedy_marginal_gain_tie_count",
    "greedy_tied_policies",
    "coverage_count",
    "coverage_rate",
    "pi_hat_remaining_failure",
    "residual_failure_count",
    "residual_failure_rate",
    "saturation_status",
    "method",
    "greedy_tie_break",
    "optimality_status",
    "warning_tags",
    "claim_boundary",
];

pub const EXACT_K_BEST_FIELDS: &[&str] = &[
    "source_label",
    "source_report",
    "benchmark",
    "task",
    "k",
    "selected_policies",
    "policy_label_ordering",
    "success_rule_provenance",
    "success_rule_provenance_status",
    "n_instances",
    "n_policies",
    "n_combinations_evaluated",
    "exact_optimum_tie_count",
    "exact_optimum_rows_emitted",
    "tie_emission_status",
    "best_single_success_n",
    "best_single_success_rate",
    "union_success_n",
    "union_success_rate",
    "gain_over_best_single_n",
    "gain_over_best_single_rate",
    "pi_hat_remaining_failure",
    "residual_failure_count",
    "residual_failure_rate",
    "method",
    "exact_k_tie_break",
    "optimality_status",
    "warning_tags",
    "claim_boundary",
];

pub const DECLARED_SET_COVERAGE_FIELDS: &[&str] = &[
    "source_label",
    "source_report",
    "benchmark",
    "task",
    "declared_policies",
    "n_declared_policies",
    "declared_set_provenance",
    "declared_set_source",
    "selection_panel_declared",
    "confirmatory_status",
    "success_rule_provenance",
    "success_rule_provenance_status",
    "n_instances",
    "union_success_n",
    "union_success_rate",
    "pi_hat_remaining_failure",
    "residual_failure_count",
    "residual_failure_rate",
    "method",
    "warning_tags",
    "claim_boundary",
];

pub const DECLARED_SET_CONTRIBUTION_FIELDS: &[&str] = &[
    "source_label",
    "source_report",
    "benchmark",
    "task",
    "policy",
    "declared_order_index",
    "declared_policies",
    "confirmatory_status",
    "success_rule_provenance",
    "success_rule_provenance_status",
    "n_instances",
    "success_n",
    "success_rate",
    "unique_contribution_n",
    "unique_contribution_rate",
    "method",
    "claim_boundary",
];

pub struct SetCoverageOutput {
    pub report: Value,
    pub witness_rows: Vec<Value>,
}

fn n_choose_k(n: usize, k: usize) -> Option<usize> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut result: u128 = 1;
    for i in 0..k {
        result = result.checked_mul((n - i) as u128)?;
        result /= (i + 1) as u128;
    }
    usize::try_from(result).ok()
}

/// Arbitrary-width bitset backed by `Vec<u64>` for fast union popcount.
#[derive(Clone)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(n_bits: usize) -> Self {
        let n_words = n_bits.div_ceil(64);
        Self {
            words: vec![0u64; n_words],
        }
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        self.words[idx / 64] |= 1u64 << (idx % 64);
    }

    #[inline]
    fn contains(&self, idx: usize) -> bool {
        (self.words[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    #[inline]
    fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    fn count_union_3(a: &Self, b: &Self, c: &Self) -> usize {
        let mut total = 0usize;
        for i in 0..a.words.len() {
            total += (a.words[i] | b.words[i] | c.words[i]).count_ones() as usize;
        }
        total
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        for (w, ow) in self.words.iter_mut().zip(other.words.iter()) {
            *w |= *ow;
        }
    }

    #[inline]
    fn count_and_not(&self, already: &Self) -> usize {
        let mut total = 0usize;
        for (w, aw) in self.words.iter().zip(already.words.iter()) {
            total += (*w & !*aw).count_ones() as usize;
        }
        total
    }
}

#[derive(Serialize)]
struct PairWitnessRow<'a> {
    artifact: &'a str,
    benchmark: &'a str,
    category: &'a str,
    instance_id: &'a str,
    policy_a: &'a str,
    policy_b: &'a str,
    source_label: &'a str,
    source_report: &'a str,
    task: &'a str,
}

#[derive(Serialize)]
struct GreedyWitnessRow<'a> {
    artifact: &'a str,
    benchmark: &'a str,
    category: &'a str,
    instance_id: &'a str,
    k: usize,
    policy_added: &'a str,
    source_label: &'a str,
    source_report: &'a str,
    task: &'a str,
}

#[derive(Serialize)]
struct ExactKWitnessRow<'a> {
    artifact: &'a str,
    benchmark: &'a str,
    category: &'a str,
    instance_id: &'a str,
    k: usize,
    selected_policies: &'a [String],
    source_label: &'a str,
    source_report: &'a str,
    task: &'a str,
}

/// Scan pair complementarity, deterministic greedy max-marginal coverage, and optional
/// exhaustive fixed-`k` (`k = 3`) subset coverage over complete instance-matrix panels.
///
/// # References
/// - `nemhauser-wolsey-fisher-1978-submodular-maximization`: George L. Nemhauser,
///   Laurence A. Wolsey & Marshall L. Fisher (1978), "An Analysis of Approximations for
///   Maximizing Submodular Set Functions - I", *Mathematical Programming* 14:265–294,
///   <https://doi.org/10.1007/BF01588971> (greedy `(1 - 1/e)` monotone submodular lineage).
/// - `khuller-moss-naor-1999-budgeted-max-coverage`: Samir Khuller, Anna Moss & Joseph Naor
///   (1999), "The Budgeted Maximum Coverage Problem", *Information Processing Letters*
///   70(1):39–45, <https://doi.org/10.1016/S0020-0190(99)00031-9> (budgeted-extension context;
///   v1 `set_coverage_scan` is unbudgeted and descriptive).
pub fn set_coverage_scan_to_dir(
    instance_matrix_paths: &[PathBuf],
    source_root: Option<&Path>,
    exact_k: &[usize],
    max_exact_combinations: usize,
    out_dir: Option<&Path>,
) -> Result<Value, String> {
    if instance_matrix_paths.is_empty() {
        return Err(
            "set_coverage_scan requires at least one instance-matrix.jsonl path".to_string(),
        );
    }
    let mut exact_k_values: Vec<usize> = exact_k
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    exact_k_values.sort_unstable();
    let unsupported: Vec<usize> = exact_k_values.iter().copied().filter(|&k| k != 3).collect();
    if !unsupported.is_empty() {
        return Err(format!(
            "unsupported exact set-coverage k value(s): {unsupported:?}; this bounded implementation currently supports: 3"
        ));
    }

    let labels = source_labels(instance_matrix_paths, source_root)
        .map_err(|e| remap_loader_error(&e, "set-coverage scan", "set_coverage_scan"))?;
    let (panels, success_rule_by_panel) = load_panels(instance_matrix_paths, &labels)
        .map_err(|e| remap_loader_error(&e, "set-coverage scan", "set_coverage_scan"))?;

    // Fail-closed check for max_exact_combinations before creating any output files
    for by_instance in panels.values() {
        if by_instance.is_empty() {
            continue;
        }
        let n_policies = by_instance.values().next().unwrap().len();
        for &k in &exact_k_values {
            if n_policies < k {
                continue;
            }
            let n_combinations = n_choose_k(n_policies, k).ok_or_else(|| {
                format!("exact k={k} combination count overflowed for n_policies={n_policies}")
            })?;
            if n_combinations > max_exact_combinations {
                return Err(format!(
                    "exact k={k} set-coverage requires {n_combinations} combinations, which exceeds --max-exact-combinations={max_exact_combinations}"
                ));
            }
        }
    }

    let source_root_name = source_root
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    if out_dir.is_some() {
        scan_panels_for_privacy(
            "set-coverage witnesses",
            &panels,
            &success_rule_by_panel,
            source_root_name.as_deref(),
        )?;
    }

    let mut witness_writer = if let Some(dir) = out_dir {
        fs::create_dir_all(dir).map_err(|e| format!("failed creating {}: {e}", dir.display()))?;
        let wf = File::create(dir.join("witnesses.jsonl"))
            .map_err(|e| format!("failed creating witnesses.jsonl: {e}"))?;
        Some(BufWriter::with_capacity(64 * 1024, wf))
    } else {
        None
    };

    let mut pair_rows = Vec::new();
    let mut greedy_rows = Vec::new();
    let mut exact_k_rows = Vec::new();
    let mut n_witness_rows = 0usize;

    // Stream witnesses in exact section order: pair_complementarity -> greedy_coverage -> exact_k_best
    for (panel_key, by_instance) in &panels {
        let success_rule = &success_rule_by_panel[panel_key];
        n_witness_rows += build_panel_pairs(
            panel_key,
            by_instance,
            success_rule,
            &mut pair_rows,
            witness_writer.as_mut(),
        )?;
    }
    for (panel_key, by_instance) in &panels {
        let success_rule = &success_rule_by_panel[panel_key];
        n_witness_rows += build_panel_greedy(
            panel_key,
            by_instance,
            success_rule,
            &mut greedy_rows,
            witness_writer.as_mut(),
        )?;
    }
    for (panel_key, by_instance) in &panels {
        let success_rule = &success_rule_by_panel[panel_key];
        n_witness_rows += build_panel_exact_k(
            panel_key,
            by_instance,
            success_rule,
            &exact_k_values,
            max_exact_combinations,
            &mut exact_k_rows,
            witness_writer.as_mut(),
        )?;
    }

    if let Some(ref mut writer) = witness_writer {
        writer
            .flush()
            .map_err(|e| format!("failed flushing witnesses.jsonl: {e}"))?;
    }

    let n_input_instance_rows: usize = panels.values().map(|m| m.len()).sum();
    let estimated_pair_instance_evaluations: usize = pair_rows
        .iter()
        .filter_map(|r| r.get("n_instances").and_then(|v| v.as_u64()))
        .map(|v| v as usize)
        .sum();
    let mut estimated_greedy_candidate_instance_evaluations = 0usize;
    let mut n_exact_k_combinations_evaluated = 0usize;
    let mut estimated_exact_k_instance_evaluations = 0usize;
    for by_instance in panels.values() {
        if by_instance.is_empty() {
            continue;
        }
        let n_instances = by_instance.len();
        let n_policies = by_instance.values().next().unwrap().len();
        estimated_greedy_candidate_instance_evaluations +=
            n_instances * (n_policies * (n_policies + 1) / 2);
        for &k in &exact_k_values {
            if n_policies < k {
                continue;
            }
            let combs = n_choose_k(n_policies, k).unwrap_or(0);
            n_exact_k_combinations_evaluated += combs;
            estimated_exact_k_instance_evaluations += combs * n_instances;
        }
    }

    let report = json!({
        "schema_version": SET_COVERAGE_SCHEMA_VERSION,
        "command": { "name": "set-coverage scan" },
        "source": {
            "input_matrices": labels,
            "source_root": source_root_name,
            "success_rule_provenance": success_rule_provenance_summary(&success_rule_by_panel),
        },
        "assumptions": {
            "estimand": "observed pair success-complementarity and greedy max-marginal set coverage on exported complete instance-matrix panels",
            "sampling_unit": "instance_id",
            "basis": "identity-labeled policy_success cells from instance-matrix.jsonl",
            "panel_contract": "every row in a panel must carry the same complete policy_success boolean map",
            "success_rule": "inherits the upstream Telltail analysis success rule that produced instance-matrix.jsonl",
            "policy_label_ordering": POLICY_LABEL_ORDERING,
            "greedy_objective": "maximize observed union coverage at each step",
            "greedy_tie_break": GREEDY_TIE_BREAK,
            "exact_k_requested": exact_k_values,
            "exact_k_objective": "maximize observed union coverage over all policy subsets of fixed k",
            "exact_k_tie_break": EXACT_K_TIE_BREAK,
            "max_exact_combinations": max_exact_combinations,
            "optimality": "pair rows are exact descriptive 2x2 tables; exact-k rows are exhaustive fixed-k optimum certificates when requested; greedy rows are deterministic greedy max-marginal coverage, not an exact k-subset optimum certificate",
            "post_selection": "rows are descriptive over the same observed matrix used for selection; confirmatory claims require a predeclared split or external validation panel; the sanctioned follow-up read is `telltail set-coverage confirm` (see confirmatory_follow_up)",
        },
        "confirmatory_follow_up": {
            "command": SET_COVERAGE_CONFIRM_COMMAND_HINT,
            "purpose": "the sanctioned follow-up for quoting a selected set's coverage as portfolio performance: fixed declared-set measurement with an explicit selection-panel declaration and no selection, argmax, or search",
            "boundary": "same-panel reuse is labeled in_sample_reuse_not_confirmatory; an undeclared selection panel fails closed to not_confirmatory_selection_panel_undeclared; external-panel evaluation is confirmatory only conditional on the set truly being predeclared",
        },
        "operator_cost": {
            "n_input_instance_rows": n_input_instance_rows,
            "n_policy_pairs": pair_rows.len(),
            "n_greedy_steps": greedy_rows.len(),
            "n_exact_k_best_rows": exact_k_rows.len(),
            "n_exact_k_combinations_evaluated": n_exact_k_combinations_evaluated,
            "estimated_pair_instance_evaluations": estimated_pair_instance_evaluations,
            "estimated_greedy_candidate_instance_evaluations": estimated_greedy_candidate_instance_evaluations,
            "estimated_exact_k_instance_evaluations": estimated_exact_k_instance_evaluations,
            "n_witness_rows": n_witness_rows,
        },
        "pair_complementarity": pair_rows,
        "greedy_coverage": greedy_rows,
        "exact_k_best": exact_k_rows,
        "n_panels": panels.len(),
        "n_policy_pairs": pair_rows.len(),
        "n_greedy_steps": greedy_rows.len(),
        "n_exact_k_best_rows": exact_k_rows.len(),
        "warning_tags": [
            "descriptive_observed_matrix",
            "complete_panel_required",
            "post_selection_descriptive_not_confirmatory",
            "no_deployable_routing_claim",
            "no_cost_quality_claim",
            "greedy_not_globally_optimality_certified",
        ],
        "claim_boundary": SET_COVERAGE_CLAIM_BOUNDARY,
        "forbidden_interpretations": [
            "leaderboard ranking",
            "deployable router or model-selection policy",
            "out-of-sample router superiority",
            "causal effect of a policy",
            "cost-quality claim",
            "proof that the greedy k-set is globally optimal for every k",
        ],
        "citations": [
            "nemhauser-wolsey-fisher-1978-submodular-maximization",
            "khuller-moss-naor-1999-budgeted-max-coverage",
        ],
    });

    if let Some(dir) = out_dir {
        write_set_coverage_report_and_csvs(dir, &report)?;
    }

    Ok(report)
}

pub fn set_coverage_scan(
    instance_matrix_paths: &[PathBuf],
    source_root: Option<&Path>,
    exact_k: &[usize],
    max_exact_combinations: usize,
) -> Result<SetCoverageOutput, String> {
    let report = set_coverage_scan_to_dir(
        instance_matrix_paths,
        source_root,
        exact_k,
        max_exact_combinations,
        None,
    )?;
    Ok(SetCoverageOutput {
        report,
        witness_rows: Vec::new(),
    })
}

fn build_panel_pairs<W: Write>(
    panel_key: &PanelKey,
    by_instance: &BTreeMap<String, BTreeMap<String, bool>>,
    success_rule: &str,
    pair_rows: &mut Vec<Value>,
    mut witness_writer: Option<&mut W>,
) -> Result<usize, String> {
    let (source_label, source_report, benchmark, task) = panel_key;
    let policy_order: Vec<String> = by_instance
        .values()
        .next()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    let n_instances = by_instance.len();
    let nf = n_instances as f64;
    let rule_status = if success_rule == SUCCESS_RULE_NOT_EMBEDDED {
        "not_embedded"
    } else {
        "embedded_in_instance_matrix"
    };
    let mut n_witnesses = 0usize;

    for i in 0..policy_order.len() {
        for j in (i + 1)..policy_order.len() {
            let policy_a = &policy_order[i];
            let policy_b = &policy_order[j];
            let mut both_success: Vec<&str> = Vec::new();
            let mut a_only: Vec<&str> = Vec::new();
            let mut b_only: Vec<&str> = Vec::new();
            let mut both_fail: Vec<&str> = Vec::new();

            for (iid, success) in by_instance {
                match (success[policy_a], success[policy_b]) {
                    (true, true) => both_success.push(iid.as_str()),
                    (true, false) => a_only.push(iid.as_str()),
                    (false, true) => b_only.push(iid.as_str()),
                    (false, false) => both_fail.push(iid.as_str()),
                }
            }

            let n11 = both_success.len();
            let n10 = a_only.len();
            let n01 = b_only.len();
            let n00 = both_fail.len();
            let a_success_n = n11 + n10;
            let b_success_n = n11 + n01;
            let union_success_n = n11 + n10 + n01;
            let gain_over_stronger_n = union_success_n - a_success_n.max(b_success_n);
            let raw_success_discordance_n = n10 + n01;
            let balanced_n = n10.min(n01);

            let mut warning_tags = vec![
                "descriptive_observed_matrix",
                "pairwise_only",
                "no_deployable_routing_claim",
                "no_cost_quality_claim",
            ];
            if raw_success_discordance_n == 0 {
                warning_tags.push("no_success_discordance");
            }
            if gain_over_stronger_n == 0 {
                warning_tags.push("no_pair_gain_over_stronger_policy");
            }

            pair_rows.push(json!({
                "source_label": source_label,
                "source_report": source_report,
                "benchmark": benchmark,
                "task": task,
                "policy_a": policy_a,
                "policy_b": policy_b,
                "policy_label_ordering": POLICY_LABEL_ORDERING,
                "success_rule_provenance": success_rule,
                "success_rule_provenance_status": rule_status,
                "n_instances": n_instances,
                "n_witness_rows": n_instances,
                "a_success_n": a_success_n,
                "b_success_n": b_success_n,
                "a_success_rate": if n_instances > 0 { Some(a_success_n as f64 / nf) } else { None },
                "b_success_rate": if n_instances > 0 { Some(b_success_n as f64 / nf) } else { None },
                "n11_both_success": n11,
                "n10_a_only_success": n10,
                "n01_b_only_success": n01,
                "n00_both_fail": n00,
                "union_success_n": union_success_n,
                "union_success_rate": if n_instances > 0 { Some(union_success_n as f64 / nf) } else { None },
                "gain_over_stronger_n": gain_over_stronger_n,
                "gain_over_stronger_rate": if n_instances > 0 { Some(gain_over_stronger_n as f64 / nf) } else { None },
                "balanced_complementarity_n": balanced_n,
                "balanced_complementarity_rate": if n_instances > 0 { Some(balanced_n as f64 / nf) } else { None },
                "raw_success_discordance_n": raw_success_discordance_n,
                "raw_success_discordance_rate": if n_instances > 0 { Some(raw_success_discordance_n as f64 / nf) } else { None },
                "method": "observed_pair_success_complementarity_2x2",
                "warning_tags": warning_tags,
                "witnesses": {
                    "both_success": { "n": n11, "sample_instance_ids": both_success.iter().take(10).copied().collect::<Vec<_>>() },
                    "a_only_success": { "n": n10, "sample_instance_ids": a_only.iter().take(10).copied().collect::<Vec<_>>() },
                    "b_only_success": { "n": n01, "sample_instance_ids": b_only.iter().take(10).copied().collect::<Vec<_>>() },
                    "both_fail": { "n": n00, "sample_instance_ids": both_fail.iter().take(10).copied().collect::<Vec<_>>() },
                },
                "claim_boundary": SET_COVERAGE_CLAIM_BOUNDARY,
            }));

            n_witnesses += n11 + n10 + n01 + n00;
            if let Some(writer) = witness_writer.as_deref_mut() {
                for (cat, ids) in [
                    ("both_success", &both_success),
                    ("a_only_success", &a_only),
                    ("b_only_success", &b_only),
                    ("both_fail", &both_fail),
                ] {
                    for &iid in ids {
                        let wrow = PairWitnessRow {
                            artifact: "pair_complementarity",
                            benchmark,
                            category: cat,
                            instance_id: iid,
                            policy_a,
                            policy_b,
                            source_label,
                            source_report,
                            task,
                        };
                        serde_json::to_writer(&mut *writer, &wrow)
                            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
                        writer
                            .write_all(b"\n")
                            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
                    }
                }
            }
        }
    }
    Ok(n_witnesses)
}

/// Deterministic greedy max-marginal set-coverage trajectory (`nemhauser-wolsey-fisher-1978-submodular-maximization`).
/// Descriptive only; does not certify global fixed-`k` optimality.
fn build_panel_greedy<W: Write>(
    panel_key: &PanelKey,
    by_instance: &BTreeMap<String, BTreeMap<String, bool>>,
    success_rule: &str,
    greedy_rows: &mut Vec<Value>,
    mut witness_writer: Option<&mut W>,
) -> Result<usize, String> {
    let (source_label, source_report, benchmark, task) = panel_key;
    let instance_order: Vec<&String> = by_instance.keys().collect();
    let policy_order: Vec<String> = by_instance
        .values()
        .next()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    let n_instances = instance_order.len();
    let n_policies = policy_order.len();
    let nf = n_instances as f64;
    let rule_status = if success_rule == SUCCESS_RULE_NOT_EMBEDDED {
        "not_embedded"
    } else {
        "embedded_in_instance_matrix"
    };

    let mut masks: Vec<BitSet> = (0..n_policies).map(|_| BitSet::new(n_instances)).collect();
    for (inst_idx, iid) in instance_order.iter().enumerate() {
        let cells = &by_instance[*iid];
        for (p_idx, policy) in policy_order.iter().enumerate() {
            if cells[policy] {
                masks[p_idx].set(inst_idx);
            }
        }
    }
    let total_counts: Vec<usize> = masks.iter().map(|m| m.count_ones()).collect();

    let mut covered = BitSet::new(n_instances);
    let mut used = vec![false; n_policies];
    let mut selected: Vec<String> = Vec::with_capacity(n_policies);
    let mut n_witnesses = 0usize;

    for k in 1..=n_policies {
        let before_count = covered.count_ones();
        let mut best_gain = 0usize;
        let mut best_total = 0usize;
        let mut best_idx = usize::MAX;
        let mut gains = vec![0usize; n_policies];

        for p_idx in 0..n_policies {
            if used[p_idx] {
                continue;
            }
            let gain = masks[p_idx].count_and_not(&covered);
            gains[p_idx] = gain;
            let total = total_counts[p_idx];
            if best_idx == usize::MAX
                || gain > best_gain
                || (gain == best_gain && total > best_total)
                || (gain == best_gain && total == best_total && p_idx < best_idx)
            {
                best_gain = gain;
                best_total = total;
                best_idx = p_idx;
            }
        }

        let greedy_tied_policies: Vec<String> = (0..n_policies)
            .filter(|&p_idx| !used[p_idx] && gains[p_idx] == best_gain)
            .map(|p_idx| policy_order[p_idx].clone())
            .collect();

        let policy_added = policy_order[best_idx].clone();
        let mut newly_covered: Vec<&str> = Vec::with_capacity(best_gain);
        for (inst_idx, iid) in instance_order.iter().enumerate() {
            if masks[best_idx].contains(inst_idx) && !covered.contains(inst_idx) {
                newly_covered.push(iid.as_str());
            }
        }

        covered.union_with(&masks[best_idx]);
        used[best_idx] = true;
        selected.push(policy_added.clone());

        let mut residual_failure: Vec<&str> = Vec::new();
        for (inst_idx, iid) in instance_order.iter().enumerate() {
            if !covered.contains(inst_idx) {
                residual_failure.push(iid.as_str());
            }
        }

        let marginal_gain_count = newly_covered.len();
        let coverage_count = covered.count_ones();
        let saturation_status = if marginal_gain_count > 0 {
            "adds_new_coverage"
        } else if before_count == n_instances {
            "already_saturated_before_step"
        } else {
            "no_new_coverage_uncovered_instances_remain"
        };

        greedy_rows.push(json!({
            "source_label": source_label,
            "source_report": source_report,
            "benchmark": benchmark,
            "task": task,
            "k": k,
            "policy_added": policy_added,
            "selected_policies": selected,
            "success_rule_provenance": success_rule,
            "success_rule_provenance_status": rule_status,
            "n_instances": n_instances,
            "n_policies": n_policies,
            "policy_added_success_n": total_counts[best_idx],
            "policy_added_success_rate": if n_instances > 0 { Some(total_counts[best_idx] as f64 / nf) } else { None },
            "marginal_gain_count": marginal_gain_count,
            "marginal_gain_rate": if n_instances > 0 { Some(marginal_gain_count as f64 / nf) } else { None },
            "greedy_marginal_gain_tie_count": greedy_tied_policies.len(),
            "greedy_tied_policies": greedy_tied_policies,
            "coverage_count": coverage_count,
            "coverage_rate": if n_instances > 0 { Some(coverage_count as f64 / nf) } else { None },
            "pi_hat_remaining_failure": if n_instances > 0 { Some(residual_failure.len() as f64 / nf) } else { None },
            "residual_failure_count": residual_failure.len(),
            "residual_failure_rate": if n_instances > 0 { Some(residual_failure.len() as f64 / nf) } else { None },
            "saturation_status": saturation_status,
            "method": "greedy_max_marginal_coverage",
            "greedy_tie_break": GREEDY_TIE_BREAK,
            "optimality_status": "greedy_not_globally_optimality_certified",
            "warning_tags": [
                "descriptive_observed_matrix",
                "post_selection_descriptive_not_confirmatory",
                "no_deployable_routing_claim",
                "no_cost_quality_claim",
                "greedy_not_globally_optimality_certified",
            ],
            "witnesses": {
                "newly_covered": { "n": newly_covered.len(), "sample_instance_ids": newly_covered.iter().take(10).copied().collect::<Vec<_>>() },
                "residual_failure": { "n": residual_failure.len(), "sample_instance_ids": residual_failure.iter().take(10).copied().collect::<Vec<_>>() },
            },
            "claim_boundary": SET_COVERAGE_CLAIM_BOUNDARY,
        }));

        n_witnesses += newly_covered.len() + residual_failure.len();
        if let Some(writer) = witness_writer.as_deref_mut() {
            for (cat, ids) in [
                ("newly_covered", &newly_covered),
                ("residual_failure", &residual_failure),
            ] {
                for &iid in ids {
                    let wrow = GreedyWitnessRow {
                        artifact: "greedy_coverage",
                        benchmark,
                        category: cat,
                        instance_id: iid,
                        k,
                        policy_added: &policy_added,
                        source_label,
                        source_report,
                        task,
                    };
                    serde_json::to_writer(&mut *writer, &wrow)
                        .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
                    writer
                        .write_all(b"\n")
                        .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
                }
            }
        }
    }
    Ok(n_witnesses)
}

/// Exhaustive fixed-`k` (`k = 3`) maximum union-coverage search over `C(n_policies, k)` subsets
/// bounded by `max_exact_combinations`, certifying global optimality within the observed panel.
fn build_panel_exact_k<W: Write>(
    panel_key: &PanelKey,
    by_instance: &BTreeMap<String, BTreeMap<String, bool>>,
    success_rule: &str,
    exact_k_values: &[usize],
    max_exact_combinations: usize,
    exact_k_rows: &mut Vec<Value>,
    mut witness_writer: Option<&mut W>,
) -> Result<usize, String> {
    if exact_k_values.is_empty() {
        return Ok(0);
    }
    let (source_label, source_report, benchmark, task) = panel_key;
    let instance_order: Vec<&String> = by_instance.keys().collect();
    let policy_order: Vec<String> = by_instance
        .values()
        .next()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    let n_instances = instance_order.len();
    let n_policies = policy_order.len();
    let nf = n_instances as f64;
    let rule_status = if success_rule == SUCCESS_RULE_NOT_EMBEDDED {
        "not_embedded"
    } else {
        "embedded_in_instance_matrix"
    };

    let mut masks: Vec<BitSet> = (0..n_policies).map(|_| BitSet::new(n_instances)).collect();
    for (inst_idx, iid) in instance_order.iter().enumerate() {
        let cells = &by_instance[*iid];
        for (p_idx, policy) in policy_order.iter().enumerate() {
            if cells[policy] {
                masks[p_idx].set(inst_idx);
            }
        }
    }
    let best_single_success_n = masks.iter().map(|m| m.count_ones()).max().unwrap_or(0);
    let mut n_witnesses = 0usize;

    for &k in exact_k_values {
        if n_policies < k {
            continue;
        }
        let n_combinations = n_choose_k(n_policies, k).ok_or_else(|| {
            format!("exact k={k} combination count overflowed for n_policies={n_policies}")
        })?;
        if n_combinations > max_exact_combinations {
            return Err(format!(
                "exact k={k} set-coverage requires {n_combinations} combinations, which exceeds --max-exact-combinations={max_exact_combinations}"
            ));
        }

        // k == 3 fast path (only supported k in v1)
        let mut best_union_n: isize = -1;
        let mut best_tie_count: usize = 0;
        let mut best_tuples: Vec<[usize; 3]> = Vec::new();

        for i in 0..n_policies {
            for j in (i + 1)..n_policies {
                for l in (j + 1)..n_policies {
                    let union_n = BitSet::count_union_3(&masks[i], &masks[j], &masks[l]) as isize;
                    if union_n > best_union_n {
                        best_union_n = union_n;
                        best_tie_count = 1;
                        best_tuples.clear();
                        best_tuples.push([i, j, l]);
                    } else if union_n == best_union_n {
                        best_tie_count += 1;
                        if best_tuples.len() < EXACT_K_MAX_EMITTED_TIES {
                            best_tuples.push([i, j, l]);
                        }
                    }
                }
            }
        }

        let best_union_usize = best_union_n.max(0) as usize;
        let tie_emission_status = if best_tie_count <= EXACT_K_MAX_EMITTED_TIES {
            "complete"
        } else {
            "truncated_to_1000_lexicographic_ties"
        };

        for tuple_idx in &best_tuples {
            let selected: Vec<String> =
                tuple_idx.iter().map(|&i| policy_order[i].clone()).collect();
            let mut combined = masks[tuple_idx[0]].clone();
            combined.union_with(&masks[tuple_idx[1]]);
            combined.union_with(&masks[tuple_idx[2]]);

            let mut covered: Vec<&str> = Vec::new();
            let mut residual_failure: Vec<&str> = Vec::new();
            for (inst_idx, iid) in instance_order.iter().enumerate() {
                if combined.contains(inst_idx) {
                    covered.push(iid.as_str());
                } else {
                    residual_failure.push(iid.as_str());
                }
            }

            let gain_over_best = best_union_usize - best_single_success_n;
            exact_k_rows.push(json!({
                "source_label": source_label,
                "source_report": source_report,
                "benchmark": benchmark,
                "task": task,
                "k": k,
                "selected_policies": selected,
                "policy_label_ordering": POLICY_LABEL_ORDERING,
                "success_rule_provenance": success_rule,
                "success_rule_provenance_status": rule_status,
                "n_instances": n_instances,
                "n_policies": n_policies,
                "n_combinations_evaluated": n_combinations,
                "exact_optimum_tie_count": best_tie_count,
                "exact_optimum_rows_emitted": best_tuples.len(),
                "tie_emission_status": tie_emission_status,
                "best_single_success_n": best_single_success_n,
                "best_single_success_rate": if n_instances > 0 { Some(best_single_success_n as f64 / nf) } else { None },
                "union_success_n": best_union_usize,
                "union_success_rate": if n_instances > 0 { Some(best_union_usize as f64 / nf) } else { None },
                "gain_over_best_single_n": gain_over_best,
                "gain_over_best_single_rate": if n_instances > 0 { Some(gain_over_best as f64 / nf) } else { None },
                "pi_hat_remaining_failure": if n_instances > 0 { Some(residual_failure.len() as f64 / nf) } else { None },
                "residual_failure_count": residual_failure.len(),
                "residual_failure_rate": if n_instances > 0 { Some(residual_failure.len() as f64 / nf) } else { None },
                "method": "exact_exhaustive_k_subset_coverage",
                "exact_k_tie_break": EXACT_K_TIE_BREAK,
                "optimality_status": "global_optimum_certified_within_observed_panel_and_fixed_k",
                "warning_tags": [
                    "descriptive_observed_matrix",
                    "post_selection_descriptive_not_confirmatory",
                    "no_deployable_routing_claim",
                    "no_cost_quality_claim",
                    "fixed_k_only",
                ],
                "witnesses": {
                    "covered": { "n": covered.len(), "sample_instance_ids": covered.iter().take(10).copied().collect::<Vec<_>>() },
                    "residual_failure": { "n": residual_failure.len(), "sample_instance_ids": residual_failure.iter().take(10).copied().collect::<Vec<_>>() },
                },
                "claim_boundary": SET_COVERAGE_CLAIM_BOUNDARY,
            }));

            n_witnesses += covered.len() + residual_failure.len();
            if let Some(writer) = witness_writer.as_deref_mut() {
                for (cat, ids) in [
                    ("covered", &covered),
                    ("residual_failure", &residual_failure),
                ] {
                    for &iid in ids {
                        let wrow = ExactKWitnessRow {
                            artifact: "exact_k_best",
                            benchmark,
                            category: cat,
                            instance_id: iid,
                            k,
                            selected_policies: &selected,
                            source_label,
                            source_report,
                            task,
                        };
                        serde_json::to_writer(&mut *writer, &wrow)
                            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
                        writer
                            .write_all(b"\n")
                            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
                    }
                }
            }
        }
    }
    Ok(n_witnesses)
}

/// Measure a fixed user-declared policy set's observed union coverage and unique per-policy
/// contributions without selection, argmax, or search.
///
/// Confirmatory status is fail-closed: same-panel reuse is labeled `in_sample_reuse_not_confirmatory`,
/// an undeclared selection panel is labeled `not_confirmatory_selection_panel_undeclared`, and
/// external-panel evaluation is conditional on user-asserted pre-declaration.
pub fn set_coverage_confirm(
    instance_matrix_paths: &[PathBuf],
    policies: &str,
    selection_panel: Option<&str>,
    source_root: Option<&Path>,
) -> Result<SetCoverageOutput, String> {
    if instance_matrix_paths.is_empty() {
        return Err(
            "set_coverage_confirm requires at least one instance-matrix.jsonl path".to_string(),
        );
    }
    let (declared_policies, provenance, set_source) = parse_declared_policies(policies)?;
    let (selection_panel_declared, confirmatory_status) =
        confirmatory_status_for(selection_panel, instance_matrix_paths);

    let labels = source_labels(instance_matrix_paths, source_root)
        .map_err(|e| remap_loader_error(&e, "set-coverage confirm", "set_coverage_confirm"))?;
    let (panels, success_rule_by_panel) = load_panels(instance_matrix_paths, &labels)
        .map_err(|e| remap_loader_error(&e, "set-coverage confirm", "set_coverage_confirm"))?;

    let mut warning_tags = vec![
        "declared_set_measurement_no_selection",
        "complete_panel_required",
        "confirmatory_only_if_set_predeclared",
        "no_deployable_routing_claim",
        "no_cost_quality_claim",
    ];
    if confirmatory_status != CONFIRMATORY_IF_SET_PREDECLARED {
        warning_tags.push(confirmatory_status);
    }

    let declaration = json!({
        "declared_policies": declared_policies,
        "n_declared_policies": declared_policies.len(),
        "declared_set_provenance": provenance,
        "declared_set_source": set_source,
        "selection_panel_declared": selection_panel_declared,
        "confirmatory_status": confirmatory_status,
        "predeclaration_basis": PREDECLARATION_BASIS,
    });

    let mut coverage_rows = Vec::new();
    let mut contribution_rows = Vec::new();
    let mut witness_rows = Vec::new();

    for (panel_key, by_instance) in &panels {
        let (source_label, source_report, benchmark, task) = panel_key;
        let success_rule = &success_rule_by_panel[panel_key];
        let rule_status = if success_rule == SUCCESS_RULE_NOT_EMBEDDED {
            "not_embedded"
        } else {
            "embedded_in_instance_matrix"
        };
        let panel_policies: BTreeSet<&String> =
            by_instance.values().next().unwrap().keys().collect();
        for p in &declared_policies {
            if !panel_policies.contains(p) {
                return Err(format!(
                    "set-coverage confirm declared policy {p:?} is not present in panel {panel_key:?}; the declared set must be measurable verbatim on the evaluated panel"
                ));
            }
        }
        let n_instances = by_instance.len();
        let nf = n_instances as f64;
        let mut covered = Vec::new();
        let mut residual_failure = Vec::new();
        for (iid, cells) in by_instance {
            if declared_policies.iter().any(|p| cells[p]) {
                covered.push(iid.clone());
            } else {
                residual_failure.push(iid.clone());
            }
        }

        coverage_rows.push(json!({
            "source_label": source_label,
            "source_report": source_report,
            "benchmark": benchmark,
            "task": task,
            "declared_policies": declared_policies,
            "n_declared_policies": declared_policies.len(),
            "declared_set_provenance": provenance,
            "declared_set_source": set_source,
            "selection_panel_declared": selection_panel_declared,
            "confirmatory_status": confirmatory_status,
            "success_rule_provenance": success_rule,
            "success_rule_provenance_status": rule_status,
            "n_instances": n_instances,
            "union_success_n": covered.len(),
            "union_success_rate": if n_instances > 0 { Some(covered.len() as f64 / nf) } else { None },
            "pi_hat_remaining_failure": if n_instances > 0 { Some(residual_failure.len() as f64 / nf) } else { None },
            "residual_failure_count": residual_failure.len(),
            "residual_failure_rate": if n_instances > 0 { Some(residual_failure.len() as f64 / nf) } else { None },
            "method": "declared_set_union_coverage_measurement",
            "warning_tags": warning_tags,
            "witnesses": {
                "covered": { "n": covered.len(), "sample_instance_ids": covered.iter().take(10).cloned().collect::<Vec<_>>() },
                "residual_failure": { "n": residual_failure.len(), "sample_instance_ids": residual_failure.iter().take(10).cloned().collect::<Vec<_>>() },
            },
            "claim_boundary": SET_COVERAGE_CONFIRM_CLAIM_BOUNDARY,
        }));

        for (cat, ids) in [
            ("covered", &covered),
            ("residual_failure", &residual_failure),
        ] {
            for iid in ids {
                witness_rows.push(json!({
                    "source_label": source_label,
                    "source_report": source_report,
                    "benchmark": benchmark,
                    "task": task,
                    "artifact": "declared_set_coverage",
                    "category": cat,
                    "instance_id": iid,
                }));
            }
        }

        for (order_idx, policy) in declared_policies.iter().enumerate() {
            let mut policy_success = Vec::new();
            let mut unique_contrib = Vec::new();
            for (iid, cells) in by_instance {
                if cells[policy] {
                    policy_success.push(iid.clone());
                    let other_hit = declared_policies
                        .iter()
                        .any(|other| other != policy && cells[other]);
                    if !other_hit {
                        unique_contrib.push(iid.clone());
                    }
                }
            }
            contribution_rows.push(json!({
                "source_label": source_label,
                "source_report": source_report,
                "benchmark": benchmark,
                "task": task,
                "policy": policy,
                "declared_order_index": order_idx,
                "declared_policies": declared_policies,
                "confirmatory_status": confirmatory_status,
                "success_rule_provenance": success_rule,
                "success_rule_provenance_status": rule_status,
                "n_instances": n_instances,
                "success_n": policy_success.len(),
                "success_rate": if n_instances > 0 { Some(policy_success.len() as f64 / nf) } else { None },
                "unique_contribution_n": unique_contrib.len(),
                "unique_contribution_rate": if n_instances > 0 { Some(unique_contrib.len() as f64 / nf) } else { None },
                "method": "declared_set_per_policy_contribution",
                "witnesses": {
                    "policy_success": { "n": policy_success.len(), "sample_instance_ids": policy_success.iter().take(10).cloned().collect::<Vec<_>>() },
                    "unique_contribution": { "n": unique_contrib.len(), "sample_instance_ids": unique_contrib.iter().take(10).cloned().collect::<Vec<_>>() },
                },
                "claim_boundary": SET_COVERAGE_CONFIRM_CLAIM_BOUNDARY,
            }));
            for (cat, ids) in [
                ("policy_success", &policy_success),
                ("unique_contribution", &unique_contrib),
            ] {
                for iid in ids {
                    witness_rows.push(json!({
                        "source_label": source_label,
                        "source_report": source_report,
                        "benchmark": benchmark,
                        "task": task,
                        "artifact": "declared_set_contribution",
                        "policy": policy,
                        "category": cat,
                        "instance_id": iid,
                    }));
                }
            }
        }
    }

    let n_input_instance_rows: usize = panels.values().map(|m| m.len()).sum();
    let source_root_name = source_root
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    let report = json!({
        "schema_version": SET_COVERAGE_CONFIRM_SCHEMA_VERSION,
        "command": { "name": "set-coverage confirm" },
        "source": {
            "input_matrices": labels,
            "source_root": source_root_name,
            "success_rule_provenance": success_rule_provenance_summary(&success_rule_by_panel),
        },
        "declaration": declaration,
        "confirmatory_status": confirmatory_status,
        "assumptions": {
            "estimand": "observed union success coverage, residual failures, and per-policy contributions of a fixed user-declared policy set on exported complete instance-matrix panels",
            "sampling_unit": "instance_id",
            "basis": "identity-labeled policy_success cells from instance-matrix.jsonl",
            "panel_contract": "every row in a panel must carry the same complete policy_success boolean map",
            "success_rule": "inherits the upstream Telltail analysis success rule that produced instance-matrix.jsonl",
            "measurement_contract": "the declared policy set is fixed before evaluation: no selection, no argmax, no search over candidate sets is performed",
            "declared_policy_ordering": "declared_set_contributions rows follow the declared-set verbatim order; no leaderboard role is implied",
            "confirmatory_status_rule": "--selection-panel same or a path equal to an evaluated panel yields in_sample_reuse_not_confirmatory; an undeclared selection panel fails closed to not_confirmatory_selection_panel_undeclared; an external selection panel yields confirmatory_if_set_predeclared",
            "predeclaration": "external-panel evaluation is confirmatory only conditional on the declared set truly having been fixed before contact with the evaluated panel; Telltail records this as a user assertion and cannot verify it",
        },
        "operator_cost": {
            "n_input_instance_rows": n_input_instance_rows,
            "n_declared_policies": declared_policies.len(),
            "n_coverage_rows": coverage_rows.len(),
            "n_contribution_rows": contribution_rows.len(),
            "estimated_declared_instance_evaluations": n_input_instance_rows * declared_policies.len(),
            "n_witness_rows": witness_rows.len(),
        },
        "declared_set_coverage": coverage_rows,
        "declared_set_contributions": contribution_rows,
        "n_panels": panels.len(),
        "n_coverage_rows": coverage_rows.len(),
        "n_contribution_rows": contribution_rows.len(),
        "warning_tags": warning_tags,
        "claim_boundary": SET_COVERAGE_CONFIRM_CLAIM_BOUNDARY,
        "forbidden_interpretations": [
            "leaderboard ranking",
            "deployable router or model-selection policy",
            "out-of-sample guarantee beyond the evaluated panel",
            "causal effect of a policy",
            "cost-quality claim",
            "selection, argmax, or search over candidate policy sets",
            "verification that the declared set was truly predeclared",
        ],
    });

    Ok(SetCoverageOutput {
        report,
        witness_rows,
    })
}

fn parse_declared_policies(
    value: &str,
) -> Result<(Vec<String>, &'static str, Option<String>), String> {
    let stripped = value.trim();
    if stripped.is_empty() {
        return Err(
            "set-coverage confirm requires --policies to declare a non-empty policy set"
                .to_string(),
        );
    }
    if stripped.starts_with('[') {
        let payload = loads_no_nonfinite(stripped)
            .map_err(|e| format!("set-coverage confirm --policies inline JSON is invalid: {e}"))?;
        let list = declared_policy_list(&payload)?;
        return Ok((list, "user_declared_inline", None));
    }
    let path = Path::new(value);
    if path.is_file() {
        let text =
            fs::read_to_string(path).map_err(|e| format!("failed reading --policies file: {e}"))?;
        let payload = loads_no_nonfinite(&text).map_err(|e| {
            format!(
                "set-coverage confirm --policies file {} is invalid JSON: {e}",
                path.file_name().unwrap_or_default().to_string_lossy()
            )
        })?;
        let inner = if let Some(obj) = payload.as_object() {
            obj.get("policies").unwrap_or(&Value::Null)
        } else {
            &payload
        };
        let list = declared_policy_list(inner)?;
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string());
        return Ok((list, "user_declared_file", fname));
    }
    let items: Vec<Value> = value
        .split(',')
        .map(|s| Value::String(s.trim().to_string()))
        .collect();
    let list = declared_policy_list(&Value::Array(items))?;
    Ok((list, "user_declared_inline", None))
}

fn declared_policy_list(payload: &Value) -> Result<Vec<String>, String> {
    let Some(arr) = payload.as_array() else {
        return Err(
            "set-coverage confirm requires a non-empty declared policy list (comma-separated labels, an inline JSON list, or a JSON file with a top-level list or {\"policies\": [...]})"
                .to_string(),
        );
    };
    if arr.is_empty() {
        return Err("set-coverage confirm requires a non-empty declared policy list".to_string());
    }
    let mut declared = Vec::with_capacity(arr.len());
    let mut seen = BTreeSet::new();
    let mut dupes = BTreeSet::new();
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(
                "set-coverage confirm declared policy labels must be non-empty strings".to_string(),
            );
        };
        if s.is_empty() {
            return Err(
                "set-coverage confirm declared policy labels must be non-empty strings".to_string(),
            );
        }
        if !seen.insert(s.to_string()) {
            dupes.insert(s.to_string());
        }
        declared.push(s.to_string());
    }
    if !dupes.is_empty() {
        let list: Vec<String> = dupes.into_iter().collect();
        return Err(format!(
            "set-coverage confirm refuses duplicate declared policy labels: {}",
            list.join(", ")
        ));
    }
    Ok(declared)
}

fn confirmatory_status_for(
    selection_panel: Option<&str>,
    instance_matrix_paths: &[PathBuf],
) -> (String, &'static str) {
    let Some(sp) = selection_panel else {
        return (
            "undeclared".to_string(),
            NOT_CONFIRMATORY_SELECTION_PANEL_UNDECLARED,
        );
    };
    if sp == "same" {
        return ("same".to_string(), IN_SAMPLE_REUSE_NOT_CONFIRMATORY);
    }
    let declared_path = Path::new(sp);
    let fname = declared_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(sp)
        .to_string();
    let resolved_decl = fs::canonicalize(declared_path).ok();
    let evaluated: Vec<PathBuf> = instance_matrix_paths
        .iter()
        .filter_map(|p| fs::canonicalize(p).ok())
        .collect();
    if let Some(rd) = resolved_decl
        && evaluated.contains(&rd)
    {
        return (fname, IN_SAMPLE_REUSE_NOT_CONFIRMATORY);
    }
    (fname, CONFIRMATORY_IF_SET_PREDECLARED)
}

fn remap_loader_error(msg: &str, cli_name: &str, fn_name: &str) -> String {
    msg.replace("paired-discordance scan", cli_name)
        .replace("paired_discordance_scan", fn_name)
        .replace("paired-discordance public", "set-coverage public")
}

fn write_set_coverage_report_and_csvs(out_dir: &Path, report: &Value) -> Result<(), String> {
    if let Some(reason) = scan_public_value("set-coverage summary", report) {
        return Err(format!("refusing to write set-coverage summary: {reason}"));
    }
    fs::write(out_dir.join("summary.json"), render_report_json(report)?)
        .map_err(|e| format!("failed writing summary.json: {e}"))?;

    let empty = Vec::new();
    let pairs = report
        .get("pair_complementarity")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    write_csv(
        &out_dir.join("pair-complementarity.csv"),
        PAIR_COMPLEMENTARITY_FIELDS,
        pairs,
    )?;

    let mut sort_fields = Vec::with_capacity(PAIR_COMPLEMENTARITY_FIELDS.len() + 1);
    sort_fields.push("pair_sort_view");
    sort_fields.extend_from_slice(PAIR_COMPLEMENTARITY_FIELDS);

    let by_union = pair_sort_view_rows(
        pairs,
        "union_success_rate_desc",
        "union_success_rate",
        "union_success_n",
    );
    write_csv(
        &out_dir.join("pair-complementarity-by-union.csv"),
        &sort_fields,
        &by_union,
    )?;

    let by_balanced = pair_sort_view_rows(
        pairs,
        "balanced_complementarity_rate_desc",
        "balanced_complementarity_rate",
        "balanced_complementarity_n",
    );
    write_csv(
        &out_dir.join("pair-complementarity-by-balanced.csv"),
        &sort_fields,
        &by_balanced,
    )?;

    let greedy = report
        .get("greedy_coverage")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    write_csv(
        &out_dir.join("greedy-coverage.csv"),
        GREEDY_COVERAGE_FIELDS,
        greedy,
    )?;

    let exact_k = report
        .get("exact_k_best")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    write_csv(
        &out_dir.join("exact-k-best.csv"),
        EXACT_K_BEST_FIELDS,
        exact_k,
    )?;
    Ok(())
}

pub fn write_set_coverage_outputs(
    out_dir: &Path,
    output: &SetCoverageOutput,
) -> Result<(), String> {
    if let Some(reason) = scan_public_value("set-coverage summary", &output.report) {
        return Err(format!("refusing to write set-coverage summary: {reason}"));
    }
    for (idx, row) in output.witness_rows.iter().enumerate() {
        if let Some(reason) = scan_public_value(&format!("set-coverage witnesses[{idx}]"), row) {
            return Err(format!(
                "refusing to write set-coverage witnesses: {reason}"
            ));
        }
    }

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating {}: {e}", out_dir.display()))?;
    write_set_coverage_report_and_csvs(out_dir, &output.report)?;

    let mut wf = BufWriter::with_capacity(
        64 * 1024,
        File::create(out_dir.join("witnesses.jsonl"))
            .map_err(|e| format!("failed creating witnesses.jsonl: {e}"))?,
    );
    for row in &output.witness_rows {
        writeln!(wf, "{}", render_compact_sorted_json(row))
            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
    }
    wf.flush()
        .map_err(|e| format!("failed flushing witnesses.jsonl: {e}"))?;

    Ok(())
}

pub fn write_set_coverage_confirm_outputs(
    out_dir: &Path,
    output: &SetCoverageOutput,
) -> Result<(), String> {
    if let Some(reason) = scan_public_value("set-coverage confirm summary", &output.report) {
        return Err(format!(
            "refusing to write set-coverage confirm summary: {reason}"
        ));
    }
    let witness_val = Value::Array(output.witness_rows.clone());
    if let Some(reason) = scan_public_value("set-coverage confirm witnesses", &witness_val) {
        return Err(format!(
            "refusing to write set-coverage confirm witnesses: {reason}"
        ));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating {}: {e}", out_dir.display()))?;
    fs::write(
        out_dir.join("summary.json"),
        render_report_json(&output.report)?,
    )
    .map_err(|e| format!("failed writing summary.json: {e}"))?;
    let empty = Vec::new();
    write_csv(
        &out_dir.join("declared-set-coverage.csv"),
        DECLARED_SET_COVERAGE_FIELDS,
        output
            .report
            .get("declared_set_coverage")
            .and_then(|v| v.as_array())
            .unwrap_or(&empty),
    )?;
    write_csv(
        &out_dir.join("declared-set-contributions.csv"),
        DECLARED_SET_CONTRIBUTION_FIELDS,
        output
            .report
            .get("declared_set_contributions")
            .and_then(|v| v.as_array())
            .unwrap_or(&empty),
    )?;
    let mut wf = File::create(out_dir.join("witnesses.jsonl"))
        .map_err(|e| format!("failed creating witnesses.jsonl: {e}"))?;
    for row in &output.witness_rows {
        writeln!(wf, "{}", render_compact_sorted_json(row))
            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
    }
    Ok(())
}

fn pair_sort_view_rows(
    rows: &[Value],
    sort_view: &str,
    rate_field: &str,
    count_field: &str,
) -> Vec<Value> {
    let mut cloned: Vec<Value> = rows.to_vec();
    cloned.sort_by(|a, b| {
        let ra = a
            .get(rate_field)
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NEG_INFINITY);
        let rb = b
            .get(rate_field)
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NEG_INFINITY);
        let ca = a.get(count_field).and_then(|v| v.as_i64()).unwrap_or(-1);
        let cb = b.get(count_field).and_then(|v| v.as_i64()).unwrap_or(-1);
        rb.total_cmp(&ra)
            .then_with(|| cb.cmp(&ca))
            .then_with(|| str_key(a, "source_label").cmp(str_key(b, "source_label")))
            .then_with(|| str_key(a, "benchmark").cmp(str_key(b, "benchmark")))
            .then_with(|| str_key(a, "task").cmp(str_key(b, "task")))
            .then_with(|| str_key(a, "policy_a").cmp(str_key(b, "policy_a")))
            .then_with(|| str_key(a, "policy_b").cmp(str_key(b, "policy_b")))
    });
    for row in &mut cloned {
        if let Some(obj) = row.as_object_mut() {
            obj.insert(
                "pair_sort_view".to_string(),
                Value::String(sort_view.to_string()),
            );
        }
    }
    cloned
}

fn str_key<'a>(v: &'a Value, field: &str) -> &'a str {
    v.get(field).and_then(|x| x.as_str()).unwrap_or("")
}

fn write_csv(path: &Path, fields: &[&str], rows: &[Value]) -> Result<(), String> {
    let mut writer = csv::Writer::from_path(path)
        .map_err(|e| format!("failed creating {}: {e}", path.display()))?;
    writer
        .write_record(fields)
        .map_err(|e| format!("failed writing CSV header: {e}"))?;
    for row in rows {
        let record: Vec<String> = fields
            .iter()
            .map(|&field| csv_cell(row.get(field).unwrap_or(&Value::Null)))
            .collect();
        writer
            .write_record(&record)
            .map_err(|e| format!("failed writing CSV row: {e}"))?;
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing CSV: {e}"))?;
    Ok(())
}
