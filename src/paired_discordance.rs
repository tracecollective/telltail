//! Paired-discordance scans over exported instance-matrix panels.

use crate::contracts::{
    csv_cell, loads_no_nonfinite, locator_reason, render_compact_sorted_json, render_report_json,
    scan_public_value,
};
use crate::intervals::{exact_binomial_two_sided_log_pvalue, exact_binomial_two_sided_pvalue};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const PAIRED_DISCORDANCE_SCHEMA_VERSION: &str = "telltail.paired_discordance.v1";
pub const PAIRED_DISCORDANCE_CLAIM_BOUNDARY: &str = "exploratory paired row-level discordance scan; not a leaderboard, causal claim, trajectory claim, cost-quality/deployable-routing claim, equivalence proof, or independent sign-flip corroboration";
pub const REFERENCE_ORACLE: &str = "scipy.stats.binomtest(min(n10,n01), n10+n01, p=0.5).pvalue";
pub const DYNAMIC_STATUS: &str = "not_declared";
pub const ROW_EXCHANGEABILITY_ASSUMPTION: &str = "McNemar/Holm p-values treat matched instance_id rows within each panel as exchangeable sampling units; repeated traces or trajectories require a declared blocking/trajectory dynamic";
pub const POLICY_LABEL_ORDERING: &str = "policy_a and policy_b are lexicographically sorted policy labels; no baseline/candidate/treatment/control role is implied";
pub const SUCCESS_RULE_NOT_EMBEDDED: &str = "not_embedded_in_instance_matrix";

pub const PAIRED_DISCORDANCE_WARNING_TAGS: &[&str] = &[
    "exploratory_scan",
    "paired_row_evidence_only",
    "conditional_on_observed_discordants",
    "p1_not_equivalence",
    "no_trajectory_claim",
    "no_cost_quality_claim",
    "holm_family_is_all_emitted_policy_pairs",
    "exact_mcnemar_equals_sign_flip_reference_not_independent_corroboration",
];

pub const COMPARISON_FIELDS: &[&str] = &[
    "source_label",
    "source_report",
    "benchmark",
    "task",
    "policy_a",
    "policy_b",
    "policy_label_ordering",
    "dynamic_status",
    "row_exchangeability_assumption",
    "success_rule_provenance",
    "success_rule_provenance_status",
    "n_instances",
    "n_witness_rows",
    "a_success_n",
    "b_success_n",
    "a_success_rate",
    "b_success_rate",
    "rate_diff_a_minus_b",
    "a_only_success_rate",
    "b_only_success_rate",
    "discordance_rate",
    "p_b_fails_given_a_succeeds",
    "p_b_fails_given_a_succeeds_denominator",
    "p_b_fails_given_a_succeeds_status",
    "p_b_succeeds_given_a_fails",
    "p_b_succeeds_given_a_fails_denominator",
    "p_b_succeeds_given_a_fails_status",
    "p_a_fails_given_b_succeeds",
    "p_a_fails_given_b_succeeds_denominator",
    "p_a_fails_given_b_succeeds_status",
    "p_a_succeeds_given_b_fails",
    "p_a_succeeds_given_b_fails_denominator",
    "p_a_succeeds_given_b_fails_status",
    "matched_pair_discordant_odds_ratio_a_over_b",
    "matched_pair_discordant_odds_ratio_status",
    "n11_both_success",
    "n10_a_only_success",
    "n01_b_only_success",
    "n00_both_fail",
    "discordant_n",
    "mcnemar_exact_p_two_sided",
    "mcnemar_exact_log_p_two_sided",
    "sign_flip_exact_p_two_sided",
    "sign_flip_exact_log_p_two_sided",
    "holm_fwer_p",
    "holm_fwer_log_p",
    "p_value_status",
    "method",
    "reference_oracle",
    "holm_family",
    "warning_tags",
    "claim_boundary",
];

/// `(source_label, source_report, benchmark, task)`
pub type PanelKey = (String, String, String, String);
/// `instance_id -> (policy -> success)`
pub type PanelMap = BTreeMap<PanelKey, BTreeMap<String, BTreeMap<String, bool>>>;

/// Return the exact two-sided McNemar p-value over discordant pairs `(a_only_success, b_only_success)`.
///
/// Conditions on `n_discordant = a_only_success + b_only_success` and tests `Binomial(n_discordant, 0.5)`
/// under the symmetry null; returns `None` when `n_discordant == 0`.
///
/// # References
/// - `mcnemar-1947`: Quinn McNemar (1947), "Note on the Sampling Error of the Difference between
///   Correlated Proportions or Percentages", *Psychometrika* 12(2):153–157,
///   <https://doi.org/10.1007/BF02295996>.
/// - Differential oracle: `scipy.stats.binomtest(min(n10, n01), n10 + n01, p=0.5).pvalue`.
pub fn exact_mcnemar_pvalue(a_only_success: usize, b_only_success: usize) -> Option<f64> {
    let discordant = a_only_success + b_only_success;
    if discordant == 0 {
        return None;
    }
    let k = a_only_success.min(b_only_success);
    exact_binomial_two_sided_pvalue(k, discordant, 0.5).ok()
}

/// Return the natural log of the exact two-sided McNemar p-value over discordant pairs,
/// preserving evidence scale when the finite exact p-value underflows IEEE 754 `f64` to `0.0`.
///
/// # References
/// - `mcnemar-1947`: Quinn McNemar (1947), *Psychometrika* 12(2):153–157,
///   <https://doi.org/10.1007/BF02295996>.
pub fn exact_mcnemar_log_pvalue(a_only_success: usize, b_only_success: usize) -> Option<f64> {
    let discordant = a_only_success + b_only_success;
    if discordant == 0 {
        return None;
    }
    let k = a_only_success.min(b_only_success);
    exact_binomial_two_sided_log_pvalue(k, discordant, 0.5).ok()
}

/// Return Holm sequentially-rejective FWER-adjusted p-values in original index order.
///
/// For `m` hypotheses sorted in ascending p-value order `p_(1) <= ... <= p_(m)`, computes
/// `p_adj,(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))`.
///
/// # References
/// - `holm-1979-sequentially-rejective`: Sture Holm (1979), "A Simple Sequentially Rejective
///   Multiple Test Procedure", *Scandinavian Journal of Statistics* 6(2):65–70,
///   <https://www.jstor.org/stable/4615733>.
/// - Differential oracle: `statsmodels.stats.multitest.multipletests(method="holm")`.
pub fn holm_adjusted_pvalues(pvalues: &[f64]) -> Result<Vec<f64>, String> {
    for &v in pvalues {
        if !v.is_finite() {
            return Err(format!("Holm p-values must be finite numbers, got {v:?}"));
        }
        if !(0.0..=1.0).contains(&v) {
            return Err(format!("Holm p-values must be in [0, 1], got {v:?}"));
        }
    }
    let m = pvalues.len();
    let mut indexed: Vec<(usize, f64)> = pvalues.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut adjusted = vec![1.0_f64; m];
    let mut running_max = 0.0_f64;
    for (rank_zero, (orig_idx, p)) in indexed.into_iter().enumerate() {
        let rank = rank_zero + 1;
        let candidate = (p * (m - rank + 1) as f64).min(1.0);
        if candidate > running_max {
            running_max = candidate;
        }
        adjusted[orig_idx] = running_max;
    }
    Ok(adjusted)
}

/// Return natural-log Holm sequentially-rejective FWER-adjusted p-values in original index order,
/// using `log_p_(j) + ln(m - j + 1)` clamped at `0.0` so underflowed p-values retain log-scale ordering.
///
/// # References
/// - `holm-1979-sequentially-rejective`: Sture Holm (1979), *Scandinavian Journal of Statistics*
///   6(2):65–70, <https://www.jstor.org/stable/4615733>.
pub fn holm_adjusted_log_pvalues(pvalues: &[f64], log_pvalues: &[f64]) -> Result<Vec<f64>, String> {
    if pvalues.len() != log_pvalues.len() {
        return Err("pvalues and log_pvalues must have the same length".to_string());
    }
    let m = pvalues.len();
    let mut ordered: Vec<(usize, f64, f64)> = pvalues
        .iter()
        .copied()
        .zip(log_pvalues.iter().copied())
        .enumerate()
        .map(|(i, (p, lp))| (i, p, lp))
        .collect();
    ordered.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut adjusted = vec![0.0_f64; m];
    let mut running_log = f64::NEG_INFINITY;
    for (rank_zero, (orig_idx, _p, log_p)) in ordered.into_iter().enumerate() {
        let rank = rank_zero + 1;
        let candidate_log = (log_p + ((m - rank + 1) as f64).ln()).min(0.0);
        if candidate_log > running_log {
            running_log = candidate_log;
        }
        adjusted[orig_idx] = running_log;
    }
    Ok(adjusted)
}

pub fn source_labels(paths: &[PathBuf], source_root: Option<&Path>) -> Result<Vec<String>, String> {
    let resolved_root = match source_root {
        Some(r) => {
            let abs = fs::canonicalize(r)
                .map_err(|e| format!("failed to resolve --source-root {}: {e}", r.display()))?;
            if abs.parent().is_none() {
                return Err(
                    "--source-root must be a case-study or report root, not the filesystem root; using '/' would leak machine-local path structure into source labels"
                        .to_string(),
                );
            }
            Some(abs)
        }
        None => None,
    };

    let mut labels = Vec::with_capacity(paths.len());
    for path in paths {
        let label = match &resolved_root {
            None => path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| format!("invalid path: {}", path.display()))?
                .to_string(),
            Some(root) => {
                let abs = fs::canonicalize(path)
                    .map_err(|e| format!("failed to resolve {}: {e}", path.display()))?;
                let rel = abs.strip_prefix(root).map_err(|_| {
                    format!(
                        "input matrix {} is not under --source-root {}",
                        path.display(),
                        root.display()
                    )
                })?;
                rel.to_string_lossy().replace('\\', "/")
            }
        };
        if label.is_empty() || label.starts_with("../") || label.starts_with('/') {
            return Err(format!(
                "unsafe source label derived for {}: {label:?}",
                path.display()
            ));
        }
        labels.push(label);
    }

    let mut seen = BTreeSet::new();
    let mut dupes = BTreeSet::new();
    for l in &labels {
        if !seen.insert(l.clone()) {
            dupes.insert(l.clone());
        }
    }
    if !dupes.is_empty() {
        let list: Vec<String> = dupes.into_iter().collect();
        return Err(format!(
            "paired-discordance scan requires unique source labels; pass --source-root or unique paths (duplicates: {})",
            list.join(", ")
        ));
    }
    Ok(labels)
}

pub fn load_panels(
    paths: &[PathBuf],
    labels: &[String],
) -> Result<(PanelMap, BTreeMap<PanelKey, String>), String> {
    let mut panels: PanelMap = BTreeMap::new();
    let mut success_rules: BTreeMap<PanelKey, BTreeSet<String>> = BTreeMap::new();

    for (path, source_label) in paths.iter().zip(labels.iter()) {
        let file =
            File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = BufReader::new(file);
        for (idx, line_res) in reader.lines().enumerate() {
            let lineno = idx + 1;
            let line =
                line_res.map_err(|e| format!("failed reading {}:{lineno}: {e}", path.display()))?;
            let stripped = line.trim();
            if stripped.is_empty() {
                continue;
            }
            let payload = loads_no_nonfinite(stripped).map_err(|e| {
                format!(
                    "invalid instance-matrix row at {}:{lineno}: {e}",
                    path.display()
                )
            })?;
            let Some(obj) = payload.as_object() else {
                return Err(format!(
                    "invalid instance-matrix row at {}:{lineno}: row must be a JSON object",
                    path.display()
                ));
            };
            let source_report = required_text(obj, "source_report", path, lineno)?;
            let benchmark = required_text(obj, "benchmark", path, lineno)?;
            let task = required_text(obj, "task", path, lineno)?;
            let instance_id = required_text(obj, "instance_id", path, lineno)?;
            let policy_success = parse_policy_success(obj.get("policy_success"), path, lineno)?;
            let success_rule = optional_success_rule(obj, path, lineno)?;

            let panel_key = (source_label.clone(), source_report, benchmark, task);
            let panel = panels.entry(panel_key.clone()).or_default();
            if panel.contains_key(&instance_id) {
                return Err(format!(
                    "paired_discordance_scan requires one row per panel instance; duplicate instance_id {instance_id:?} in panel {panel_key:?}"
                ));
            }
            panel.insert(instance_id, policy_success);
            success_rules
                .entry(panel_key)
                .or_default()
                .insert(success_rule);
        }
    }

    validate_complete_panels(&panels)?;

    let mut success_rule_by_panel = BTreeMap::new();
    for (panel_key, rules) in success_rules {
        if rules.len() != 1 {
            let list: Vec<String> = rules.into_iter().collect();
            return Err(format!(
                "paired_discordance_scan requires a single success_rule provenance per panel: panel {panel_key:?} has {list:?}"
            ));
        }
        success_rule_by_panel.insert(panel_key, rules.into_iter().next().unwrap());
    }

    Ok((panels, success_rule_by_panel))
}

fn required_text(
    obj: &Map<String, Value>,
    field: &str,
    path: &Path,
    lineno: usize,
) -> Result<String, String> {
    match obj.get(field) {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        _ => Err(format!(
            "invalid instance-matrix row at {}:{lineno}: {field} must be a non-empty string",
            path.display()
        )),
    }
}

fn parse_policy_success(
    raw: Option<&Value>,
    path: &Path,
    lineno: usize,
) -> Result<BTreeMap<String, bool>, String> {
    let owned: Value;
    let val = match raw {
        Some(Value::String(s)) => {
            owned = loads_no_nonfinite(s).map_err(|e| {
                format!("invalid policy_success at {}:{lineno}: {e}", path.display())
            })?;
            &owned
        }
        Some(v) => v,
        None => {
            return Err(format!(
                "invalid policy_success at {}:{lineno}: policy_success must be a non-empty JSON object",
                path.display()
            ));
        }
    };
    let Some(obj) = val.as_object() else {
        return Err(format!(
            "invalid policy_success at {}:{lineno}: policy_success must be a non-empty JSON object",
            path.display()
        ));
    };
    if obj.is_empty() {
        return Err(format!(
            "invalid policy_success at {}:{lineno}: policy_success must be a non-empty JSON object",
            path.display()
        ));
    }
    let mut out = BTreeMap::new();
    for (policy, v) in obj {
        if policy.is_empty() {
            return Err(format!(
                "invalid policy_success at {}:{lineno}: policy names must be non-empty strings",
                path.display()
            ));
        }
        let Some(b) = v.as_bool() else {
            return Err(format!(
                "invalid policy_success at {}:{lineno}: policy {policy:?} must map to a boolean",
                path.display()
            ));
        };
        out.insert(policy.clone(), b);
    }
    Ok(out)
}

fn optional_success_rule(
    obj: &Map<String, Value>,
    path: &Path,
    lineno: usize,
) -> Result<String, String> {
    match obj.get("success_rule") {
        None | Some(Value::Null) => Ok(SUCCESS_RULE_NOT_EMBEDDED.to_string()),
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        _ => Err(format!(
            "invalid instance-matrix row at {}:{lineno}: success_rule must be a non-empty string",
            path.display()
        )),
    }
}

fn validate_complete_panels(panels: &PanelMap) -> Result<(), String> {
    if panels.is_empty() {
        return Err(
            "paired_discordance_scan requires at least one instance-matrix row".to_string(),
        );
    }
    for (panel_key, by_instance) in panels {
        let mut policy_sets: BTreeSet<Vec<String>> = BTreeSet::new();
        for ps in by_instance.values() {
            policy_sets.insert(ps.keys().cloned().collect());
        }
        if policy_sets.len() != 1 {
            return Err(format!(
                "paired_discordance_scan requires a complete policy_success panel: panel {panel_key:?} has inconsistent policy maps {policy_sets:?}"
            ));
        }
        let policy_set = policy_sets.into_iter().next().unwrap();
        if policy_set.len() < 2 {
            return Err(format!(
                "paired_discordance_scan requires a complete policy_success panel with at least two policies: panel {panel_key:?} has policies {policy_set:?}"
            ));
        }
    }
    Ok(())
}

pub fn success_rule_provenance_summary(
    success_rule_by_panel: &BTreeMap<PanelKey, String>,
) -> Value {
    let values: Vec<String> = success_rule_by_panel
        .values()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let status = if values.len() == 1 && values[0] == SUCCESS_RULE_NOT_EMBEDDED {
        "not_embedded"
    } else if values.iter().any(|v| v == SUCCESS_RULE_NOT_EMBEDDED) {
        "mixed"
    } else {
        "embedded_in_instance_matrix"
    };
    json!({
        "status": status,
        "values": values,
    })
}

struct ConditionalRate {
    value: Option<f64>,
    denominator: usize,
    status: &'static str,
}

fn conditional_rate(numerator: usize, denominator: usize) -> ConditionalRate {
    if denominator == 0 {
        return ConditionalRate {
            value: None,
            denominator: 0,
            status: "undefined_zero_denominator",
        };
    }
    let status = if denominator < 10 {
        "computed_thin_denominator"
    } else {
        "computed"
    };
    ConditionalRate {
        value: Some(numerator as f64 / denominator as f64),
        denominator,
        status,
    }
}

fn matched_pair_odds_ratio(n10: usize, n01: usize) -> (Option<f64>, &'static str) {
    if n10 == 0 && n01 == 0 {
        (None, "undefined_no_discordance")
    } else if n01 == 0 {
        (None, "infinite_b_discordant_zero")
    } else if n10 == 0 {
        (Some(0.0), "zero_a_discordant_zero")
    } else {
        (Some(n10 as f64 / n01 as f64), "finite")
    }
}

#[derive(Serialize)]
struct PairedWitnessRow<'a> {
    benchmark: &'a str,
    category: &'a str,
    instance_id: &'a str,
    policy_a: &'a str,
    policy_b: &'a str,
    source_label: &'a str,
    source_report: &'a str,
    task: &'a str,
}

pub fn scan_panels_for_privacy(
    context: &str,
    panels: &PanelMap,
    success_rule_by_panel: &BTreeMap<PanelKey, String>,
    source_root_name: Option<&str>,
) -> Result<(), String> {
    if let Some(root) = source_root_name
        && let Some(reason) = locator_reason(&format!("{context}.source_root"), root)
    {
        return Err(format!("refusing to write {context}: {reason}"));
    }
    for (panel_key, by_instance) in panels {
        let (source_label, source_report, benchmark, task) = panel_key;
        for (field, val) in [
            ("source_label", source_label.as_str()),
            ("source_report", source_report.as_str()),
            ("benchmark", benchmark.as_str()),
            ("task", task.as_str()),
        ] {
            if let Some(reason) = locator_reason(&format!("{context}.{field}"), val) {
                return Err(format!("refusing to write {context}: {reason}"));
            }
        }
        if let Some(rule) = success_rule_by_panel.get(panel_key)
            && let Some(reason) = locator_reason(&format!("{context}.success_rule"), rule)
        {
            return Err(format!("refusing to write {context}: {reason}"));
        }
        if let Some(first) = by_instance.values().next() {
            for policy in first.keys() {
                if let Some(reason) = locator_reason(&format!("{context}.policy"), policy) {
                    return Err(format!("refusing to write {context}: {reason}"));
                }
            }
        }
        for iid in by_instance.keys() {
            if let Some(reason) = locator_reason(&format!("{context}.instance_id"), iid) {
                return Err(format!("refusing to write {context}: {reason}"));
            }
        }
    }
    Ok(())
}

pub struct PairedDiscordanceOutput {
    pub report: Value,
    pub witness_rows: Vec<Value>,
}

/// Scan every lexicographically ordered policy pair across complete instance-matrix panels,
/// computing exact two-sided McNemar tests and Holm FWER adjustment over all emitted pairs.
///
/// # References
/// - `mcnemar-1947`: Quinn McNemar (1947), *Psychometrika* 12(2):153–157.
/// - `holm-1979-sequentially-rejective`: Sture Holm (1979), *Scandinavian Journal of Statistics* 6(2):65–70.
pub fn paired_discordance_scan_to_dir(
    instance_matrix_paths: &[PathBuf],
    source_root: Option<&Path>,
    out_dir: Option<&Path>,
) -> Result<Value, String> {
    if instance_matrix_paths.is_empty() {
        return Err(
            "paired_discordance_scan requires at least one instance-matrix.jsonl path".to_string(),
        );
    }
    let labels = source_labels(instance_matrix_paths, source_root)?;
    let (panels, success_rule_by_panel) = load_panels(instance_matrix_paths, &labels)?;
    let source_root_name = source_root
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    if out_dir.is_some() {
        scan_panels_for_privacy(
            "paired-discordance witnesses",
            &panels,
            &success_rule_by_panel,
            source_root_name.as_deref(),
        )?;
    }

    let mut witness_writer = if let Some(dir) = out_dir {
        fs::create_dir_all(dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
        let wf = File::create(dir.join("witnesses.jsonl"))
            .map_err(|e| format!("failed creating witnesses.jsonl: {e}"))?;
        Some(BufWriter::with_capacity(64 * 1024, wf))
    } else {
        None
    };

    let mut comparisons: Vec<Map<String, Value>> = Vec::new();

    for (panel_key, by_instance) in &panels {
        let (source_label, source_report, benchmark, task) = panel_key;
        let success_rule = &success_rule_by_panel[panel_key];
        let policy_order: Vec<String> = by_instance
            .values()
            .next()
            .unwrap()
            .keys()
            .cloned()
            .collect();

        for i in 0..policy_order.len() {
            for j in (i + 1)..policy_order.len() {
                let policy_a = &policy_order[i];
                let policy_b = &policy_order[j];

                let mut both_success: Vec<&str> = Vec::new();
                let mut a_only: Vec<&str> = Vec::new();
                let mut b_only: Vec<&str> = Vec::new();
                let mut both_fail: Vec<&str> = Vec::new();

                for (instance_id, success) in by_instance {
                    let a = success[policy_a];
                    let b = success[policy_b];
                    match (a, b) {
                        (true, true) => both_success.push(instance_id.as_str()),
                        (true, false) => a_only.push(instance_id.as_str()),
                        (false, true) => b_only.push(instance_id.as_str()),
                        (false, false) => both_fail.push(instance_id.as_str()),
                    }
                }

                let n_instances = by_instance.len();
                let n11 = both_success.len();
                let n10 = a_only.len();
                let n01 = b_only.len();
                let n00 = both_fail.len();

                let (odds_ratio, odds_ratio_status) = matched_pair_odds_ratio(n10, n01);
                let p_b_fails_given_a_succeeds = conditional_rate(n10, n11 + n10);
                let p_b_succeeds_given_a_fails = conditional_rate(n01, n01 + n00);
                let p_a_fails_given_b_succeeds = conditional_rate(n01, n11 + n01);
                let p_a_succeeds_given_b_fails = conditional_rate(n10, n10 + n00);

                let pvalue = exact_mcnemar_pvalue(n10, n01);
                let log_pvalue = exact_mcnemar_log_pvalue(n10, n01);

                let mut warning_tags = vec![
                    "paired_row_evidence_only",
                    "conditional_on_observed_discordants",
                    "exact_mcnemar_equals_sign_flip_reference_not_independent_corroboration",
                    "no_cost_quality_or_deployable_routing_claim",
                ];
                match pvalue {
                    None => warning_tags.push("no_discordant_pairs"),
                    Some(0.0) => warning_tags.push("p_value_float_underflow"),
                    Some(p) if p >= 1.0 => warning_tags.push("p1_not_equivalence"),
                    _ => {}
                }
                if n10 + n01 < 10 {
                    warning_tags.push("low_discordance_n");
                }
                let cond_statuses = [
                    p_b_fails_given_a_succeeds.status,
                    p_b_succeeds_given_a_fails.status,
                    p_a_fails_given_b_succeeds.status,
                    p_a_succeeds_given_b_fails.status,
                ];
                if cond_statuses.contains(&"undefined_zero_denominator") {
                    warning_tags.push("undefined_conditional_rate");
                }
                if cond_statuses.contains(&"computed_thin_denominator") {
                    warning_tags.push("thin_conditional_rate_denominator");
                }

                let p_value_status = match pvalue {
                    None => "not_computed_no_discordance",
                    Some(0.0) => "computed_float_underflow",
                    Some(_) => "computed",
                };

                let nf = n_instances as f64;
                let row_val = json!({
                    "source_label": source_label,
                    "source_report": source_report,
                    "benchmark": benchmark,
                    "task": task,
                    "policy_a": policy_a,
                    "policy_b": policy_b,
                    "policy_label_ordering": POLICY_LABEL_ORDERING,
                    "dynamic_status": DYNAMIC_STATUS,
                    "row_exchangeability_assumption": ROW_EXCHANGEABILITY_ASSUMPTION,
                    "success_rule_provenance": success_rule,
                    "success_rule_provenance_status": if success_rule == SUCCESS_RULE_NOT_EMBEDDED {
                        "not_embedded"
                    } else {
                        "embedded_in_instance_matrix"
                    },
                    "n_instances": n_instances,
                    "n_witness_rows": n_instances,
                    "a_success_n": n11 + n10,
                    "b_success_n": n11 + n01,
                    "a_success_rate": if n_instances > 0 { Some((n11 + n10) as f64 / nf) } else { None },
                    "b_success_rate": if n_instances > 0 { Some((n11 + n01) as f64 / nf) } else { None },
                    "rate_diff_a_minus_b": if n_instances > 0 { Some((n10 as isize - n01 as isize) as f64 / nf) } else { None },
                    "a_only_success_rate": if n_instances > 0 { Some(n10 as f64 / nf) } else { None },
                    "b_only_success_rate": if n_instances > 0 { Some(n01 as f64 / nf) } else { None },
                    "discordance_rate": if n_instances > 0 { Some((n10 + n01) as f64 / nf) } else { None },
                    "p_b_fails_given_a_succeeds": p_b_fails_given_a_succeeds.value,
                    "p_b_fails_given_a_succeeds_denominator": p_b_fails_given_a_succeeds.denominator,
                    "p_b_fails_given_a_succeeds_status": p_b_fails_given_a_succeeds.status,
                    "p_b_succeeds_given_a_fails": p_b_succeeds_given_a_fails.value,
                    "p_b_succeeds_given_a_fails_denominator": p_b_succeeds_given_a_fails.denominator,
                    "p_b_succeeds_given_a_fails_status": p_b_succeeds_given_a_fails.status,
                    "p_a_fails_given_b_succeeds": p_a_fails_given_b_succeeds.value,
                    "p_a_fails_given_b_succeeds_denominator": p_a_fails_given_b_succeeds.denominator,
                    "p_a_fails_given_b_succeeds_status": p_a_fails_given_b_succeeds.status,
                    "p_a_succeeds_given_b_fails": p_a_succeeds_given_b_fails.value,
                    "p_a_succeeds_given_b_fails_denominator": p_a_succeeds_given_b_fails.denominator,
                    "p_a_succeeds_given_b_fails_status": p_a_succeeds_given_b_fails.status,
                    "matched_pair_discordant_odds_ratio_a_over_b": odds_ratio,
                    "matched_pair_discordant_odds_ratio_status": odds_ratio_status,
                    "n11_both_success": n11,
                    "n10_a_only_success": n10,
                    "n01_b_only_success": n01,
                    "n00_both_fail": n00,
                    "discordant_n": n10 + n01,
                    "mcnemar_exact_p_two_sided": pvalue,
                    "mcnemar_exact_log_p_two_sided": log_pvalue,
                    "sign_flip_exact_p_two_sided": pvalue,
                    "sign_flip_exact_log_p_two_sided": log_pvalue,
                    "holm_fwer_p": Value::Null,
                    "holm_fwer_log_p": Value::Null,
                    "p_value_status": p_value_status,
                    "method": "exact_mcnemar_conditional_binomial_two_sided",
                    "holm_family": "all_emitted_policy_pairs",
                    "reference_oracle": REFERENCE_ORACLE,
                    "warning_tags": warning_tags,
                    "witnesses": {
                        "both_success": { "n": n11, "sample_instance_ids": both_success.iter().take(10).copied().collect::<Vec<_>>() },
                        "a_only_success": { "n": n10, "sample_instance_ids": a_only.iter().take(10).copied().collect::<Vec<_>>() },
                        "b_only_success": { "n": n01, "sample_instance_ids": b_only.iter().take(10).copied().collect::<Vec<_>>() },
                        "both_fail": { "n": n00, "sample_instance_ids": both_fail.iter().take(10).copied().collect::<Vec<_>>() },
                    },
                    "claim_boundary": PAIRED_DISCORDANCE_CLAIM_BOUNDARY,
                });

                comparisons.push(row_val.as_object().unwrap().clone());

                if let Some(ref mut writer) = witness_writer {
                    for (category, ids) in [
                        ("both_success", &both_success),
                        ("a_only_success", &a_only),
                        ("b_only_success", &b_only),
                        ("both_fail", &both_fail),
                    ] {
                        for &iid in ids {
                            let wrow = PairedWitnessRow {
                                benchmark,
                                category,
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
    }

    if let Some(ref mut writer) = witness_writer {
        writer
            .flush()
            .map_err(|e| format!("failed flushing witnesses.jsonl: {e}"))?;
    }

    let adjustment_pvalues: Vec<f64> = comparisons
        .iter()
        .map(|row| {
            row.get("mcnemar_exact_p_two_sided")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0)
        })
        .collect();
    let adjustment_log_pvalues: Vec<f64> = comparisons
        .iter()
        .map(|row| {
            row.get("mcnemar_exact_log_p_two_sided")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
        })
        .collect();

    let adjusted = if adjustment_pvalues.is_empty() {
        Vec::new()
    } else {
        holm_adjusted_pvalues(&adjustment_pvalues)?
    };
    let adjusted_logs = if adjustment_pvalues.is_empty() {
        Vec::new()
    } else {
        holm_adjusted_log_pvalues(&adjustment_pvalues, &adjustment_log_pvalues)?
    };

    let n_computed_pvalues = comparisons
        .iter()
        .filter(|row| {
            row.get("mcnemar_exact_p_two_sided")
                .is_some_and(|v| !v.is_null())
        })
        .count();

    for (idx, row) in comparisons.iter_mut().enumerate() {
        row.insert("holm_fwer_p".to_string(), json!(adjusted[idx]));
        row.insert("holm_fwer_log_p".to_string(), json!(adjusted_logs[idx]));
    }

    let n_input_instance_rows: usize = panels.values().map(|m| m.len()).sum();
    let estimated_pair_instance_evaluations: usize = comparisons
        .iter()
        .filter_map(|row| row.get("n_instances").and_then(|v| v.as_u64()))
        .map(|v| v as usize)
        .sum();
    let n_comparisons = comparisons.len();

    let comparisons_val: Vec<Value> = comparisons.into_iter().map(Value::Object).collect();

    let report = json!({
        "schema_version": PAIRED_DISCORDANCE_SCHEMA_VERSION,
        "command": {
            "name": "paired-discordance scan",
        },
        "source": {
            "input_matrices": labels,
            "source_root": source_root_name,
            "success_rule_provenance": success_rule_provenance_summary(&success_rule_by_panel),
        },
        "assumptions": {
            "estimand": "all-policy-pair success discordance on exported complete instance-matrix panels",
            "sampling_unit": "instance_id",
            "basis": "identity-labeled policy_success cells from instance-matrix.jsonl",
            "panel_contract": "every row in a panel must carry the same complete policy_success boolean map",
            "success_rule": "inherits the upstream Telltail analysis success rule that produced instance-matrix.jsonl",
            "policy_label_ordering": POLICY_LABEL_ORDERING,
            "dynamic_status": DYNAMIC_STATUS,
            "row_exchangeability_assumption": ROW_EXCHANGEABILITY_ASSUMPTION,
            "null_model": "discordant outcomes are symmetric between each policy pair",
            "exact_test": "exact two-sided McNemar test implemented as a conditional Binomial(n_discordant, 0.5) test",
            "conditional_rates": "descriptive row-level conditional proportions from the witnessed 2x2 table; denominator/status fields expose zero or thin denominators; no continuity correction, transition-probability interpretation, or causal interpretation",
            "matched_pair_odds_ratio": "descriptive n10/n01 discordant odds ratio with no pseudo-count; zero, infinite, and no-discordance cases are status-labeled",
            "multiplicity": "Holm FWER correction over every emitted policy pair; no-discordance pairs enter the family as p=1",
            "reference_oracle": REFERENCE_ORACLE,
        },
        "operator_cost": {
            "n_input_instance_rows": n_input_instance_rows,
            "n_policy_pairs": n_comparisons,
            "estimated_pair_instance_evaluations": estimated_pair_instance_evaluations,
            "n_witness_rows": estimated_pair_instance_evaluations,
        },
        "multiplicity": {
            "method": "holm_sequentially_rejective",
            "family": "all_emitted_policy_pairs",
            "n_comparisons": n_comparisons,
            "n_pvalues_for_adjustment": adjustment_pvalues.len(),
            "n_computed_pvalues": n_computed_pvalues,
            "no_discordance_policy": "included_as_p_equals_1",
            "citation_id": "holm-1979-sequentially-rejective",
        },
        "comparisons": comparisons_val,
        "n_panels": panels.len(),
        "n_comparisons": n_comparisons,
        "warning_tags": PAIRED_DISCORDANCE_WARNING_TAGS,
        "claim_boundary": PAIRED_DISCORDANCE_CLAIM_BOUNDARY,
        "forbidden_interpretations": [
            "leaderboard ranking",
            "causal effect of a policy",
            "trajectory-level or RL path claim",
            "equivalence proof when p-value is large or one",
            "cost-quality or deployable routing claim",
            "independent corroboration from both McNemar and sign-flip labels",
        ],
        "citations": [
            "mcnemar-1947",
            "holm-1979-sequentially-rejective",
        ],
    });

    if let Some(dir) = out_dir {
        write_paired_discordance_report_and_csv(dir, &report)?;
    }

    Ok(report)
}

fn write_paired_discordance_report_and_csv(out_dir: &Path, report: &Value) -> Result<(), String> {
    if let Some(reason) = scan_public_value("paired-discordance summary", report) {
        return Err(format!(
            "refusing to write paired-discordance summary: {reason} — paired-discordance public artifacts must not carry privacy locators"
        ));
    }

    let summary_text = render_report_json(report)?;
    fs::write(out_dir.join("summary.json"), summary_text)
        .map_err(|e| format!("failed writing summary.json: {e}"))?;

    let mut csv_writer = csv::Writer::from_path(out_dir.join("paired-discordance.csv"))
        .map_err(|e| format!("failed creating paired-discordance.csv: {e}"))?;
    csv_writer
        .write_record(COMPARISON_FIELDS)
        .map_err(|e| format!("failed writing CSV header: {e}"))?;
    if let Some(rows) = report.get("comparisons").and_then(|v| v.as_array()) {
        for row in rows {
            let record: Vec<String> = COMPARISON_FIELDS
                .iter()
                .map(|&field| csv_cell(row.get(field).unwrap_or(&Value::Null)))
                .collect();
            csv_writer
                .write_record(&record)
                .map_err(|e| format!("failed writing CSV row: {e}"))?;
        }
    }
    csv_writer
        .flush()
        .map_err(|e| format!("failed flushing CSV: {e}"))?;
    Ok(())
}

pub fn paired_discordance_scan(
    instance_matrix_paths: &[PathBuf],
    source_root: Option<&Path>,
) -> Result<PairedDiscordanceOutput, String> {
    let report = paired_discordance_scan_to_dir(instance_matrix_paths, source_root, None)?;
    Ok(PairedDiscordanceOutput {
        report,
        witness_rows: Vec::new(),
    })
}

pub fn write_paired_discordance_outputs(
    out_dir: &Path,
    output: &PairedDiscordanceOutput,
) -> Result<(), String> {
    if let Some(reason) = scan_public_value("paired-discordance summary", &output.report) {
        return Err(format!(
            "refusing to write paired-discordance summary: {reason} — paired-discordance public artifacts must not carry privacy locators"
        ));
    }
    for (idx, row) in output.witness_rows.iter().enumerate() {
        if let Some(reason) =
            scan_public_value(&format!("paired-discordance witnesses[{idx}]"), row)
        {
            return Err(format!(
                "refusing to write paired-discordance witnesses: {reason} — paired-discordance public artifacts must not carry privacy locators"
            ));
        }
    }

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    write_paired_discordance_report_and_csv(out_dir, &output.report)?;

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
