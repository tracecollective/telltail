//! Core benchmark outcome validation, analysis, instance-matrix export, and headline digest.

use crate::contracts::{render_report_json, scan_public_value};
use crate::intervals::{Z_95, exact_binomial_two_sided_pvalue, wilson_interval};
use crate::schema::OutcomeRow;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub const REPORT_SCHEMA_VERSION: &str = "telltail.analysis.v1";
pub const TELLTAIL_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const THRESHOLD_GUIDANCE_MAX_TOTAL_N: usize = 100_000;
pub const DEFAULT_SUCCESS_RULE: &str =
    "explicit success boolean when present; otherwise score > failure_floor + epsilon";

#[derive(Debug, Clone)]
pub struct AnalysisSpec {
    pub family: String,
    pub baselines: Vec<String>,
    pub instance_unit: String,
    pub epsilon: f64,
    pub pass_threshold: Option<f64>,
    pub threshold_low: f64,
    pub threshold_high: f64,
    pub threshold_source: String,
    pub threshold_rationale: Option<String>,
    pub ceiling_mode: String,
    pub ceiling_justification: Option<String>,
    pub missing_policy: String,
    pub require_matched_pool: bool,
}

impl Default for AnalysisSpec {
    fn default() -> Self {
        Self {
            family: String::new(),
            baselines: Vec::new(),
            instance_unit: "instance".to_string(),
            epsilon: 1e-12,
            pass_threshold: None,
            threshold_low: 0.22,
            threshold_high: 0.78,
            threshold_source: "package_default_unvalidated".to_string(),
            threshold_rationale: None,
            ceiling_mode: "none".to_string(),
            ceiling_justification: None,
            missing_policy: "error".to_string(),
            require_matched_pool: false,
        }
    }
}

impl AnalysisSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.family.trim().is_empty() {
            return Err("family is required".to_string());
        }
        if self.baselines.is_empty() {
            return Err("at least one baseline policy is required".to_string());
        }
        if !self.epsilon.is_finite() || self.epsilon < 0.0 {
            return Err(format!(
                "epsilon must be a finite non-negative number, got {}",
                self.epsilon
            ));
        }
        if let Some(pt) = self.pass_threshold
            && (!pt.is_finite() || pt <= 0.0 || pt > 1.0)
        {
            return Err(
                "pass_threshold must be in (0, 1]; use failure_floor=0.0 for strict score > 0"
                    .to_string(),
            );
        }
        if !self.threshold_low.is_finite()
            || !self.threshold_high.is_finite()
            || !(0.0..=1.0).contains(&self.threshold_low)
            || !(0.0..=1.0).contains(&self.threshold_high)
            || self.threshold_low >= self.threshold_high
        {
            return Err(format!(
                "thresholds must satisfy 0 <= threshold_low < threshold_high <= 1, got ({}, {})",
                self.threshold_low, self.threshold_high
            ));
        }
        if self.missing_policy != "error" && self.missing_policy != "warn" {
            return Err(format!(
                "missing_policy must be 'error' or 'warn', got {:?}",
                self.missing_policy
            ));
        }
        if self.ceiling_mode != "none" && self.ceiling_mode != "justified" {
            return Err(format!(
                "ceiling_mode must be 'none' or 'justified', got {:?}",
                self.ceiling_mode
            ));
        }
        if self.ceiling_mode == "justified"
            && self
                .ceiling_justification
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            return Err(
                "ceiling_justification is required when ceiling_mode='justified'".to_string(),
            );
        }
        Ok(())
    }

    pub fn to_json(&self) -> Value {
        json!({
            "baselines": self.baselines,
            "ceiling_justification": self.ceiling_justification,
            "ceiling_mode": self.ceiling_mode,
            "epsilon": self.epsilon,
            "family": self.family,
            "instance_unit": self.instance_unit,
            "missing_policy": self.missing_policy,
            "pass_threshold": self.pass_threshold,
            "require_matched_pool": self.require_matched_pool,
            "threshold_high": self.threshold_high,
            "threshold_low": self.threshold_low,
            "threshold_rationale": self.threshold_rationale,
            "threshold_source": self.threshold_source,
        })
    }
}

pub fn discover_auto_baselines(outcomes: &[OutcomeRow]) -> Vec<String> {
    outcomes
        .iter()
        .map(|r| r.policy.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn apply_pass_threshold(outcomes: &[OutcomeRow], spec: &AnalysisSpec) -> Vec<OutcomeRow> {
    let Some(threshold) = spec.pass_threshold else {
        return outcomes.to_vec();
    };
    let epsilon = spec.epsilon;
    outcomes
        .iter()
        .map(|row| {
            let mut next = row.clone();
            next.failure_floor = threshold;
            next.success = Some(row.score + epsilon >= threshold);
            next
        })
        .collect()
}

pub fn validate_outcomes(outcomes: &[OutcomeRow], spec: &AnalysisSpec) -> Value {
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    if let Err(e) = spec.validate() {
        errors.push(e);
    }

    for (idx, row) in outcomes.iter().enumerate() {
        if let Err(e) = row.validate() {
            errors.push(format!("row {}: {e}", idx + 1));
        }
    }

    if errors.is_empty() {
        let effective_owned;
        let effective: &[OutcomeRow] = if spec.pass_threshold.is_some() {
            effective_owned = apply_pass_threshold(outcomes, spec);
            &effective_owned
        } else {
            outcomes
        };
        let selected: HashSet<&str> = spec.baselines.iter().map(|s| s.as_str()).collect();
        let (dup_errs, mix_errs, pos_errs, present_policies, missing_count) =
            validate_panel_invariants(effective, &selected);
        errors.extend(dup_errs);
        errors.extend(mix_errs);
        errors.extend(pos_errs);

        let mut absent: Vec<&str> = selected
            .iter()
            .copied()
            .filter(|p| !present_policies.contains(p))
            .collect();
        if !absent.is_empty() {
            absent.sort_unstable();
            errors.push(format!(
                "selected baselines absent from outcomes: {}",
                absent.join(", ")
            ));
        }

        if missing_count > 0 {
            let msg = format!("missing selected baseline cells: {missing_count}");
            if spec.missing_policy == "error" || spec.require_matched_pool {
                errors.push(msg);
            } else {
                warnings.push(msg);
            }
        }
    }

    json!({
        "ok": errors.is_empty(),
        "schema_version": REPORT_SCHEMA_VERSION,
        "errors": errors,
        "warnings": warnings,
        "n_rows": outcomes.len(),
    })
}

#[allow(clippy::type_complexity)]
fn validate_panel_invariants<'a>(
    outcomes: &'a [OutcomeRow],
    selected: &HashSet<&'a str>,
) -> (
    Vec<String>,
    Vec<String>,
    Vec<String>,
    HashSet<&'a str>,
    usize,
) {
    type BaseKey<'b> = (&'b str, &'b str, &'b str, &'b str);
    type InstKey<'b> = (&'b str, &'b str, &'b str);
    type RowSig<'b> = (Option<&'b str>, Option<u64>, u64, u64, Option<bool>);

    enum BaseCell<'b> {
        One(RowSig<'b>),
        Many(Vec<RowSig<'b>>),
    }

    let est = outcomes.len();
    let mut by_base: HashMap<BaseKey<'a>, BaseCell<'a>> = HashMap::with_capacity(est);
    let mut present_policies: HashSet<&'a str> = HashSet::with_capacity(selected.len() * 2);

    // Map each selected policy to an index for fast bitmask tracking when selected.len() <= 64
    let policy_to_idx: HashMap<&'a str, usize> =
        selected.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let use_bitmask = selected.len() <= 64;
    let est_insts = (est / selected.len().max(1)).max(16);
    let mut by_inst_mask: HashMap<InstKey<'a>, u64> = if use_bitmask {
        HashMap::with_capacity(est_insts)
    } else {
        HashMap::new()
    };
    let mut by_inst_set: HashMap<InstKey<'a>, HashSet<&'a str>> = if use_bitmask {
        HashMap::new()
    } else {
        HashMap::with_capacity(est_insts)
    };

    for row in outcomes {
        let pol = row.policy.as_str();
        present_policies.insert(pol);
        if !selected.contains(pol) {
            continue;
        }
        let b = row.benchmark.as_str();
        let t = row.task.as_str();
        let iid = row.instance_id.as_str();
        let sig: RowSig<'a> = (
            row.attempt_id.as_deref(),
            row.position,
            row.score.to_bits(),
            row.failure_floor.to_bits(),
            row.success,
        );

        match by_base.entry((b, t, iid, pol)) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(BaseCell::One(sig));
                if use_bitmask {
                    let idx = policy_to_idx[pol];
                    *by_inst_mask.entry((b, t, iid)).or_insert(0) |= 1u64 << idx;
                } else {
                    by_inst_set.entry((b, t, iid)).or_default().insert(pol);
                }
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                BaseCell::One(first) => {
                    let f = *first;
                    *o.get_mut() = BaseCell::Many(vec![f, sig]);
                }
                BaseCell::Many(v) => v.push(sig),
            },
        }
    }

    let mut unlabeled_dups: BTreeSet<BaseKey<'a>> = BTreeSet::new();
    let mut conflicting_dups: BTreeSet<BaseKey<'a>> = BTreeSet::new();
    let mut mixed: BTreeSet<BaseKey<'a>> = BTreeSet::new();
    let mut repeats: BTreeSet<BaseKey<'a>> = BTreeSet::new();

    for (base_key, cell) in by_base {
        let BaseCell::Many(rows) = cell else {
            continue;
        };
        // Check duplicate/conflicting (same attempt_id & position)
        let mut seen_dup: HashMap<(Option<&str>, Option<u64>), (u64, u64, Option<bool>)> =
            HashMap::with_capacity(rows.len());
        // Check mixed attempt_id (same position, >1 row, any attempt_id is None)
        let mut seen_pos_count: HashMap<Option<u64>, (usize, bool)> =
            HashMap::with_capacity(rows.len());
        // Check positioned panel (same attempt_id, >1 distinct position, any position is Some)
        let mut seen_aid_pos: HashMap<Option<&str>, (Option<u64>, bool, bool)> =
            HashMap::with_capacity(rows.len());

        for (aid, pos, score_bits, floor_bits, success) in rows {
            let val_sig = (score_bits, floor_bits, success);
            match seen_dup.entry((aid, pos)) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(val_sig);
                }
                std::collections::hash_map::Entry::Occupied(o) => {
                    if aid.is_none() && pos.is_none() {
                        unlabeled_dups.insert(base_key);
                    } else if *o.get() != val_sig {
                        conflicting_dups.insert(base_key);
                    }
                }
            }

            let pc = seen_pos_count.entry(pos).or_insert((0, false));
            pc.0 += 1;
            if aid.is_none() {
                pc.1 = true;
            }

            match seen_aid_pos.entry(aid) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert((pos, false, pos.is_some()));
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let st = o.get_mut();
                    if st.0 != pos {
                        st.1 = true;
                    }
                    if pos.is_some() {
                        st.2 = true;
                    }
                }
            }
        }

        if seen_pos_count
            .values()
            .any(|&(c, has_none)| c > 1 && has_none)
        {
            mixed.insert(base_key);
        }
        if seen_aid_pos
            .values()
            .any(|&(_, multi, has_some)| multi && has_some)
        {
            repeats.insert(base_key);
        }
    }

    let mut dup_errs = Vec::new();
    if !unlabeled_dups.is_empty() {
        let preview = unlabeled_dups
            .iter()
            .take(3)
            .map(|(b, t, i, p)| format!("{b}/{t}/{i}/{p}"))
            .collect::<Vec<_>>()
            .join(", ");
        dup_errs.push(format!(
            "duplicate outcome cells without attempt_id: {preview}; add attempt_id/replicate_id to preserve trials"
        ));
    }
    if !conflicting_dups.is_empty() {
        let preview = conflicting_dups
            .iter()
            .take(3)
            .map(|(b, t, i, p)| format!("{b}/{t}/{i}/{p}"))
            .collect::<Vec<_>>()
            .join(", ");
        dup_errs.push(format!("conflicting outcome cell keys: {preview}"));
    }

    let mix_errs = if mixed.is_empty() {
        Vec::new()
    } else {
        let preview = mixed
            .iter()
            .take(3)
            .map(|(b, t, i, p)| format!("{b}/{t}/{i}/{p}"))
            .collect::<Vec<_>>()
            .join(", ");
        vec![format!(
            "mixed unlabeled/labeled attempt rows: {preview}; every repeated instance-policy cell must provide attempt_id"
        )]
    };

    let pos_errs = if repeats.is_empty() {
        Vec::new()
    } else {
        let preview = repeats
            .iter()
            .take(3)
            .map(|(b, t, i, p)| format!("{b}/{t}/{i}/{p}"))
            .collect::<Vec<_>>()
            .join(", ");
        vec![format!(
            "position-level rows detected for repeated instance-policy-attempt cells: {preview}; aggregate positions or encode each position as a distinct instance_id before analyze"
        )]
    };

    let selected_len = selected.len();
    let missing_count = if use_bitmask {
        by_inst_mask
            .values()
            .map(|&mask| selected_len - (mask.count_ones() as usize))
            .sum()
    } else {
        by_inst_set
            .values()
            .map(|policies| selected_len - policies.len())
            .sum()
    };

    (
        dup_errs,
        mix_errs,
        pos_errs,
        present_policies,
        missing_count,
    )
}

#[inline]
fn parse_signed_ascii_int(s: &str) -> Option<i128> {
    let t = s.trim();
    let bytes = t.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let digits = if bytes[0] == b'+' || bytes[0] == b'-' {
        &bytes[1..]
    } else {
        bytes
    };
    if digits.is_empty() || !digits.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<i128>().ok()
}

/// Select the first attempt row in deterministic attempt order:
/// when all rows in the cell have signed ASCII integer `attempt_id`s, order numerically
/// (breaking ties stably by input order); otherwise preserve input file order.
enum CellAttempts<'a> {
    One(&'a OutcomeRow),
    Many(Vec<&'a OutcomeRow>),
}

impl<'a> CellAttempts<'a> {
    #[inline]
    fn push(&mut self, row: &'a OutcomeRow) {
        match self {
            CellAttempts::One(first) => {
                let f = *first;
                *self = CellAttempts::Many(vec![f, row]);
            }
            CellAttempts::Many(v) => v.push(row),
        }
    }

    #[inline]
    fn first_ordered(&self) -> &'a OutcomeRow {
        match self {
            CellAttempts::One(row) => row,
            CellAttempts::Many(rows) => {
                let mut best: Option<(i128, &'a OutcomeRow)> = None;
                for &row in rows {
                    let Some(aid) = row.attempt_id.as_deref() else {
                        return rows[0];
                    };
                    let Some(val) = parse_signed_ascii_int(aid) else {
                        return rows[0];
                    };
                    if best.is_none_or(|(bval, _)| val < bval) {
                        best = Some((val, row));
                    }
                }
                best.map(|(_, r)| r).unwrap_or(rows[0])
            }
        }
    }
}

pub struct AnalyzeOutput {
    pub report: Value,
    pub instance_matrix_rows: Vec<Value>,
    pub always_wrong_rows: Vec<Value>,
    pub witness_rows: Vec<Value>,
}

/// Analyze canonical bounded outcomes into per-task `pi_hat` (all-fail floor atom),
/// `pi_hat_1` (all-success ceiling atom), Wilson 95% intervals, threshold/bucket evidence,
/// score-geometry diagnostics, and witness artifacts.
///
/// # References
/// - Zero-inflated / cure-rate floor-atom lineage:
///   - `boag-1949`: J. W. Boag (1949), "Maximum Likelihood Estimates of the Proportion of
///     Patients Cured by Cancer Therapy", *JRSS Series B* 11(1):15–53,
///     <https://doi.org/10.1111/j.2517-6161.1949.tb00020.x>.
///   - `lambert-1992`: Diane Lambert (1992), "Zero-Inflated Poisson Regression, with an
///     Application to Defects in Manufacturing", *Technometrics* 34(1):1–14.
/// - Finite-sample binomial intervals & threshold tests:
///   - `wilson-1927`: Edwin B. Wilson (1927), *JASA* 22(158):209–212.
///   - `clopper-pearson-1934`: C. J. Clopper & E. S. Pearson (1934), *Biometrika* 26(4):404–413.
/// - Extremistan/Mediocristan regime vocabulary & binary-vs-continuous payoff geometry:
///   - `taleb-2007-black-swan`: Nassim Nicholas Taleb (2007), *The Black Swan*, Random House.
///   - `taleb-2019-payoff`: Nassim Nicholas Taleb (2019), arXiv:1907.11162.
///   - `taleb-2020-incerto`: Nassim Nicholas Taleb (2020), *Statistical Consequences of Fat Tails*,
///     arXiv:2001.10488.
pub fn analyze_outcomes(
    outcomes: &[OutcomeRow],
    spec: &AnalysisSpec,
    outcomes_filename: Option<&str>,
) -> Result<AnalyzeOutput, String> {
    let validation = validate_outcomes(outcomes, spec);
    if !validation["ok"].as_bool().unwrap_or(false) {
        let errs: Vec<&str> = validation["errors"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        return Err(errs.join("; "));
    }

    let effective_owned;
    let outcomes: &[OutcomeRow] = if spec.pass_threshold.is_some() {
        effective_owned = apply_pass_threshold(outcomes, spec);
        &effective_owned
    } else {
        outcomes
    };

    let policy_to_idx: HashMap<&str, usize> = spec
        .baselines
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let m = spec.baselines.len();
    let success_rule = match spec.pass_threshold {
        Some(pt) => format!("declared inclusive pass threshold: score >= {pt} - epsilon"),
        None => DEFAULT_SUCCESS_RULE.to_string(),
    };

    // Group by (benchmark, task) -> instance_id -> flat Vec<Option<CellAttempts>> indexed by baseline
    type TaskKey<'a> = (&'a str, &'a str);
    let mut panels: BTreeMap<TaskKey<'_>, HashMap<&str, Vec<Option<CellAttempts<'_>>>>> =
        BTreeMap::new();
    let mut n_selected_rows = 0usize;
    let mut n_selected_attempt_rows = 0usize;

    for row in outcomes {
        let Some(&p_idx) = policy_to_idx.get(row.policy.as_str()) else {
            continue;
        };
        n_selected_rows += 1;
        if row.attempt_id.is_some() {
            n_selected_attempt_rows += 1;
        }
        let task_panel = panels
            .entry((row.benchmark.as_str(), row.task.as_str()))
            .or_default();
        let slots = task_panel
            .entry(row.instance_id.as_str())
            .or_insert_with(|| (0..m).map(|_| None).collect());
        match &mut slots[p_idx] {
            None => slots[p_idx] = Some(CellAttempts::One(row)),
            Some(attempts) => attempts.push(row),
        }
    }

    if panels.is_empty() {
        return Err("no outcomes matched the selected baseline pool".to_string());
    }

    let mut tasks = Vec::new();
    let mut report_warnings = Vec::new();
    let mut instance_matrix_rows = Vec::new();
    let mut always_wrong_rows = Vec::new();
    let mut witness_rows = Vec::new();

    for ((benchmark, task), observed_by_inst) in panels {
        // Deterministic lexicographic instance ordering
        let mut inst_entries: Vec<(&str, Vec<Option<CellAttempts<'_>>>)> =
            observed_by_inst.into_iter().collect();
        inst_entries.sort_unstable_by(|a, b| a.0.cmp(b.0));

        // Filter to structurally complete panels when missing_policy == "warn"
        let complete_entries: Vec<(&str, Vec<Option<&OutcomeRow>>)> = inst_entries
            .into_iter()
            .filter(|(_, slots)| {
                if spec.missing_policy == "warn" {
                    slots.iter().all(|s| s.is_some())
                } else {
                    true
                }
            })
            .map(|(iid, slots)| {
                let firsts = slots
                    .into_iter()
                    .map(|s| s.map(|a| a.first_ordered()))
                    .collect();
                (iid, firsts)
            })
            .collect();

        // Partition availability:
        // - Drop unavailable selected cells from the measured panel.
        // - Exclude an instance from the denominator ONLY when EVERY selected
        //   policy cell present on it is unavailable; a partially-unavailable
        //   instance remains in the panel measured by its available cells.
        let mut measured_entries: Vec<(&str, Vec<Option<&OutcomeRow>>)> =
            Vec::with_capacity(complete_entries.len());
        let mut unavailable_ids: Vec<String> = Vec::new();
        let mut unavailable_reasons: BTreeMap<String, usize> = BTreeMap::new();

        for (iid, slots) in complete_entries {
            let mut has_any_avail = false;
            let mut avail_slots: Vec<Option<&OutcomeRow>> = vec![None; m];
            for (p_idx, slot) in slots.iter().enumerate() {
                if let Some(row) = slot
                    && row.available
                {
                    avail_slots[p_idx] = Some(row);
                    has_any_avail = true;
                }
            }
            if has_any_avail {
                measured_entries.push((iid, avail_slots));
            } else {
                unavailable_ids.push(iid.to_string());
                let distinct_reasons: BTreeSet<&str> = slots
                    .iter()
                    .flatten()
                    .map(|row| {
                        row.unavailable_reason
                            .as_deref()
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or("unspecified")
                    })
                    .collect();
                for reason in distinct_reasons {
                    *unavailable_reasons.entry(reason.to_string()).or_insert(0) += 1;
                }
            }
        }

        let n = measured_entries.len();
        if n == 0 {
            let degenerate = build_degenerate_no_panel_task(
                benchmark,
                task,
                spec,
                &success_rule,
                unavailable_ids,
                unavailable_reasons,
                &mut report_warnings,
            );
            tasks.push(degenerate);
            continue;
        }

        let mut best_scores = Vec::with_capacity(n);
        let mut positive_scores = Vec::new();
        let mut observed_scores = Vec::with_capacity(n * m);
        let mut n_failure = 0usize;
        let mut n_success_ceiling = 0usize;
        let mut n_exact_floor = 0usize;
        let mut n_near_floor_epsilon = 0usize;
        let mut per_policy_rows: Vec<Vec<&OutcomeRow>> =
            (0..m).map(|_| Vec::with_capacity(n)).collect();

        let mut all_fail_ids = Vec::new();
        let mut exactly_one_ids = Vec::new();
        let mut all_success_ids = Vec::new();
        let mut high_disagreement_ids = Vec::new();
        let mut per_instance_details = Map::new();

        for (iid, slots) in &measured_entries {
            let mut successful_policies = Vec::new();
            let mut failed_policies = Vec::new();
            let mut policy_success_map = Map::new();
            let mut best = f64::NEG_INFINITY;
            let mut max_floor_gap = f64::NEG_INFINITY;
            let mut measured_policy_count = 0usize;

            for (p_idx, slot) in slots.iter().enumerate() {
                let Some(&row) = slot.as_ref() else {
                    continue;
                };
                measured_policy_count += 1;
                let policy = &spec.baselines[p_idx];
                per_policy_rows[p_idx].push(row);
                observed_scores.push(row.score);
                if row.score > best {
                    best = row.score;
                }
                let gap = row.score - row.failure_floor;
                if gap > max_floor_gap {
                    max_floor_gap = gap;
                }
                let ok = row.is_success(spec.epsilon);
                policy_success_map.insert(policy.clone(), Value::Bool(ok));
                if ok {
                    successful_policies.push(policy.clone());
                } else {
                    failed_policies.push(policy.clone());
                }
            }

            let success_count = successful_policies.len();
            best_scores.push(best);
            if success_count > 0 {
                positive_scores.push(best);
            } else {
                n_failure += 1;
                if max_floor_gap <= 0.0 {
                    n_exact_floor += 1;
                } else if max_floor_gap <= spec.epsilon {
                    n_near_floor_epsilon += 1;
                }
                always_wrong_rows.push(json!({
                    "benchmark": benchmark,
                    "task": task,
                    "instance_id": iid,
                    "best_score": best,
                    "failed_policies": failed_policies,
                }));
            }

            if success_count == 0 {
                all_fail_ids.push((*iid).to_string());
            }
            if success_count == 1 {
                exactly_one_ids.push((*iid).to_string());
            }
            if measured_policy_count > 0 && success_count == measured_policy_count {
                n_success_ceiling += 1;
                all_success_ids.push((*iid).to_string());
            }
            let frac = success_count as f64 / measured_policy_count as f64;
            if frac > 0.0 && frac < 1.0 && (frac - 0.5).abs() <= 0.25 {
                high_disagreement_ids.push((*iid).to_string());
            }

            per_instance_details.insert(
                (*iid).to_string(),
                json!({
                    "success_count": success_count,
                    "measured_policy_count": measured_policy_count,
                    "successful_policies": successful_policies,
                    "failed_policies": failed_policies,
                }),
            );

            instance_matrix_rows.push(json!({
                "source_report": "report-001",
                "benchmark": benchmark,
                "task": task,
                "instance_id": iid,
                "policy_success": Value::Object(policy_success_map),
                "success_count": success_count,
                "measured_policy_count": measured_policy_count,
                "best_score": best,
                "success_rule": success_rule,
            }));
        }

        for (cat, ids) in [
            ("all_fail", &all_fail_ids),
            ("exactly_one_success", &exactly_one_ids),
            ("all_success", &all_success_ids),
            ("high_disagreement", &high_disagreement_ids),
        ] {
            for iid in ids {
                witness_rows.push(json!({
                    "benchmark": benchmark,
                    "task": task,
                    "category": cat,
                    "instance_id": iid,
                }));
            }
        }

        let nf = n as f64;
        let pi_hat = n_failure as f64 / nf;
        let pi_hat_1 = n_success_ceiling as f64 / nf;
        let pi_hat_interval = wilson_interval(n_failure, n, Z_95)?;
        let pi_hat_1_interval = wilson_interval(n_success_ceiling, n, Z_95)?;
        let non_floor_rate = 1.0 - pi_hat;
        let recoverability_ceiling = if spec.ceiling_mode == "justified" {
            Some(non_floor_rate)
        } else {
            None
        };

        let threshold_evidence = build_threshold_evidence(
            pi_hat,
            n,
            n_failure,
            pi_hat_interval,
            spec.threshold_low,
            spec.threshold_high,
            &spec.threshold_source,
            spec.threshold_rationale.as_deref(),
        )?;
        let bucket = classify_bucket(pi_hat, spec.threshold_low, spec.threshold_high);
        let bucket_evidence = build_bucket_evidence(bucket, &threshold_evidence);

        let mut per_policy_json = Map::new();
        for (p_idx, rows) in per_policy_rows.iter().enumerate() {
            let policy = &spec.baselines[p_idx];
            let scores: Vec<f64> = rows.iter().map(|r| r.score).collect();
            let n_succ = rows.iter().filter(|r| r.is_success(spec.epsilon)).count();
            let mut summary = score_summary(&scores);
            summary.insert("n_success".to_string(), json!(n_succ));
            summary.insert(
                "success_rate".to_string(),
                json!(if rows.is_empty() {
                    None
                } else {
                    Some(n_succ as f64 / rows.len() as f64)
                }),
            );
            per_policy_json.insert(policy.clone(), Value::Object(summary));
        }

        let score_geometry =
            classify_score_geometry(&best_scores, &positive_scores, &observed_scores, m);
        let common_floor = common_failure_floor(&measured_entries);

        let mut task_warnings = Vec::new();
        if spec.threshold_source == "package_default_unvalidated" {
            task_warnings.push(format!(
                "{benchmark}/{task}: threshold_source=package_default_unvalidated; bucket labels use Telltail's package defaults, not benchmark-validated or pre-registered thresholds."
            ));
        }
        if bucket_evidence["stability"].as_str() == Some("boundary_unstable") {
            let interp = bucket_evidence["interpretation"].as_str().unwrap_or("");
            task_warnings.push(format!(
                "{benchmark}/{task}: bucket={bucket} is boundary-unstable under declared thresholds; {interp}"
            ));
        }
        task_warnings.push(format!(
            "{benchmark}/{task}: No cluster_key was supplied; Wilson and exact-binomial intervals are conditional on exchangeable benchmark instances."
        ));
        if score_geometry == "floor_mass_plus_positive_continuum" {
            task_warnings.push(format!(
                "{benchmark}/{task}: continuous-credit scoring was analyzed only at the declared failure floor; consider threshold sensitivity at additional cut points before making intervention claims. See docs/diagnostic-spec.md."
            ));
        }
        if spec.pass_threshold.is_none()
            && matches!(
                score_geometry,
                "floor_mass_plus_positive_continuum" | "positive_continuum_without_floor_mass"
            )
            && common_floor == Some(0.0)
        {
            let has_partial_credit = observed_scores.iter().any(|&s| s > 0.0 && s < 1.0);
            if has_partial_credit {
                if spec.threshold_low != 0.22 || spec.threshold_high != 0.78 {
                    task_warnings.push(format!(
                        "{benchmark}/{task}: custom bucket thresholds (--threshold-low={}, --threshold-high={}) classify pi_hat (the all-fail rate), not cell-level score pass/fail; with failure_floor=0.0, every partial-credit score > 0 becomes policy_success=True in pi_hat, instance-matrix.jsonl, paired-discordance, set-coverage, and fragility. To set a cell-level pass cutpoint, pass --pass-threshold CUTPOINT (inclusive score >= cutpoint) or --failure-floor FLOOR (strict score > floor + epsilon).",
                        spec.threshold_low, spec.threshold_high
                    ));
                } else if score_geometry == "positive_continuum_without_floor_mass" {
                    task_warnings.push(format!(
                        "{benchmark}/{task}: positive-continuum partial-credit scores with failure_floor=0.0 treat every score > 0 as policy_success=True; --threshold-low/--threshold-high classify pi_hat buckets rather than cell-level score pass/fail. Use --pass-threshold CUTPOINT (inclusive) or --failure-floor FLOOR (strict) if a non-zero cell pass cutpoint is intended."
                    ));
                }
            }
        }

        for w in &task_warnings {
            report_warnings.push(w.clone());
        }

        let n_unavail = unavailable_ids.len();
        let mut availability_obj = json!({
            "n_available": n,
            "n_unavailable": n_unavail,
            "n_total": n + n_unavail,
            "unavailable_rate": if n + n_unavail > 0 { n_unavail as f64 / (n + n_unavail) as f64 } else { 0.0 },
            "reasons": unavailable_reasons,
            "unavailable_instance_ids": unavailable_ids,
        });
        if n_unavail > 0 {
            let total = (n + n_unavail) as f64;
            availability_obj.as_object_mut().unwrap().insert(
                "pi_hat_bracket".to_string(),
                json!({
                    "analyzed_only": pi_hat,
                    "unavailable_as_success": n_failure as f64 / total,
                    "unavailable_as_failure": (n_failure + n_unavail) as f64 / total,
                    "n_analyzed": n,
                    "n_unavailable": n_unavail,
                    "n_total_including_unavailable": n + n_unavail,
                    "unavailable_rate": n_unavail as f64 / total,
                }),
            );
            availability_obj.as_object_mut().unwrap().insert(
                "pi_hat_1_bracket".to_string(),
                json!({
                    "analyzed_only": pi_hat_1,
                    "unavailable_as_not_all_success": n_success_ceiling as f64 / total,
                    "unavailable_as_all_success": (n_success_ceiling + n_unavail) as f64 / total,
                    "n_analyzed": n,
                    "n_unavailable": n_unavail,
                    "n_total_including_unavailable": n + n_unavail,
                    "unavailable_rate": n_unavail as f64 / total,
                }),
            );
        }

        let panel_key = json!([benchmark, task, spec.baselines, spec.family, []]);

        let mut assumptions = json!({
            "complete_analyzed_panel": {
                "basis": "complete selected-policy cells only",
                "n_analyzed_instances": n,
                "selected_policy_count": spec.baselines.len(),
            },
            "failure_floor_rule": match spec.pass_threshold {
                Some(pt) => format!("instance is in the pi-hat-zero all-fail floor atom when every selected policy is unsuccessful under the declared inclusive pass_threshold ({pt})"),
                None => "instance is in the pi-hat-zero all-fail floor atom when every selected policy is unsuccessful under the declared success_rule".to_string(),
            },
            "success_rule": success_rule,
            "success_override_policy": if spec.pass_threshold.is_some() {
                "declared pass_threshold overrides per-row failure_floor and success"
            } else {
                "row.success overrides score/failure_floor when present"
            },
            "epsilon": spec.epsilon,
            "interval_method": "wilson_score_95",
        });
        if let Some(pt) = spec.pass_threshold {
            let map = assumptions.as_object_mut().unwrap();
            map.insert("pass_threshold".to_string(), json!(pt));
            map.insert("pass_threshold_boundary".to_string(), json!("inclusive"));
        }

        let task_obj = json!({
            "benchmark": benchmark,
            "task": task,
            "family": spec.family,
            "instance_unit": spec.instance_unit,
            "baselines": spec.baselines,
            "n_instances": n,
            "n_failure_floor": n_failure,
            "n_non_floor": n - n_failure,
            "n_success_ceiling": n_success_ceiling,
            "pi_hat": pi_hat,
            "pi_hat_1": pi_hat_1,
            "all_success_atom": pi_hat_1,
            "saturation_ceiling": pi_hat_1,
            "pi_hat_wilson95": [pi_hat_interval.0, pi_hat_interval.1],
            "pi_hat_1_wilson95": [pi_hat_1_interval.0, pi_hat_1_interval.1],
            "non_floor_rate": non_floor_rate,
            "recoverability_ceiling": recoverability_ceiling,
            "oracle_union_recoverability": recoverability_ceiling,
            "ceiling_kind": if recoverability_ceiling.is_some() { "recoverability_ceiling" } else { "not_justified" },
            "ceiling_justification": if recoverability_ceiling.is_some() { spec.ceiling_justification.clone() } else { None },
            "bucket": bucket,
            "threshold_evidence": threshold_evidence,
            "bucket_evidence": bucket_evidence,
            "availability": availability_obj,
            "assumptions": assumptions,
            "marginal_best_score": Value::Object(score_summary(&best_scores)),
            "conditional_positive_tail": Value::Object(score_summary(&positive_scores)),
            "failure_witnesses": {
                "all_fail": { "n": all_fail_ids.len(), "instance_ids": all_fail_ids },
                "exactly_one_success": { "n": exactly_one_ids.len(), "instance_ids": exactly_one_ids },
                "all_success": { "n": all_success_ids.len(), "instance_ids": all_success_ids },
                "high_disagreement": { "n": high_disagreement_ids.len(), "instance_ids": high_disagreement_ids },
                "per_instance": Value::Object(per_instance_details),
            },
            "floor_sensitivity": {
                "epsilon": spec.epsilon,
                "observed_floor_mass": n_failure,
                "exact_floor_count": n_exact_floor,
                "near_floor_epsilon_count": n_near_floor_epsilon,
                "near_floor_epsilon_share": n_near_floor_epsilon as f64 / nf,
            },
            "per_policy": Value::Object(per_policy_json),
            "pi_hat_estimand": {
                "panel_key": panel_key,
                "conditioning_label": "overall",
                "value": pi_hat,
            },
            "methodological_warnings": task_warnings,
        });

        tasks.push(task_obj);
    }

    let report = json!({
        "schema_version": REPORT_SCHEMA_VERSION,
        "telltail_version": TELLTAIL_VERSION,
        "command": {
            "name": "analyze",
            "outcomes": outcomes_filename,
        },
        "spec": spec.to_json(),
        "input": {
            "n_rows": outcomes.len(),
            "n_selected_rows": n_selected_rows,
            "n_selected_attempt_rows": n_selected_attempt_rows,
        },
        "validation": validation,
        "methodological_warnings": report_warnings,
        "tasks": tasks,
    });

    Ok(AnalyzeOutput {
        report,
        instance_matrix_rows,
        always_wrong_rows,
        witness_rows,
    })
}

pub fn write_analysis_outputs(out_dir: &Path, output: &AnalyzeOutput) -> Result<(), String> {
    if let Some(reason) = scan_public_value("analysis summary", &output.report) {
        return Err(format!("refusing to write analysis summary: {reason}"));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating {}: {e}", out_dir.display()))?;

    fs::write(
        out_dir.join("summary.json"),
        render_report_json(&output.report)?,
    )
    .map_err(|e| format!("failed writing summary.json: {e}"))?;

    let mut imf = BufWriter::with_capacity(
        64 * 1024,
        File::create(out_dir.join("instance-matrix.jsonl"))
            .map_err(|e| format!("failed creating instance-matrix.jsonl: {e}"))?,
    );
    for row in &output.instance_matrix_rows {
        serde_json::to_writer(&mut imf, row)
            .map_err(|e| format!("failed writing instance-matrix.jsonl: {e}"))?;
        imf.write_all(b"\n")
            .map_err(|e| format!("failed writing instance-matrix.jsonl: {e}"))?;
    }

    let mut awf = BufWriter::with_capacity(
        64 * 1024,
        File::create(out_dir.join("always-wrong.jsonl"))
            .map_err(|e| format!("failed creating always-wrong.jsonl: {e}"))?,
    );
    for row in &output.always_wrong_rows {
        serde_json::to_writer(&mut awf, row)
            .map_err(|e| format!("failed writing always-wrong.jsonl: {e}"))?;
        awf.write_all(b"\n")
            .map_err(|e| format!("failed writing always-wrong.jsonl: {e}"))?;
    }

    let mut wf = BufWriter::with_capacity(
        64 * 1024,
        File::create(out_dir.join("witnesses.jsonl"))
            .map_err(|e| format!("failed creating witnesses.jsonl: {e}"))?,
    );
    for row in &output.witness_rows {
        serde_json::to_writer(&mut wf, row)
            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
        wf.write_all(b"\n")
            .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
    }

    Ok(())
}

pub fn headline_digest_text(report: &Value) -> String {
    let Some(tasks) = report.get("tasks").and_then(|v| v.as_array()) else {
        return String::new();
    };
    let mut lines = Vec::new();
    for task in tasks {
        let benchmark = task.get("benchmark").and_then(|v| v.as_str()).unwrap_or("");
        let task_name = task.get("task").and_then(|v| v.as_str()).unwrap_or("");
        let pi_hat = task
            .get("pi_hat")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        let pi_hat_1 = task
            .get("pi_hat_1")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        let ci = task.get("pi_hat_wilson95").and_then(|v| v.as_array());
        let ci_text = match ci {
            Some(a) if a.len() == 2 => {
                if let (Some(l), Some(h)) = (a[0].as_f64(), a[1].as_f64()) {
                    format!(" Wilson95=[{l:.3}, {h:.3}]")
                } else {
                    String::new()
                }
            }
            _ => String::new(),
        };
        let ci1 = task.get("pi_hat_1_wilson95").and_then(|v| v.as_array());
        let ci1_text = match ci1 {
            Some(a) if a.len() == 2 => {
                if let (Some(l), Some(h)) = (a[0].as_f64(), a[1].as_f64()) {
                    format!(" pi_hat_1_Wilson95=[{l:.3}, {h:.3}]")
                } else {
                    String::new()
                }
            }
            _ => String::new(),
        };
        let bucket = task.get("bucket").and_then(|v| v.as_str()).unwrap_or("");
        let be = task.get("bucket_evidence");
        let status = be
            .and_then(|b| b.get("claim_status"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let stability = be
            .and_then(|b| b.get("stability"))
            .and_then(|v| v.as_str())
            .unwrap_or("");

        lines.push(format!(
            "{benchmark}/{task_name}: pi_hat={pi_hat:.3}{ci_text} pi_hat_1={pi_hat_1:.3}{ci1_text} bucket={bucket} status={status} stability={stability}"
        ));

        if let Some(est) = task.get("pi_hat_estimand").and_then(|v| v.as_object())
            && let Some(panel_key) = est.get("panel_key")
        {
            let conditioning = est
                .get("conditioning_label")
                .and_then(|v| v.as_str())
                .unwrap_or("overall");
            let panel_key_text = format_python_inline_json(panel_key);
            lines.push(format!(
                "  estimand: conditioning={conditioning}; panel_key={panel_key_text}"
            ));
        }

        if let Some(interp) = be
            .and_then(|b| b.get("interpretation"))
            .and_then(|v| v.as_str())
        {
            lines.push(format!("  bucket: {interp}"));
        }

        if let Some(plan) = headline_sample_size_text(task) {
            lines.push(format!("  sampling-plan: {plan}"));
        }

        if let Some(pp) = task.get("per_policy").and_then(|v| v.as_object()) {
            let mut keys: Vec<&String> = pp.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .filter_map(|p| {
                    let d = pp.get(p)?.as_object()?;
                    let n = d.get("n")?.as_u64()?;
                    let ns = d.get("n_success")?.as_u64()?;
                    let rate = d.get("success_rate")?.as_f64()?;
                    Some(format!("{p} {ns}/{n}={rate:.3}"))
                })
                .collect();
            if !parts.is_empty() {
                lines.push(format!("  per-policy: {}", parts.join("; ")));
            }
        }

        if let Some(fw) = task.get("failure_witnesses").and_then(|v| v.as_object()) {
            let parts: Vec<String> = [
                "all_fail",
                "exactly_one_success",
                "all_success",
                "high_disagreement",
            ]
            .iter()
            .filter_map(|&cat| {
                let n = fw.get(cat)?.get("n")?.as_u64()?;
                Some(format!("{cat}={n}"))
            })
            .collect();
            if !parts.is_empty() {
                lines.push(format!("  witnesses: {}", parts.join(" ")));
            }
        }

        if let Some(warns) = task
            .get("methodological_warnings")
            .and_then(|v| v.as_array())
        {
            let ws: Vec<&str> = warns.iter().filter_map(|v| v.as_str()).collect();
            if !ws.is_empty() {
                lines.push(format!("  warnings: {}", ws.join(" | ")));
            }
        }
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    }
}

fn headline_sample_size_text(task: &Value) -> Option<String> {
    let be = task.get("bucket_evidence")?.as_object()?;
    let guidance = be.get("sample_size_guidance")?.as_object()?;
    let mut candidates: Vec<(&str, &Map<String, Value>)> = Vec::new();
    if guidance.contains_key("status") {
        let rel = be
            .get("relevant_threshold")
            .and_then(|v| v.as_str())
            .unwrap_or("threshold");
        candidates.push((rel, guidance));
    } else {
        for (k, v) in guidance {
            if let Some(m) = v.as_object() {
                candidates.push((k.as_str(), m));
            }
        }
    }
    let mut binding: Option<(&str, &Map<String, Value>, u64)> = None;
    for (boundary, entry) in candidates {
        if entry.get("status").and_then(|v| v.as_str()) != Some("needs_more_instances") {
            continue;
        }
        let Some(additional) = entry
            .get("additional_instances_needed")
            .and_then(|v| v.as_u64())
        else {
            continue;
        };
        if binding.is_none_or(|b| additional > b.2) {
            binding = Some((boundary, entry, additional));
        }
    }
    let (boundary, entry, additional) = binding?;
    let planned_n = entry.get("planned_total_n").and_then(|v| v.as_u64())?;
    let conf = entry
        .get("confidence")
        .and_then(|v| v.as_f64())
        .map(|c| format!("{}%", (c * 100.0).round() as u64))
        .unwrap_or_else(|| "declared confidence".to_string());
    Some(format!(
        "+{additional} instances to resolve the {boundary} threshold at {conf} (planned_total_n={planned_n})"
    ))
}

/// Classify `pi_hat` into `Mediocristan`, `Mixed`, or `Extremistan` using declared thresholds
/// (package defaults `0.22`/`0.78` are unvalidated heuristics, not universal constants).
///
/// Regime vocabulary follows `taleb-2007-black-swan` (Taleb 2007) and `taleb-2020-incerto` (Taleb 2020).
fn classify_bucket(pi_hat: f64, threshold_low: f64, threshold_high: f64) -> &'static str {
    if pi_hat <= threshold_low {
        "Mediocristan"
    } else if pi_hat >= threshold_high {
        "Extremistan"
    } else {
        "Mixed"
    }
}

fn round_half_up(value: f64) -> usize {
    (value + 0.5).floor().max(0.0) as usize
}

#[allow(clippy::too_many_arguments)]
fn build_threshold_evidence(
    estimate: f64,
    n: usize,
    event_count: usize,
    interval: (f64, f64),
    threshold_low: f64,
    threshold_high: f64,
    threshold_source: &str,
    threshold_rationale: Option<&str>,
) -> Result<Value, String> {
    Ok(json!({
        "estimand": "failure_floor_mass",
        "estimate": estimate,
        "n": n,
        "event_count": event_count,
        "n_failure_floor": event_count,
        "thresholds": {
            "low": threshold_low,
            "high": threshold_high,
            "source": threshold_source,
            "rationale": threshold_rationale,
        },
        "threshold_source": threshold_source,
        "threshold_rationale": threshold_rationale,
        "wilson95": [interval.0, interval.1],
        "low_threshold": build_threshold_status(estimate, n, event_count, interval, threshold_low)?,
        "high_threshold": build_threshold_status(estimate, n, event_count, interval, threshold_high)?,
        "caveat": "Wilson and exact-binomial threshold evidence treat benchmark instances as exchangeable sampling units.",
    }))
}

/// Evaluate Wilson 95% interval relation (`wilson-1927`) and exact two-sided binomial p-value
/// against a declared threshold, plus plug-in sample-size planning guidance.
fn build_threshold_status(
    estimate: f64,
    n: usize,
    successes: usize,
    interval: (f64, f64),
    threshold: f64,
) -> Result<Value, String> {
    let (low, high) = interval;
    let p_value = exact_binomial_two_sided_pvalue(successes, n, threshold)?;
    let alpha = 0.05;
    let (relation, claim_status) = if low > threshold {
        ("above", "wilson_interval_above_threshold")
    } else if high < threshold {
        ("below", "wilson_interval_below_threshold")
    } else {
        ("crosses", "wilson_interval_crosses_threshold")
    };
    let guidance = build_sample_size_guidance(
        estimate,
        n,
        successes,
        interval,
        threshold,
        relation,
        THRESHOLD_GUIDANCE_MAX_TOTAL_N,
    )?;

    Ok(json!({
        "threshold": threshold,
        "distance": estimate - threshold,
        "interval_relation": relation,
        "claim_status": claim_status,
        "exact_binomial_alpha": alpha,
        "exact_binomial_status": if p_value < alpha {
            "reject_equal_threshold"
        } else {
            "not_rejected_equal_threshold"
        },
        "exact_binomial_p_equal_threshold_two_sided": p_value,
        "sample_size_guidance": guidance,
    }))
}

/// Plug-in Wilson 95% (`wilson-1927`) sample-size planner estimating additional exchangeable
/// instances needed for the Wilson interval to clear `threshold`, capped at `max_total_n`.
fn build_sample_size_guidance(
    estimate: f64,
    n: usize,
    event_count: usize,
    interval: (f64, f64),
    threshold: f64,
    interval_relation: &str,
    max_total_n: usize,
) -> Result<Value, String> {
    let base = |status: &str,
                target_relation: &str,
                additional: Option<usize>,
                planned_n: Option<usize>,
                planned_events: Option<usize>,
                planned_ci: Option<(f64, f64)>| {
        json!({
            "method": "wilson_plug_in_observed_rate",
            "assumption": "Planning guidance only: additional exchangeable instances are assumed to follow the same observed event rate. This is not a guarantee about future data.",
            "confidence": 0.95,
            "current_n": n,
            "current_event_count": event_count,
            "current_estimate": estimate,
            "threshold": threshold,
            "max_planning_n": max_total_n,
            "planning_event_count_rule": "current_event_count + round_half_up(current_estimate * additional_instances)",
            "status": status,
            "target_relation": target_relation,
            "additional_instances_needed": additional,
            "planned_total_n": planned_n,
            "planned_event_count": planned_events,
            "planned_wilson95": planned_ci.map(|(l, h)| json!([l, h])),
        })
    };

    if interval_relation != "crosses" {
        return Ok(base(
            "already_stable",
            interval_relation,
            Some(0),
            Some(n),
            Some(event_count),
            Some(interval),
        ));
    }
    if (estimate - threshold).abs() <= 1e-15 {
        return Ok(base(
            "not_estimable_at_observed_threshold",
            "none",
            None,
            None,
            None,
            None,
        ));
    }
    let target_relation = if estimate > threshold {
        "above"
    } else {
        "below"
    };
    for total_n in (n + 1)..=max_total_n {
        let additional = total_n - n;
        let planned_event_count = event_count + round_half_up(estimate * additional as f64);
        let planned_interval = wilson_interval(planned_event_count, total_n, Z_95)?;
        if (target_relation == "above" && planned_interval.0 > threshold)
            || (target_relation == "below" && planned_interval.1 < threshold)
        {
            return Ok(base(
                "needs_more_instances",
                target_relation,
                Some(additional),
                Some(total_n),
                Some(planned_event_count),
                Some(planned_interval),
            ));
        }
    }
    Ok(base(
        "not_found_within_cap",
        target_relation,
        None,
        None,
        None,
        None,
    ))
}

fn build_bucket_evidence(bucket: &str, threshold_evidence: &Value) -> Value {
    let low = &threshold_evidence["low_threshold"];
    let high = &threshold_evidence["high_threshold"];
    match bucket {
        "Extremistan" => {
            let rel = high["interval_relation"].as_str().unwrap_or("");
            let stable = rel == "above";
            json!({
                "bucket": bucket,
                "stability": if stable { "stable" } else { "boundary_unstable" },
                "claim_status": if stable { "stable_extremistan" } else { "preliminary_extremistan" },
                "relevant_threshold": "high",
                "interval_relation": rel,
                "wilson_claim_status": high["claim_status"],
                "exact_binomial_status": high["exact_binomial_status"],
                "sample_size_guidance": high["sample_size_guidance"],
                "interpretation": if stable {
                    "Point estimate and Wilson interval are above the declared high shared-failure threshold; bucket assignment is stable under the declared thresholds."
                } else {
                    "Point estimate lands above the declared high shared-failure threshold, but the Wilson interval crosses it; treat as preliminary high shared-failure evidence, not a stable bucket assignment."
                },
            })
        }
        "Mediocristan" => {
            let rel = low["interval_relation"].as_str().unwrap_or("");
            let stable = rel == "below";
            json!({
                "bucket": bucket,
                "stability": if stable { "stable" } else { "boundary_unstable" },
                "claim_status": if stable { "stable_mediocristan" } else { "preliminary_mediocristan" },
                "relevant_threshold": "low",
                "interval_relation": rel,
                "wilson_claim_status": low["claim_status"],
                "exact_binomial_status": low["exact_binomial_status"],
                "sample_size_guidance": low["sample_size_guidance"],
                "interpretation": if stable {
                    "Point estimate and Wilson interval are below the declared low shared-failure threshold; bucket assignment is stable under the declared thresholds."
                } else {
                    "Point estimate lands below the declared low shared-failure threshold, but the Wilson interval crosses it; treat as preliminary low shared-failure evidence, not a stable bucket assignment."
                },
            })
        }
        _ => {
            let low_rel = low["interval_relation"].as_str().unwrap_or("");
            let high_rel = high["interval_relation"].as_str().unwrap_or("");
            let stable = low_rel == "above" && high_rel == "below";
            let mut crossed = Vec::new();
            if low_rel == "crosses" {
                crossed.push("low");
            }
            if high_rel == "crosses" {
                crossed.push("high");
            }
            json!({
                "bucket": bucket,
                "stability": if stable { "stable" } else { "boundary_unstable" },
                "claim_status": if stable { "stable_mixed" } else { "preliminary_mixed" },
                "relevant_threshold": "low_high",
                "interval_relation": { "low": low_rel, "high": high_rel },
                "crossed_boundaries": crossed,
                "wilson_claim_status": { "low": low["claim_status"], "high": high["claim_status"] },
                "exact_binomial_status": { "low": low["exact_binomial_status"], "high": high["exact_binomial_status"] },
                "sample_size_guidance": { "low": low["sample_size_guidance"], "high": high["sample_size_guidance"] },
                "interpretation": if stable {
                    "Wilson interval sits between the declared low and high shared-failure thresholds; mixed bucket assignment is stable under the declared thresholds."
                } else {
                    "Point estimate lands between declared thresholds, but the Wilson interval crosses at least one boundary; treat the mixed bucket label as preliminary."
                },
            })
        }
    }
}

fn score_summary(scores: &[f64]) -> Map<String, Value> {
    let mut map = Map::new();
    if scores.is_empty() {
        map.insert("n".to_string(), json!(0));
        map.insert("mean".to_string(), Value::Null);
        map.insert("median".to_string(), Value::Null);
        map.insert("min".to_string(), Value::Null);
        map.insert("max".to_string(), Value::Null);
        return map;
    }
    let mut ordered = scores.to_vec();
    ordered.sort_by(|a, b| a.total_cmp(b));
    let n = ordered.len();
    let sum: f64 = ordered.iter().sum();
    let mean = sum / n as f64;
    let median = if n % 2 == 1 {
        ordered[n / 2]
    } else {
        (ordered[n / 2 - 1] + ordered[n / 2]) / 2.0
    };
    map.insert("n".to_string(), json!(n));
    map.insert("mean".to_string(), json!(mean));
    map.insert("median".to_string(), json!(median));
    map.insert("min".to_string(), json!(ordered[0]));
    map.insert("max".to_string(), json!(ordered[n - 1]));
    map
}

fn round_12_bits(value: f64) -> i64 {
    (value * 1e12).round() as i64
}

/// Classify observed score support geometry (binary vs. floor-mass plus positive continuum)
/// to trigger threshold-sensitivity warnings (`taleb-2019-payoff`; `lambert-1992`).
fn classify_score_geometry(
    best_scores: &[f64],
    positive_scores: &[f64],
    observed_scores: &[f64],
    baseline_count: usize,
) -> &'static str {
    let distinct_positive: BTreeSet<i64> =
        positive_scores.iter().map(|&s| round_12_bits(s)).collect();
    let is_binary_scores = observed_scores.iter().all(|&s| {
        let r = round_12_bits(s);
        r == 0 || r == 1_000_000_000_000
    });
    let has_floor_mass = best_scores.len() > positive_scores.len();
    if distinct_positive.len() <= 1 {
        if is_binary_scores && baseline_count > 1 {
            "multi_baseline_binary_joint_failure"
        } else if !is_binary_scores && has_floor_mass {
            "floor_mass_plus_degenerate_positive_tail"
        } else {
            "binary_or_degenerate"
        }
    } else if has_floor_mass {
        "floor_mass_plus_positive_continuum"
    } else {
        "positive_continuum_without_floor_mass"
    }
}

fn common_failure_floor(measured_entries: &[(&str, Vec<Option<&OutcomeRow>>)]) -> Option<f64> {
    let mut first_bits: Option<u64> = None;
    for (_, slots) in measured_entries {
        for row in slots.iter().flatten() {
            let bits = row.failure_floor.to_bits();
            match first_bits {
                None => first_bits = Some(bits),
                Some(b) if b != bits => return None,
                Some(_) => {}
            }
        }
    }
    first_bits.map(f64::from_bits)
}

fn build_threshold_status_not_applicable(threshold: f64) -> Value {
    json!({
        "threshold": threshold,
        "distance": Value::Null,
        "interval_relation": "not_applicable",
        "claim_status": "not_applicable",
        "exact_binomial_status": "not_applicable",
        "exact_binomial_alpha": 0.05,
        "exact_binomial_p_equal_threshold_two_sided": Value::Null,
        "sample_size_guidance": {
            "status": "not_applicable",
            "reason": "degenerate_no_panel",
            "method": "wilson_plug_in_observed_rate",
            "assumption": "No observed complete panel exists, so there is no observed rate to plug in.",
            "current_n": 0,
            "current_event_count": Value::Null,
            "target_relation": Value::Null,
            "additional_instances_needed": Value::Null,
            "planned_total_n": Value::Null,
            "planned_event_count": Value::Null,
            "planned_wilson95": Value::Null,
        },
    })
}

fn build_threshold_evidence_not_applicable(spec: &AnalysisSpec) -> Value {
    json!({
        "status": "not_applicable",
        "reason": "degenerate_no_panel",
        "estimand": "failure_floor_mass",
        "estimate": Value::Null,
        "n": 0,
        "event_count": Value::Null,
        "n_failure_floor": Value::Null,
        "thresholds": {
            "low": spec.threshold_low,
            "high": spec.threshold_high,
            "source": spec.threshold_source,
            "rationale": spec.threshold_rationale,
        },
        "threshold_source": spec.threshold_source,
        "threshold_rationale": spec.threshold_rationale,
        "wilson95": [Value::Null, Value::Null],
        "low_threshold": build_threshold_status_not_applicable(spec.threshold_low),
        "high_threshold": build_threshold_status_not_applicable(spec.threshold_high),
        "caveat": "No threshold evidence is computed when no complete selected-policy panel exists.",
    })
}

fn build_bucket_evidence_not_applicable() -> Value {
    json!({
        "bucket": "not_applicable",
        "stability": "not_applicable",
        "claim_status": "not_applicable",
        "relevant_threshold": Value::Null,
        "interval_relation": "not_applicable",
        "wilson_claim_status": "not_applicable",
        "exact_binomial_status": "not_applicable",
        "sample_size_guidance": Value::Null,
        "interpretation": "No complete selected-policy panel exists, so Telltail does not assign a shared-failure bucket.",
    })
}

fn build_degenerate_no_panel_task(
    benchmark: &str,
    task: &str,
    spec: &AnalysisSpec,
    success_rule: &str,
    unavailable_ids: Vec<String>,
    unavailable_reasons: BTreeMap<String, usize>,
    report_warnings: &mut Vec<String>,
) -> Value {
    let n_unavail = unavailable_ids.len();
    let degenerate_reason = if n_unavail > 0 {
        "no_available_selected_policy_panel"
    } else {
        "no_complete_selected_policy_panel"
    };

    let mut task_warnings = if degenerate_reason == "no_available_selected_policy_panel" {
        vec![
            format!(
                "{benchmark}/{task}: no measured selected-policy panel remains after availability filtering under missing_policy={}; pi-hat-zero (`pi_hat`) and threshold evidence are not applicable.",
                spec.missing_policy
            ),
            format!(
                "{benchmark}/{task}: availability filtering excluded every structurally complete instance; inspect the availability ledger instead of treating this as a zero-rate estimate."
            ),
        ]
    } else {
        vec![format!(
            "{benchmark}/{task}: no complete selected-policy panel under missing_policy={}; pi-hat-zero (`pi_hat`) and threshold evidence are not applicable.",
            spec.missing_policy
        )]
    };
    if spec.threshold_source == "package_default_unvalidated" {
        task_warnings.push(format!(
            "{benchmark}/{task}: threshold_source=package_default_unvalidated; bucket labels use Telltail's package defaults, but no bucket is assigned because no complete panel exists."
        ));
    }
    for w in &task_warnings {
        report_warnings.push(w.clone());
    }

    let availability_obj = json!({
        "n_available": 0,
        "n_unavailable": n_unavail,
        "n_total": n_unavail,
        "unavailable_rate": if n_unavail > 0 { 1.0 } else { 0.0 },
        "reasons": unavailable_reasons,
        "unavailable_instance_ids": unavailable_ids,
    });

    let mut per_policy_json = Map::new();
    for policy in &spec.baselines {
        let mut summary = score_summary(&[]);
        summary.insert("n_success".to_string(), json!(0));
        summary.insert("success_rate".to_string(), Value::Null);
        per_policy_json.insert(policy.clone(), Value::Object(summary));
    }

    let panel_key = json!([benchmark, task, spec.baselines, spec.family, []]);

    let mut assumptions = json!({
        "complete_analyzed_panel": {
            "basis": "complete selected-policy cells only",
            "n_analyzed_instances": 0,
            "selected_policy_count": spec.baselines.len(),
        },
        "failure_floor_rule": match spec.pass_threshold {
            Some(pt) => format!("instance is in the pi-hat-zero all-fail floor atom when every selected policy is unsuccessful under the declared inclusive pass_threshold ({pt})"),
            None => "instance is in the pi-hat-zero all-fail floor atom when every selected policy is unsuccessful under the declared success_rule".to_string(),
        },
        "success_rule": success_rule,
        "success_override_policy": if spec.pass_threshold.is_some() {
            "declared pass_threshold overrides per-row failure_floor and success"
        } else {
            "row.success overrides score/failure_floor when present"
        },
        "epsilon": spec.epsilon,
        "interval_method": "wilson_score_95",
    });
    if let Some(pt) = spec.pass_threshold {
        let map = assumptions.as_object_mut().unwrap();
        map.insert("pass_threshold".to_string(), json!(pt));
        map.insert("pass_threshold_boundary".to_string(), json!("inclusive"));
    }

    json!({
        "benchmark": benchmark,
        "task": task,
        "family": spec.family,
        "instance_unit": spec.instance_unit,
        "baselines": spec.baselines,
        "n_instances": 0,
        "n_failure_floor": Value::Null,
        "n_non_floor": Value::Null,
        "n_success_ceiling": Value::Null,
        "pi_hat": Value::Null,
        "pi_hat_1": Value::Null,
        "all_success_atom": Value::Null,
        "saturation_ceiling": Value::Null,
        "pi_hat_wilson95": [Value::Null, Value::Null],
        "pi_hat_1_wilson95": [Value::Null, Value::Null],
        "non_floor_rate": Value::Null,
        "recoverability_ceiling": Value::Null,
        "oracle_union_recoverability": Value::Null,
        "ceiling_kind": "not_applicable",
        "ceiling_justification": Value::Null,
        "bucket": "not_applicable",
        "threshold_evidence": build_threshold_evidence_not_applicable(spec),
        "bucket_evidence": build_bucket_evidence_not_applicable(),
        "availability": availability_obj,
        "assumptions": assumptions,
        "marginal_best_score": Value::Object(score_summary(&[])),
        "conditional_positive_tail": Value::Object(score_summary(&[])),
        "failure_witnesses": {
            "all_fail": { "n": 0, "instance_ids": [] },
            "exactly_one_success": { "n": 0, "instance_ids": [] },
            "all_success": { "n": 0, "instance_ids": [] },
            "high_disagreement": { "n": 0, "instance_ids": [] },
            "per_instance": {},
        },
        "floor_sensitivity": {
            "epsilon": spec.epsilon,
            "observed_floor_mass": Value::Null,
            "exact_floor_count": Value::Null,
            "near_floor_epsilon_count": Value::Null,
            "near_floor_epsilon_share": Value::Null,
        },
        "per_policy": Value::Object(per_policy_json),
        "pi_hat_estimand": {
            "panel_key": panel_key,
            "conditioning_label": "overall",
            "value": Value::Null,
        },
        "methodological_warnings": task_warnings,
    })
}

fn format_python_inline_json(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(format_python_inline_json).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> = entries
                .into_iter()
                .map(|(k, v)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(k).unwrap_or_default(),
                        format_python_inline_json(v)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

pub fn analyze_compact_json(report: &Value, out_dir: Option<&Path>) -> Value {
    let out_text = out_dir.map(|p| p.display().to_string());
    let full_summary = out_dir.map(|p| format!("{}/summary.json", p.display()));
    let tasks = report
        .get("tasks")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut headline = Vec::with_capacity(tasks.len());
    for task in &tasks {
        let ci = task.get("pi_hat_wilson95").and_then(|v| v.as_array());
        let ci_low = ci.and_then(|a| a.first()).and_then(|v| v.as_f64());
        let ci_high = ci.and_then(|a| a.get(1)).and_then(|v| v.as_f64());
        let ci1 = task.get("pi_hat_1_wilson95").and_then(|v| v.as_array());
        let ci1_low = ci1.and_then(|a| a.first()).and_then(|v| v.as_f64());
        let ci1_high = ci1.and_then(|a| a.get(1)).and_then(|v| v.as_f64());
        let be = task.get("bucket_evidence");
        let est = task.get("pi_hat_estimand");
        let panel_key_str = est
            .and_then(|e| e.get("panel_key"))
            .map(format_python_inline_json);
        let warns = task
            .get("methodological_warnings")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join(" | ")
            })
            .unwrap_or_default();
        let n_policies = task
            .get("baselines")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        headline.push(json!({
            "benchmark": task.get("benchmark").cloned().unwrap_or(Value::Null),
            "task": task.get("task").cloned().unwrap_or(Value::Null),
            "family": task.get("family").cloned().unwrap_or(Value::Null),
            "scope": "overall",
            "conditioning_label": est.and_then(|e| e.get("conditioning_label")).cloned().unwrap_or_else(|| json!("overall")),
            "pi_hat_panel_key": panel_key_str,
            "n_instances": task.get("n_instances").cloned().unwrap_or(Value::Null),
            "n_policies": n_policies,
            "n_success_ceiling": task.get("n_success_ceiling").cloned().unwrap_or(Value::Null),
            "pi_hat": task.get("pi_hat").cloned().unwrap_or(Value::Null),
            "pi_hat_ci_low": ci_low,
            "pi_hat_ci_high": ci_high,
            "pi_hat_1": task.get("pi_hat_1").cloned().unwrap_or(Value::Null),
            "pi_hat_1_ci_low": ci1_low,
            "pi_hat_1_ci_high": ci1_high,
            "all_success_atom": task.get("all_success_atom").cloned().unwrap_or(Value::Null),
            "saturation_ceiling": task.get("saturation_ceiling").cloned().unwrap_or(Value::Null),
            "bucket": task.get("bucket").cloned().unwrap_or(Value::Null),
            "bucket_claim_status": be.and_then(|b| b.get("claim_status")).cloned().unwrap_or(Value::Null),
            "bucket_stability": be.and_then(|b| b.get("stability")).cloned().unwrap_or(Value::Null),
            "bucket_interpretation": be.and_then(|b| b.get("interpretation")).cloned().unwrap_or(Value::Null),
            "threshold_source": task.get("threshold_evidence").and_then(|t| t.get("threshold_source")).cloned().unwrap_or(Value::Null),
            "threshold_rationale": task.get("threshold_evidence").and_then(|t| t.get("threshold_rationale")).cloned().unwrap_or(Value::Null),
            "warnings": warns,
        }));
    }
    json!({
        "schema_version": "telltail.analyze_compact.v0",
        "report_schema_version": report.get("schema_version").cloned().unwrap_or(Value::Null),
        "out": out_text,
        "spec": report.get("spec").cloned().unwrap_or(Value::Null),
        "headline": headline,
        "methodological_warnings": report.get("methodological_warnings").cloned().unwrap_or_else(|| json!([])),
        "full_summary": full_summary,
    })
}

pub fn analyze_receipt_json(report: &Value, out_dir: Option<&Path>) -> Value {
    let out_text = out_dir.map(|p| p.display().to_string()).unwrap_or_default();
    let tasks = report
        .get("tasks")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let warnings_count = report
        .get("methodological_warnings")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let task_briefs: Vec<Value> = tasks
        .iter()
        .map(|task| {
            let assumptions = task.get("assumptions");
            json!({
                "benchmark": task.get("benchmark").cloned().unwrap_or(Value::Null),
                "task": task.get("task").cloned().unwrap_or(Value::Null),
                "n_analyzed_instances": task.get("n_instances").cloned().unwrap_or(Value::Null),
                "pi_hat": task.get("pi_hat").cloned().unwrap_or(Value::Null),
                "pi_hat_1": task.get("pi_hat_1").cloned().unwrap_or(Value::Null),
                "bucket": task.get("bucket").cloned().unwrap_or(Value::Null),
                "success_rule": assumptions.and_then(|a| a.get("success_rule")).cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    json!({
        "schema_version": "telltail.analyze_receipt.v0",
        "report_schema_version": report.get("schema_version").cloned().unwrap_or(Value::Null),
        "written": out_dir.is_some(),
        "out": out_text,
        "n_tasks": tasks.len(),
        "tasks": task_briefs,
        "warnings_count": warnings_count,
        "artifacts": [
            "summary.json",
            "instance-matrix.jsonl",
            "always-wrong.jsonl",
            "witnesses.jsonl",
        ],
    })
}
