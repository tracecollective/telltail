//! Verdict-fragility (flip-number) surfaces with witness certificates.

use crate::contracts::{render_compact_sorted_json, render_report_json, scan_public_value};
use crate::intervals::{Z_95, wilson_interval};
use crate::paired_discordance::{load_panels, source_labels};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const FRAGILITY_SCHEMA_VERSION: &str = "telltail.fragility.v0";
pub const REVERSAL_CONVENTION: &str = "non_strict";
pub const FRAGILITY_CLAIM_BOUNDARY: &str = "flip_number is the exact minimum count of whole-instance removals that reverses this realized panel verdict under the non-strict reversal convention. It measures arithmetic robustness of the verdict, not sampling uncertainty, not an influence measure for non-additive models, and it does not license a policy leaderboard.";

pub const FRAGILITY_FORBIDDEN_INTERPRETATIONS: &[&str] = &[
    "leaderboard ranking",
    "sampling uncertainty or confidence statement",
    "influence measure for non-additive models or fitted rankings",
    "causal effect of a policy",
    "cost-quality or deployable routing claim",
    "proof that the example removal set is the unique minimal set",
];

pub const FRAGILITY_CITATIONS: &[&str] = &[
    "Telltail-originated exact removal count for additive panel verdicts; conceptual neighbors: Walsh et al. 2014 (clinical fragility index), Broderick, Giordano, and Meager 2020 (AMIP data-dropping robustness), Freund and Hopkins 2023 (certified removal counts), Xia 2012 (margin of victory).",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateFlip {
    pub remove_from_side_a: usize,
    pub remove_from_side_b: usize,
    pub total: usize,
}

/// Exact minimum whole-instance removals reversing `k1/n1 > k2/n2` under the non-strict
/// reversal convention (`rem_k1/rem_n1 <= k2/rem_n2`, with emptied side treated as rate 0),
/// using exact `u128` cross-multiplied integer arithmetic throughout.
///
/// # References
/// - Telltail-originated exact removal count for additive panel verdicts; conceptual neighbors:
///   Walsh et al. (2014) (clinical fragility index, *J. Clinical Epidemiology*),
///   Broderick, Giordano & Meager (2020) (AMIP data-dropping robustness, arXiv:2011.14999),
///   Freund & Hopkins (2023) (certified removal counts), and Xia (2012) (margin of victory).
pub fn exact_flip_number_rates(
    k1: usize,
    n1: usize,
    k2: usize,
    n2: usize,
) -> Result<RateFlip, String> {
    if k1 > n1 || k2 > n2 {
        return Err("counts cannot exceed panel sizes".to_string());
    }
    if n1 == 0 || n2 == 0 {
        return Err("both sides must have at least one instance".to_string());
    }
    let k1_128 = k1 as u128;
    let n1_128 = n1 as u128;
    let k2_128 = k2 as u128;
    let n2_128 = n2 as u128;
    if k1_128 * n2_128 <= k2_128 * n1_128 {
        return Err("verdict does not hold: k1/n1 must strictly exceed k2/n2".to_string());
    }

    let mut best: Option<RateFlip> = None;
    let max_removable_low = n2 - k2;

    for a in 0..=k1 {
        let rem_k1 = (k1 - a) as u128;
        let rem_n1 = (n1 - a) as u128;
        let b: usize = if rem_n1 == 0 || rem_k1 * n2_128 <= k2_128 * rem_n1 {
            0
        } else if k2 == 0 {
            continue;
        } else {
            let max_rem_n2 = (k2_128 * rem_n1) / rem_k1;
            let needed = n2_128.saturating_sub(max_rem_n2) as usize;
            if needed > max_removable_low {
                continue;
            }
            needed
        };

        let total = a + b;
        if best.is_none_or(|cur| total < cur.total) {
            best = Some(RateFlip {
                remove_from_side_a: a,
                remove_from_side_b: b,
                total,
            });
            if total == 0 {
                break;
            }
        }
    }

    best.ok_or_else(|| "no reversal found for a holding verdict".to_string())
}

/// Self-verify a [`RateFlip`] certificate by checking that removing `(a, b)` reverses
/// `k1/n1 > k2/n2` while removing one fewer from either non-zero side leaves the verdict holding.
pub fn verify_rates_certificate(
    k1: usize,
    n1: usize,
    k2: usize,
    n2: usize,
    flip: RateFlip,
) -> bool {
    let holds = |a_rem: usize, b_rem: usize| -> bool {
        let rk1 = (k1 - a_rem) as u128;
        let rn1 = (n1 - a_rem) as u128;
        let rn2 = (n2 - b_rem) as u128;
        if rn1 == 0 || rn2 == 0 {
            return false;
        }
        rk1 * rn2 > (k2 as u128) * rn1
    };

    if holds(flip.remove_from_side_a, flip.remove_from_side_b) {
        return false;
    }
    if flip.total == 0 {
        return true;
    }
    if flip.remove_from_side_a > 0 && !holds(flip.remove_from_side_a - 1, flip.remove_from_side_b) {
        return false;
    }
    if flip.remove_from_side_b > 0 && !holds(flip.remove_from_side_a, flip.remove_from_side_b - 1) {
        return false;
    }
    true
}

struct SummarySide {
    label: String,
    source_files: Vec<String>,
    statistic: String,
    count_field: &'static str,
    k: usize,
    n: usize,
    rate: f64,
    wilson95: [f64; 2],
    strata: Vec<Value>,
    pooled_over_status: &'static str,
    pooled_over_warnings: Vec<&'static str>,
}

fn load_summary_side(
    paths: &[PathBuf],
    statistic: &str,
    label: Option<&str>,
    side: &str,
) -> Result<SummarySide, String> {
    if paths.is_empty() {
        return Err(format!(
            "side {side}: at least one summary.json is required"
        ));
    }
    let count_field = match statistic {
        "pi_hat" => "n_failure_floor",
        "pi_hat_1" => "n_success_ceiling",
        other => {
            return Err(format!(
                "unsupported statistic {other:?}; supported: [\"pi_hat\", \"pi_hat_1\"]"
            ));
        }
    };
    let mut k = 0usize;
    let mut n = 0usize;
    let mut strata = Vec::new();
    let mut seen_strata = BTreeSet::new();
    let mut source_files = Vec::new();

    for path in paths {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        let payload: Value = serde_json::from_str(&text)
            .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
        let tasks = payload
            .get("tasks")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                format!(
                    "{}: no tasks[] in summary; need a telltail analyze summary.json",
                    path.display()
                )
            })?;
        source_files.push(
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string(),
        );
        for task in tasks {
            let Some(obj) = task.as_object() else {
                return Err(format!("{}: malformed tasks[] entry", path.display()));
            };
            let benchmark = obj
                .get("benchmark")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{}: tasks[] entry missing 'benchmark'", path.display()))?;
            let task_name = obj
                .get("task")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{}: tasks[] entry missing 'task'", path.display()))?;
            let task_n = obj
                .get("n_instances")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    format!(
                        "{}: tasks[] entry has non-integer 'n_instances'",
                        path.display()
                    )
                })? as usize;
            let task_k = obj
                .get(count_field)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    format!(
                        "{}: tasks[] entry has non-integer {count_field:?}",
                        path.display()
                    )
                })? as usize;
            if task_k > task_n {
                return Err(format!(
                    "{}: inconsistent counts in tasks[] entry",
                    path.display()
                ));
            }
            if !seen_strata.insert((benchmark.to_string(), task_name.to_string())) {
                return Err(format!(
                    "side {side}: duplicate benchmark/task strata across the side's summaries; each panel may be pooled into a side only once"
                ));
            }
            k += task_k;
            n += task_n;
            strata.push(json!({
                "benchmark": benchmark,
                "task": task_name,
                "n_instances": task_n,
                count_field: task_k,
            }));
        }
    }
    if n == 0 {
        return Err(format!("side {side}: zero pooled instances"));
    }
    let (low, high) = wilson_interval(k, n, Z_95)?;
    let single = strata.len() == 1;
    Ok(SummarySide {
        label: label.unwrap_or(side).to_string(),
        source_files,
        statistic: statistic.to_string(),
        count_field,
        k,
        n,
        rate: k as f64 / n as f64,
        wilson95: [low, high],
        strata,
        pooled_over_status: if single {
            "single_stratum"
        } else {
            "pooled_across_strata"
        },
        pooled_over_warnings: if single {
            Vec::new()
        } else {
            vec![
                "rate pools instances across the listed strata; it is composition-weighted and is not a per-stratum claim",
            ]
        },
    })
}

fn side_to_json(s: &SummarySide) -> Value {
    json!({
        "label": s.label,
        "source_files": s.source_files,
        "statistic": s.statistic,
        "count_field": s.count_field,
        "k": s.k,
        "n": s.n,
        "rate": s.rate,
        "wilson95": s.wilson95,
        "pooled_over": s.strata,
        "pooled_over_status": s.pooled_over_status,
        "pooled_over_warnings": s.pooled_over_warnings,
    })
}

/// Compute the exact flip number and self-verified witness certificate for an unpaired
/// two-side endpoint-rate verdict (`pi_hat` or `pi_hat_1`), with companion 95% Wilson score
/// intervals (`wilson-1927`: Wilson 1927, *JASA* 22(158):209–212).
///
/// # References
/// - Telltail-originated exact removal count; conceptual neighbors: Walsh et al. (2014),
///   Broderick, Giordano & Meager (2020), Freund & Hopkins (2023), Xia (2012).
/// - `wilson-1927`: Edwin B. Wilson (1927), *JASA* 22(158):209–212.
pub fn fragility_rates(
    summaries_a: &[PathBuf],
    summaries_b: &[PathBuf],
    statistic: &str,
    label_a: Option<&str>,
    label_b: Option<&str>,
) -> Result<Value, String> {
    let side_a = load_summary_side(summaries_a, statistic, label_a, "a")?;
    let side_b = load_summary_side(summaries_b, statistic, label_b, "b")?;
    let verdict_holds =
        (side_a.k as u128) * (side_b.n as u128) > (side_b.k as u128) * (side_a.n as u128);

    let (flip_opt, cert_val) = if verdict_holds {
        let flip = exact_flip_number_rates(side_a.k, side_a.n, side_b.k, side_b.n)?;
        let verified = verify_rates_certificate(side_a.k, side_a.n, side_b.k, side_b.n, flip);
        if !verified {
            return Err("fragility certificate failed self-verification".to_string());
        }
        let counted = if statistic == "pi_hat" {
            "at the failure floor"
        } else {
            "at the success ceiling"
        };
        let cert = json!({
            "criterion": {
                "side_a": format!("instances {counted} on side A (removals lower A's rate)"),
                "side_b": format!("instances not {counted} on side B (removals raise B's rate)"),
            },
            "class_sizes": {
                "side_a": side_a.k,
                "side_b": side_b.n - side_b.k,
            },
            "example_set": format!(
                "any {} side-A instances satisfying the criterion and any {} side-B instances satisfying the criterion; instance identifiers live in the witness artifacts of each side's analyze output (always-wrong.jsonl / witnesses/)",
                flip.remove_from_side_a, flip.remove_from_side_b
            ),
            "verified": verified,
        });
        (Some(flip), cert)
    } else {
        (None, Value::Null)
    };

    let mut warning_tags = BTreeSet::new();
    for s in [&side_a, &side_b] {
        if s.pooled_over_status == "pooled_across_strata" {
            warning_tags.insert("pooled_across_strata");
        }
    }

    let report = json!({
        "schema_version": FRAGILITY_SCHEMA_VERSION,
        "command": { "name": "fragility rates" },
        "verdict": {
            "statistic": statistic,
            "direction": "side_a_rate_strictly_exceeds_side_b_rate",
            "reversal_convention": REVERSAL_CONVENTION,
            "side_a": side_to_json(&side_a),
            "side_b": side_to_json(&side_b),
        },
        "verdict_holds": verdict_holds,
        "flip_number": flip_opt.map(|f| f.total),
        "removals": flip_opt.map(|f| json!({ "side_a": f.remove_from_side_a, "side_b": f.remove_from_side_b })),
        "flip_fraction": flip_opt.map(|f| json!({
            "of_side_a": f.remove_from_side_a as f64 / side_a.n as f64,
            "of_side_b": f.remove_from_side_b as f64 / side_b.n as f64,
            "of_total": f.total as f64 / (side_a.n + side_b.n) as f64,
        })),
        "certificate": cert_val,
        "assumptions": {
            "estimand": "exact minimum whole-instance removals reversing the pooled endpoint-rate verdict between two declared analysis sides",
            "sampling_unit": "instance_id (whole-instance removal)",
            "basis": "spectrum",
            "statistic_counts": "exact integer endpoint counts from each side's summary.json tasks[]",
            "additivity": "valid only for additive rate verdicts; rankings and changing-denominator surfaces are out of scope",
            "empty_side_convention": "a side emptied by removals has rate zero and cannot strictly exceed anything",
            "interval_method": "Wilson score intervals on each side are companion context, not inputs to the flip search",
        },
        "warning_tags": warning_tags.into_iter().collect::<Vec<_>>(),
        "claim_boundary": FRAGILITY_CLAIM_BOUNDARY,
        "forbidden_interpretations": FRAGILITY_FORBIDDEN_INTERPRETATIONS,
        "citations": FRAGILITY_CITATIONS,
    });

    Ok(report)
}

/// Compute the exact closed-form flip number (`candidate_only - baseline_only`) and witness
/// certificate for a paired within-panel policy success-rate verdict on complete matched panels.
///
/// # References
/// - Telltail-originated exact removal count for shared-denominator additive paired verdicts;
///   conceptual neighbors: Walsh et al. (2014), Broderick, Giordano & Meager (2020),
///   Freund & Hopkins (2023), Xia (2012).
pub fn fragility_paired(
    instance_matrix_paths: &[PathBuf],
    baseline_policy: &str,
    candidate_policy: &str,
    source_root: Option<&Path>,
) -> Result<Value, String> {
    if baseline_policy == candidate_policy {
        return Err("baseline and candidate policies must differ".to_string());
    }
    let labels = source_labels(instance_matrix_paths, source_root)?;
    let (panels, success_rule_by_panel) = load_panels(instance_matrix_paths, &labels)?;

    let mut comparisons = Vec::new();
    for (panel_key, rows) in &panels {
        let (source_label, source_report, benchmark, task) = panel_key;
        for policy in [baseline_policy, candidate_policy] {
            if let Some(missing_iid) = rows
                .iter()
                .find(|(_, cells)| !cells.contains_key(policy))
                .map(|(iid, _)| iid)
            {
                return Err(format!(
                    "policy {policy:?} missing from panel {panel_key:?} (first missing instance: {missing_iid})"
                ));
            }
        }

        let mut candidate_only = Vec::new();
        let mut baseline_only = Vec::new();
        for (iid, cells) in rows {
            let c = cells[candidate_policy];
            let b = cells[baseline_policy];
            if c && !b {
                candidate_only.push(iid.clone());
            } else if b && !c {
                baseline_only.push(iid.clone());
            }
        }
        let n = rows.len();
        let gap = candidate_only.len() as isize - baseline_only.len() as isize;
        let verdict_holds = gap > 0;
        let flip_number = if verdict_holds {
            Some(gap as usize)
        } else {
            None
        };
        let cert = if let Some(fl) = flip_number {
            let example_set: Vec<String> = candidate_only.iter().take(fl).cloned().collect();
            let verified = (candidate_only.len() - fl <= baseline_only.len())
                && (fl == 0 || candidate_only.len() - (fl - 1) > baseline_only.len());
            json!({
                "criterion": "instances where only the candidate policy succeeds",
                "class_size": candidate_only.len(),
                "example_set": example_set,
                "verified": verified,
            })
        } else {
            Value::Null
        };

        comparisons.push(json!({
            "source_label": source_label,
            "source_report": source_report,
            "benchmark": benchmark,
            "task": task,
            "success_rule": success_rule_by_panel[panel_key],
            "baseline_policy": baseline_policy,
            "candidate_policy": candidate_policy,
            "n_instances": n,
            "candidate_only_successes": candidate_only.len(),
            "baseline_only_successes": baseline_only.len(),
            "rate_gap": if n > 0 { Some(gap as f64 / n as f64) } else { None },
            "verdict_holds": verdict_holds,
            "flip_number": flip_number,
            "flip_fraction": flip_number.and_then(|fl| if n > 0 { Some(fl as f64 / n as f64) } else { None }),
            "certificate": cert,
        }));
    }

    let source_root_name = source_root
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    Ok(json!({
        "schema_version": FRAGILITY_SCHEMA_VERSION,
        "command": { "name": "fragility paired" },
        "source": {
            "input_matrices": labels,
            "source_root": source_root_name,
        },
        "verdict": {
            "statistic": "success_rate",
            "direction": "candidate_rate_strictly_exceeds_baseline_rate",
            "reversal_convention": REVERSAL_CONVENTION,
        },
        "comparisons": comparisons,
        "n_panels": panels.len(),
        "assumptions": {
            "estimand": "exact minimum whole-instance removals reversing the paired success-rate verdict between two declared policies on each complete matched panel",
            "sampling_unit": "matched instance_id row",
            "basis": "identity-labeled policy_success cells from instance-matrix.jsonl",
            "closed_form": "shared-denominator paired rates make the gap (candidate_only - baseline_only)/n, so flip_number = candidate_only - baseline_only exactly",
            "success_rule": "inherits the upstream Telltail analysis success rule that produced instance-matrix.jsonl",
            "additivity": "valid only for additive rate verdicts; rankings are out of scope",
        },
        "claim_boundary": FRAGILITY_CLAIM_BOUNDARY,
        "forbidden_interpretations": FRAGILITY_FORBIDDEN_INTERPRETATIONS,
        "citations": FRAGILITY_CITATIONS,
    }))
}

pub fn write_fragility_outputs(out_dir: &Path, report: &Value) -> Result<(), String> {
    if let Some(reason) = scan_public_value("fragility summary", report) {
        return Err(format!("fragility summary refused: {reason}"));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating {}: {e}", out_dir.display()))?;
    fs::write(out_dir.join("fragility.json"), render_report_json(report)?)
        .map_err(|e| format!("failed writing fragility.json: {e}"))?;

    let mut witness_rows = Vec::new();
    if let Some(comps) = report.get("comparisons").and_then(|v| v.as_array()) {
        for comp in comps {
            if let Some(examples) = comp
                .get("certificate")
                .and_then(|c| c.get("example_set"))
                .and_then(|e| e.as_array())
            {
                for iid in examples {
                    if let Some(iid_s) = iid.as_str() {
                        witness_rows.push(json!({
                            "source_label": comp.get("source_label"),
                            "source_report": comp.get("source_report"),
                            "benchmark": comp.get("benchmark"),
                            "task": comp.get("task"),
                            "baseline_policy": comp.get("baseline_policy"),
                            "candidate_policy": comp.get("candidate_policy"),
                            "category": "flip_removal_example",
                            "instance_id": iid_s,
                        }));
                    }
                }
            }
        }
    }
    if !witness_rows.is_empty() {
        let val = Value::Array(witness_rows.clone());
        if let Some(reason) = scan_public_value("fragility witnesses", &val) {
            return Err(format!("fragility witnesses refused: {reason}"));
        }
        let mut wf = File::create(out_dir.join("witnesses.jsonl"))
            .map_err(|e| format!("failed creating witnesses.jsonl: {e}"))?;
        for row in &witness_rows {
            writeln!(wf, "{}", render_compact_sorted_json(row))
                .map_err(|e| format!("failed writing witnesses.jsonl: {e}"))?;
        }
    }
    Ok(())
}
