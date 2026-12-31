//! Continuous k-trial reliability (`worst-of-n`) and capability (`best-of-n`) analysis.
//!
//! Groups repeated trial scores per `(policy, item_id)` across `n` trials and computes
//! per-item `min`, `mean`, `max`, and `spread = max - min`, then averages across items:
//! - `worst_of_n = mean(min)` — continuous generalization of `pass^n`
//! - `mean_of_n  = mean(mean)` — expected single-trial score
//! - `best_of_n  = mean(max)` — continuous generalization of `pass@n`
//! - `spread     = best_of_n - worst_of_n` — average trial-to-trial instability
//!
//! On binary `{0, 1}` scores, `worst_of_n === pass^n` and `best_of_n === pass@n` identically.

use crate::contracts::{
    locator_bare_reason, render_compact_sorted_json, render_report_json, require_finite_f64,
    require_str_id, scan_public_value,
};
use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

pub const TRIALS_REPORT_SCHEMA_VERSION: &str = "telltail.trials.v1";
pub const TELLTAIL_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const BINARY_EQUIVALENCE_NOTE: &str =
    "on {0, 1} scores, worst_of_n === pass^n and best_of_n === pass@n";

#[derive(Debug, Clone)]
pub struct TrialRow {
    pub benchmark: String,
    pub task: String,
    pub item_id: String,
    pub policy: String,
    pub score: f64,
    pub trial_id: Option<String>,
    pub available: bool,
}

impl TrialRow {
    pub fn validate(&self) -> Result<(), String> {
        require_str_id("item_id", &self.item_id)?;
        require_str_id("policy", &self.policy)?;
        if !self.benchmark.is_empty() {
            require_str_id("benchmark", &self.benchmark)?;
        }
        if !self.task.is_empty() {
            require_str_id("task", &self.task)?;
        }
        if let Some(tid) = self.trial_id.as_deref() {
            require_str_id("trial_id", tid)?;
        }

        for (name, val) in [
            ("benchmark", Some(self.benchmark.as_str())),
            ("task", Some(self.task.as_str())),
            ("item_id", Some(self.item_id.as_str())),
            ("policy", Some(self.policy.as_str())),
            ("trial_id", self.trial_id.as_deref()),
        ] {
            if let Some(v) = val
                && !v.is_empty()
                && let Some(reason) = locator_bare_reason(v)
            {
                return Err(format!(
                    "{name}={v:?} {reason}; identity fields must not carry privacy locators (local paths, URLs, or emails) — hash or strip the locator"
                ));
            }
        }

        require_finite_f64("score", self.score)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Zero-DOM streaming serde visitors for TrialRow
// ---------------------------------------------------------------------------

struct StrictNumberSeed {
    field: &'static str,
}

impl<'de> DeserializeSeed<'de> for StrictNumberSeed {
    type Value = f64;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictNumberVisitor { field: self.field })
    }
}

struct StrictNumberVisitor {
    field: &'static str,
}

impl<'de> Visitor<'de> for StrictNumberVisitor {
    type Value = f64;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a finite JSON number for {}", self.field)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(E::custom(format!(
            "{} must be a JSON number, not boolean",
            self.field
        )))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(v as f64)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(v as f64)
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        if !v.is_finite() {
            return Err(E::custom(format!(
                "{}: must be finite, got {v}",
                self.field
            )));
        }
        Ok(v)
    }
}

struct StrictOptStrSeed {
    field: &'static str,
    allow_null: bool,
}

impl<'de> DeserializeSeed<'de> for StrictOptStrSeed {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictOptStrVisitor {
            field: self.field,
            allow_null: self.allow_null,
        })
    }
}

struct StrictOptStrVisitor {
    field: &'static str,
    allow_null: bool,
}

impl<'de> Visitor<'de> for StrictOptStrVisitor {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON string for {}", self.field)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        if self.allow_null {
            Ok(None)
        } else {
            Err(E::custom(format!(
                "{} must be a JSON string, got null",
                self.field
            )))
        }
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Some(v))
    }
}

/// Accepts a string, integer, or null for trial/seed identifiers (`trial`, `trial_id`, `seed`, `attempt_id`, `replicate_id`).
struct TrialIdSeed {
    field: &'static str,
}

impl<'de> DeserializeSeed<'de> for TrialIdSeed {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(TrialIdVisitor { field: self.field })
    }
}

struct TrialIdVisitor {
    field: &'static str,
}

impl<'de> Visitor<'de> for TrialIdVisitor {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON string, integer, or null for {}", self.field)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        let trimmed = v.trim();
        if trimmed.is_empty() {
            Ok(None)
        } else {
            Ok(Some(trimmed.to_string()))
        }
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        let trimmed = v.trim();
        if trimmed.is_empty() {
            Ok(None)
        } else if trimmed.len() == v.len() {
            Ok(Some(v))
        } else {
            Ok(Some(trimmed.to_string()))
        }
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }
}

struct StrictBoolSeed {
    field: &'static str,
}

impl<'de> DeserializeSeed<'de> for StrictBoolSeed {
    type Value = bool;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictBoolVisitor { field: self.field })
    }
}

struct StrictBoolVisitor {
    field: &'static str,
}

impl<'de> Visitor<'de> for StrictBoolVisitor {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON boolean for {}", self.field)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(v)
    }
}

struct TrialRowVisitor;

impl<'de> Visitor<'de> for TrialRowVisitor {
    type Value = TrialRow;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "expected JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut benchmark = String::new();
        let mut task = String::new();
        let mut item_id: Option<String> = None;
        let mut instance_id: Option<String> = None;
        let mut policy: Option<String> = None;
        let mut score: Option<f64> = None;
        let mut available = true;
        let mut attempt_id: Option<String> = None;
        let mut replicate_id: Option<String> = None;
        let mut trial: Option<String> = None;
        let mut trial_id: Option<String> = None;
        let mut seed: Option<String> = None;
        let mut extra: Vec<String> = Vec::new();

        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            match key.as_ref() {
                "benchmark" => {
                    benchmark = map
                        .next_value_seed(StrictOptStrSeed {
                            field: "benchmark",
                            allow_null: true,
                        })?
                        .unwrap_or_default();
                }
                "task" => {
                    task = map
                        .next_value_seed(StrictOptStrSeed {
                            field: "task",
                            allow_null: true,
                        })?
                        .unwrap_or_default();
                }
                "item_id" => {
                    item_id = map.next_value_seed(StrictOptStrSeed {
                        field: "item_id",
                        allow_null: false,
                    })?;
                }
                "instance_id" => {
                    instance_id = map.next_value_seed(StrictOptStrSeed {
                        field: "instance_id",
                        allow_null: false,
                    })?;
                }
                "policy" => {
                    policy = map.next_value_seed(StrictOptStrSeed {
                        field: "policy",
                        allow_null: false,
                    })?;
                }
                "score" => {
                    score = Some(map.next_value_seed(StrictNumberSeed { field: "score" })?);
                }
                "available" => {
                    available = map.next_value_seed(StrictBoolSeed { field: "available" })?;
                }
                "attempt_id" => {
                    attempt_id = map.next_value_seed(TrialIdSeed {
                        field: "attempt_id",
                    })?;
                }
                "replicate_id" => {
                    replicate_id = map.next_value_seed(TrialIdSeed {
                        field: "replicate_id",
                    })?;
                }
                "trial" => {
                    trial = map.next_value_seed(TrialIdSeed { field: "trial" })?;
                }
                "trial_id" => {
                    trial_id = map.next_value_seed(TrialIdSeed { field: "trial_id" })?;
                }
                "seed" => {
                    seed = map.next_value_seed(TrialIdSeed { field: "seed" })?;
                }
                // Canonical OutcomeRow fields accepted without error for seamless interoperability
                "failure_floor" | "success" | "budget" | "cost" | "position" | "system_class"
                | "metadata" | "features" => {
                    map.next_value::<IgnoredAny>()?;
                }
                other => {
                    extra.push(other.to_string());
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if !extra.is_empty() {
            extra.sort_unstable();
            return Err(de::Error::custom(format!(
                "non-canonical TrialRow field(s): {}",
                extra.join(", ")
            )));
        }

        let resolved_item_id = match (item_id, instance_id) {
            (Some(a), Some(b)) if a != b => {
                return Err(de::Error::custom(format!(
                    "item_id and instance_id disagree: {a:?} != {b:?}"
                )));
            }
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => {
                return Err(de::Error::custom("item_id (or instance_id) is required"));
            }
        };

        if let (Some(a), Some(b)) = (&attempt_id, &replicate_id)
            && a != b
        {
            return Err(de::Error::custom(format!(
                "attempt_id and replicate_id aliases disagree: {a:?} != {b:?}"
            )));
        }

        let resolved_trial_id = trial_id.or(trial).or(attempt_id).or(replicate_id).or(seed);

        let policy = policy.ok_or_else(|| de::Error::custom("policy is required"))?;
        let score = score.ok_or_else(|| de::Error::custom("score is required"))?;

        let row = TrialRow {
            benchmark,
            task,
            item_id: resolved_item_id,
            policy,
            score,
            trial_id: resolved_trial_id,
            available,
        };
        row.validate().map_err(de::Error::custom)?;
        Ok(row)
    }
}

impl<'de> Deserialize<'de> for TrialRow {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TrialRowVisitor)
    }
}

pub fn strict_trial_from_value(payload: &Value) -> Result<TrialRow, String> {
    TrialRow::deserialize(payload).map_err(|e| e.to_string())
}

pub fn strict_trial_from_str(line: &str) -> Result<TrialRow, String> {
    serde_json::from_str::<TrialRow>(line).map_err(|e| e.to_string())
}

pub fn load_trial_rows_jsonl(path: &Path) -> Result<Vec<TrialRow>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let est_rows = file
        .metadata()
        .map(|m| (m.len() as usize / 140).min(1_000_000))
        .unwrap_or(0);
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut rows = Vec::with_capacity(est_rows);
    let mut line = String::with_capacity(512);
    let mut lineno = 0usize;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading {}:{}: {e}", path.display(), lineno + 1))?;
        if n == 0 {
            break;
        }
        lineno += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row = strict_trial_from_str(trimmed)
            .map_err(|e| format!("invalid trial row at {}:{lineno}: {e}", path.display()))?;
        rows.push(row);
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Core k-trial worst-of-n / mean-of-n / best-of-n analysis
// ---------------------------------------------------------------------------

pub struct TrialsOutput {
    pub report: Value,
    pub per_item_rows: Vec<Value>,
}

/// Analyze repeated trial scores per `(policy, item_id)` into `worst_of_n`, `mean_of_n`,
/// `best_of_n`, and `spread = best_of_n - worst_of_n`.
pub fn analyze_trials(
    rows: &[TrialRow],
    selected_policies: &[String],
    source_filename: Option<&str>,
) -> Result<TrialsOutput, String> {
    if rows.is_empty() {
        return Err("no trial rows found in input".to_string());
    }

    for (idx, row) in rows.iter().enumerate() {
        if let Err(e) = row.validate() {
            return Err(format!("row {}: {e}", idx + 1));
        }
    }

    let filter: Option<BTreeSet<&str>> = if selected_policies.is_empty() {
        None
    } else {
        Some(selected_policies.iter().map(|s| s.as_str()).collect())
    };

    // Group: policy -> (benchmark, task, item_id) -> Vec<f64>
    type ItemKey<'a> = (&'a str, &'a str, &'a str);
    let mut by_policy: BTreeMap<&str, BTreeMap<ItemKey<'_>, Vec<f64>>> = BTreeMap::new();
    let mut n_unavailable_rows = 0usize;
    let mut n_available_rows = 0usize;

    for row in rows {
        if let Some(ref allow) = filter
            && !allow.contains(row.policy.as_str())
        {
            continue;
        }
        if !row.available {
            n_unavailable_rows += 1;
            continue;
        }
        n_available_rows += 1;
        by_policy
            .entry(row.policy.as_str())
            .or_default()
            .entry((
                row.benchmark.as_str(),
                row.task.as_str(),
                row.item_id.as_str(),
            ))
            .or_default()
            .push(row.score);
    }

    if let Some(ref allow) = filter {
        let missing: Vec<&str> = allow
            .iter()
            .copied()
            .filter(|p| !by_policy.contains_key(p))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "selected policies absent from available trials: {}",
                missing.join(", ")
            ));
        }
    }

    if by_policy.is_empty() {
        return Err("no available trial rows matched the selected policies".to_string());
    }

    let mut policies_map = Map::new();
    let mut per_item_rows = Vec::new();
    let mut warnings = Vec::new();
    let mut all_binary = true;

    for (policy, items) in &by_policy {
        let n_items = items.len();
        let mut n_trials_total = 0usize;
        let mut min_trials = usize::MAX;
        let mut max_trials = 0usize;
        let mut sum_min = 0.0_f64;
        let mut sum_mean = 0.0_f64;
        let mut sum_max = 0.0_f64;
        let mut policy_binary = true;

        for (&(benchmark, task, item_id), scores) in items {
            let k = scores.len();
            n_trials_total += k;
            if k < min_trials {
                min_trials = k;
            }
            if k > max_trials {
                max_trials = k;
            }

            let mut item_min = f64::INFINITY;
            let mut item_max = f64::NEG_INFINITY;
            let mut item_sum = 0.0_f64;
            for &s in scores {
                if s < item_min {
                    item_min = s;
                }
                if s > item_max {
                    item_max = s;
                }
                item_sum += s;
                if s != 0.0 && s != 1.0 {
                    policy_binary = false;
                }
            }
            let item_mean = item_sum / (k as f64);
            let item_spread = item_max - item_min;

            sum_min += item_min;
            sum_mean += item_mean;
            sum_max += item_max;

            let mut item_obj = Map::new();
            item_obj.insert("policy".to_string(), json!(policy));
            if !benchmark.is_empty() {
                item_obj.insert("benchmark".to_string(), json!(benchmark));
            }
            if !task.is_empty() {
                item_obj.insert("task".to_string(), json!(task));
            }
            item_obj.insert("item_id".to_string(), json!(item_id));
            item_obj.insert("n_trials".to_string(), json!(k));
            item_obj.insert("min".to_string(), json!(item_min));
            item_obj.insert("mean".to_string(), json!(item_mean));
            item_obj.insert("max".to_string(), json!(item_max));
            item_obj.insert("spread".to_string(), json!(item_spread));
            per_item_rows.push(Value::Object(item_obj));
        }

        if !policy_binary {
            all_binary = false;
        }

        let nf = n_items as f64;
        let worst_of_n = sum_min / nf;
        let mean_of_n = sum_mean / nf;
        let best_of_n = sum_max / nf;
        let spread = best_of_n - worst_of_n;

        if min_trials < max_trials {
            warnings.push(format!(
                "policy {policy:?} has unbalanced trials per item (min={min_trials}, max={max_trials}); worst_of_n and best_of_n depend on n"
            ));
        }
        if max_trials == 1 {
            warnings.push(format!(
                "policy {policy:?} has only 1 trial per item; worst_of_n == mean_of_n == best_of_n and spread == 0"
            ));
        }

        let mut pol_obj = Map::new();
        pol_obj.insert("n_items".to_string(), json!(n_items));
        pol_obj.insert("n_trials_total".to_string(), json!(n_trials_total));
        pol_obj.insert(
            "trials_per_item".to_string(),
            json!({
                "min": min_trials,
                "max": max_trials,
            }),
        );
        pol_obj.insert("worst_of_n".to_string(), json!(worst_of_n));
        pol_obj.insert("mean_of_n".to_string(), json!(mean_of_n));
        pol_obj.insert("best_of_n".to_string(), json!(best_of_n));
        pol_obj.insert("spread".to_string(), json!(spread));
        pol_obj.insert("is_binary_scores".to_string(), json!(policy_binary));
        if policy_binary {
            pol_obj.insert(
                "binary_equivalence_note".to_string(),
                json!(BINARY_EQUIVALENCE_NOTE),
            );
        }
        policies_map.insert((*policy).to_string(), Value::Object(pol_obj));
    }

    let report = json!({
        "schema_version": TRIALS_REPORT_SCHEMA_VERSION,
        "telltail_version": TELLTAIL_VERSION,
        "source_file": source_filename,
        "n_rows": rows.len(),
        "n_available_rows": n_available_rows,
        "n_unavailable_rows": n_unavailable_rows,
        "n_policies": policies_map.len(),
        "is_binary_scores": all_binary,
        "binary_equivalence_note": BINARY_EQUIVALENCE_NOTE,
        "policies": Value::Object(policies_map),
        "methodological_warnings": warnings,
    });

    if let Some(leak) = scan_public_value("report", &report) {
        return Err(format!("privacy guard rejected trials report: {leak}"));
    }

    Ok(TrialsOutput {
        report,
        per_item_rows,
    })
}

pub fn write_trials_outputs(out_dir: &Path, output: &TrialsOutput) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating {}: {e}", out_dir.display()))?;

    let summary_path = out_dir.join("summary.json");
    let summary_text = render_report_json(&output.report)?;
    fs::write(&summary_path, summary_text)
        .map_err(|e| format!("failed writing {}: {e}", summary_path.display()))?;

    let per_item_path = out_dir.join("per-item.jsonl");
    let file = File::create(&per_item_path)
        .map_err(|e| format!("failed creating {}: {e}", per_item_path.display()))?;
    let mut writer = BufWriter::new(file);
    for row in &output.per_item_rows {
        writeln!(writer, "{}", render_compact_sorted_json(row))
            .map_err(|e| format!("failed writing {}: {e}", per_item_path.display()))?;
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing {}: {e}", per_item_path.display()))?;

    Ok(())
}

pub fn trials_headline_text(report: &Value) -> String {
    let mut lines = Vec::new();
    let is_binary = report
        .get("is_binary_scores")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    lines.push("telltail trials (worst-of-n / mean-of-n / best-of-n)".to_string());
    if is_binary {
        lines.push(format!("Note: {BINARY_EQUIVALENCE_NOTE}"));
    }
    if let Some(policies) = report.get("policies").and_then(|v| v.as_object()) {
        for (policy, stats) in policies {
            let n_items = stats["n_items"].as_u64().unwrap_or(0);
            let t_min = stats["trials_per_item"]["min"].as_u64().unwrap_or(0);
            let t_max = stats["trials_per_item"]["max"].as_u64().unwrap_or(0);
            let trials_str = if t_min == t_max {
                format!("{t_min}")
            } else {
                format!("{t_min}..{t_max}")
            };
            let worst = stats["worst_of_n"].as_f64().unwrap_or(f64::NAN);
            let mean = stats["mean_of_n"].as_f64().unwrap_or(f64::NAN);
            let best = stats["best_of_n"].as_f64().unwrap_or(f64::NAN);
            let spread = stats["spread"].as_f64().unwrap_or(f64::NAN);
            lines.push(format!(
                "  {policy}: items={n_items}, trials={trials_str}, worst_of_n={worst:.4}, mean_of_n={mean:.4}, best_of_n={best:.4}, spread={spread:.4}"
            ));
        }
    }
    if let Some(warnings) = report
        .get("methodological_warnings")
        .and_then(|v| v.as_array())
    {
        for w in warnings {
            if let Some(s) = w.as_str() {
                lines.push(format!("  warning: {s}"));
            }
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} ≈ {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }

    #[test]
    fn test_continuous_unit_scale_rubric_scores() {
        let rows = vec![
            // Item q1: [0.2, 0.5, 0.8] -> min=0.2, mean=0.5, max=0.8, spread=0.6
            strict_trial_from_value(&json!({"policy":"m1","item_id":"q1","trial":1,"score":0.2}))
                .unwrap(),
            strict_trial_from_value(&json!({"policy":"m1","item_id":"q1","trial":2,"score":0.5}))
                .unwrap(),
            strict_trial_from_value(&json!({"policy":"m1","item_id":"q1","trial":3,"score":0.8}))
                .unwrap(),
            // Item q2: [0.6, 0.9, 0.9] -> min=0.6, mean=0.8, max=0.9, spread=0.3
            strict_trial_from_value(&json!({"policy":"m1","item_id":"q2","trial":1,"score":0.6}))
                .unwrap(),
            strict_trial_from_value(&json!({"policy":"m1","item_id":"q2","trial":2,"score":0.9}))
                .unwrap(),
            strict_trial_from_value(&json!({"policy":"m1","item_id":"q2","trial":3,"score":0.9}))
                .unwrap(),
        ];
        let out = analyze_trials(&rows, &[], Some("unit.jsonl")).unwrap();
        let p = &out.report["policies"]["m1"];
        assert_eq!(p["n_items"], 2);
        assert_eq!(p["trials_per_item"]["min"], 3);
        assert_eq!(p["trials_per_item"]["max"], 3);
        approx_eq(p["worst_of_n"].as_f64().unwrap(), 0.4, 1e-12);
        approx_eq(p["mean_of_n"].as_f64().unwrap(), 0.65, 1e-12);
        approx_eq(p["best_of_n"].as_f64().unwrap(), 0.85, 1e-12);
        approx_eq(p["spread"].as_f64().unwrap(), 0.45, 1e-12);
        assert_eq!(p["is_binary_scores"], false);
        assert_eq!(out.report["is_binary_scores"], false);
    }

    #[test]
    fn test_continuous_hundred_scale_rubric_scores() {
        let rows = vec![
            // Item a: [60, 80, 100] -> min=60, mean=80, max=100
            strict_trial_from_value(&json!({"policy":"judge_a","item_id":"a","seed":1,"score":60}))
                .unwrap(),
            strict_trial_from_value(&json!({"policy":"judge_a","item_id":"a","seed":2,"score":80}))
                .unwrap(),
            strict_trial_from_value(
                &json!({"policy":"judge_a","item_id":"a","seed":3,"score":100}),
            )
            .unwrap(),
            // Item b: [40, 50, 60] -> min=40, mean=50, max=60
            strict_trial_from_value(&json!({"policy":"judge_a","item_id":"b","seed":1,"score":40}))
                .unwrap(),
            strict_trial_from_value(&json!({"policy":"judge_a","item_id":"b","seed":2,"score":50}))
                .unwrap(),
            strict_trial_from_value(&json!({"policy":"judge_a","item_id":"b","seed":3,"score":60}))
                .unwrap(),
        ];
        let out = analyze_trials(&rows, &[], None).unwrap();
        let p = &out.report["policies"]["judge_a"];
        assert_eq!(p["n_items"], 2);
        assert_eq!(p["trials_per_item"]["min"], 3);
        assert_eq!(p["trials_per_item"]["max"], 3);
        approx_eq(p["worst_of_n"].as_f64().unwrap(), 50.0, 1e-12);
        approx_eq(p["mean_of_n"].as_f64().unwrap(), 65.0, 1e-12);
        approx_eq(p["best_of_n"].as_f64().unwrap(), 80.0, 1e-12);
        approx_eq(p["spread"].as_f64().unwrap(), 30.0, 1e-12);
        assert_eq!(p["is_binary_scores"], false);
    }

    #[test]
    fn test_binary_pass_pow_n_and_pass_at_n_identity() {
        // 4 items, 3 trials each (no trial/seed column needed — multiple rows per (policy, item_id)):
        // item 1: [1, 1, 1] -> all pass (min=1, mean=1, max=1)
        // item 2: [1, 0, 1] -> flaky    (min=0, mean=2/3, max=1)
        // item 3: [0, 0, 1] -> flaky    (min=0, mean=1/3, max=1)
        // item 4: [0, 0, 0] -> all fail (min=0, mean=0, max=0)
        // Exact pass^3 = 1/4 = 0.25
        // Exact pass@3 = 3/4 = 0.75
        // Exact mean   = (1 + 2/3 + 1/3 + 0) / 4 = 0.5
        // Exact spread = 0.75 - 0.25 = 0.5
        let matrix = [
            ("i1", [1.0, 1.0, 1.0]),
            ("i2", [1.0, 0.0, 1.0]),
            ("i3", [0.0, 0.0, 1.0]),
            ("i4", [0.0, 0.0, 0.0]),
        ];
        let mut rows = Vec::new();
        for (item, scores) in matrix {
            for s in scores {
                rows.push(
                    strict_trial_from_value(&json!({"policy":"bin_pol","item_id":item,"score":s}))
                        .unwrap(),
                );
            }
        }
        let out = analyze_trials(&rows, &[], None).unwrap();
        let p = &out.report["policies"]["bin_pol"];
        assert_eq!(p["n_items"], 4);
        assert_eq!(p["trials_per_item"]["min"], 3);
        assert_eq!(p["trials_per_item"]["max"], 3);
        approx_eq(p["worst_of_n"].as_f64().unwrap(), 0.25, 1e-12);
        approx_eq(p["mean_of_n"].as_f64().unwrap(), 0.5, 1e-12);
        approx_eq(p["best_of_n"].as_f64().unwrap(), 0.75, 1e-12);
        approx_eq(p["spread"].as_f64().unwrap(), 0.5, 1e-12);
        assert_eq!(p["is_binary_scores"], true);
        assert_eq!(p["binary_equivalence_note"], BINARY_EQUIVALENCE_NOTE);
        assert_eq!(out.report["is_binary_scores"], true);
    }

    #[test]
    fn test_fail_closed_trial_validation() {
        // Bool score rejected
        assert!(
            strict_trial_from_value(&json!({"policy":"p","item_id":"i1","score":true})).is_err()
        );
        // String score rejected
        assert!(
            strict_trial_from_value(&json!({"policy":"p","item_id":"i1","score":"0.5"})).is_err()
        );
        // Privacy locator rejected
        assert!(
            strict_trial_from_value(&json!({"policy":"p","item_id":"/home/alice/q1","score":0.5}))
                .is_err()
        );
        // Disagreeing item_id and instance_id rejected
        assert!(
            strict_trial_from_value(
                &json!({"policy":"p","item_id":"i1","instance_id":"i2","score":0.5})
            )
            .is_err()
        );
    }
}
