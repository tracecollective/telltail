//! Canonical benchmark outcome schema and fail-closed streaming JSONL loader
//! using single-pass zero-DOM `serde` deserialization.

use crate::contracts::{
    feature_key_reason, locator_bare_reason, require_finite_f64, require_str_id,
};
use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;
use std::borrow::Cow;
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const CANONICAL_OUTCOME_COLUMNS: &[&str] = &[
    "benchmark",
    "task",
    "instance_id",
    "policy",
    "score",
    "failure_floor",
    "success",
    "budget",
    "cost",
    "metadata",
    "features",
    "attempt_id",
    "replicate_id",
    "position",
    "system_class",
    "available",
];

pub const RESERVED_PROVENANCE_FIELDS: &[&str] = &[
    "source_corpus_id",
    "source_pool",
    "provider",
    "agent_cli",
    "model_id",
    "session_id",
    "instance_policy_shape",
];

pub const UNAVAILABLE_REASON_METADATA_KEY: &str = "unavailable_reason";

#[derive(Debug, Clone, PartialEq)]
pub enum FeatureValue {
    Number(f64),
    Bool(bool),
}

#[derive(Debug, Clone)]
pub struct OutcomeRow {
    pub benchmark: String,
    pub task: String,
    pub instance_id: String,
    pub policy: String,
    pub score: f64,
    pub failure_floor: f64,
    pub success: Option<bool>,
    pub budget: Option<String>,
    pub cost: Option<f64>,
    pub unavailable_reason: Option<String>,
    pub attempt_id: Option<String>,
    pub position: Option<u64>,
    pub system_class: Option<String>,
    pub available: bool,
}

impl OutcomeRow {
    #[inline]
    pub fn score_based_success(&self, epsilon: f64) -> bool {
        self.score > self.failure_floor + epsilon
    }

    #[inline]
    pub fn is_success(&self, epsilon: f64) -> bool {
        if let Some(s) = self.success {
            return s;
        }
        self.score_based_success(epsilon)
    }

    #[inline]
    pub fn explicit_success_disagrees(&self, epsilon: f64) -> bool {
        self.success
            .is_some_and(|s| s != self.score_based_success(epsilon))
    }

    pub fn validate(&self) -> Result<(), String> {
        require_str_id("benchmark", &self.benchmark)?;
        require_str_id("task", &self.task)?;
        require_str_id("instance_id", &self.instance_id)?;
        require_str_id("policy", &self.policy)?;

        for (name, val) in [
            ("attempt_id", self.attempt_id.as_deref()),
            ("budget", self.budget.as_deref()),
            ("system_class", self.system_class.as_deref()),
        ] {
            if let Some(v) = val {
                require_str_id(name, v)?;
            }
        }

        for (name, val) in [
            ("benchmark", Some(self.benchmark.as_str())),
            ("task", Some(self.task.as_str())),
            ("instance_id", Some(self.instance_id.as_str())),
            ("policy", Some(self.policy.as_str())),
            ("attempt_id", self.attempt_id.as_deref()),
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

        let score = require_finite_f64("score", self.score)?;
        let failure_floor = require_finite_f64("failure_floor", self.failure_floor)?;
        if !(0.0..=1.0).contains(&score) {
            return Err(format!(
                "score must be in [0, 1], got {score:?}. The bound is the soul of the score channel; an unbounded metric is not a score."
            ));
        }
        if !(0.0..=1.0).contains(&failure_floor) {
            return Err(format!(
                "failure_floor must be in [0, 1], got {failure_floor:?}"
            ));
        }
        if let Some(c) = self.cost {
            let c = require_finite_f64("cost", c)?;
            if c < 0.0 {
                return Err(format!(
                    "cost must be a finite non-negative number, got {c:?}"
                ));
            }
        }

        Ok(())
    }
}

fn validate_reserved_provenance_str(key: &str, s: &str) -> Result<(), String> {
    if s != s.trim() {
        return Err(format!(
            "metadata.{key} must not have leading or trailing whitespace"
        ));
    }
    if s.trim().is_empty() {
        return Err(format!("metadata.{key} must be a non-empty string"));
    }
    if s.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(format!(
            "metadata.{key} must not contain control characters"
        ));
    }
    if s.chars().count() > 256 {
        return Err(format!("metadata.{key} must be at most 256 characters"));
    }
    if let Some(reason) = locator_bare_reason(s) {
        return Err(format!(
            "metadata.{key}={s:?} {reason}; reserved provenance must not carry privacy locators (local paths, URLs, or emails)"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-DOM streaming serde visitors
// ---------------------------------------------------------------------------

struct StrictNumberSeed {
    field: &'static str,
    allow_null: bool,
}

impl<'de> DeserializeSeed<'de> for StrictNumberSeed {
    type Value = Option<f64>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictNumberVisitor {
            field: self.field,
            allow_null: self.allow_null,
        })
    }
}

struct StrictNumberVisitor {
    field: &'static str,
    allow_null: bool,
}

impl<'de> Visitor<'de> for StrictNumberVisitor {
    type Value = Option<f64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a finite JSON number for {}", self.field)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        if self.allow_null {
            Ok(None)
        } else {
            Err(E::custom(format!(
                "{} must be a JSON number, got null",
                self.field
            )))
        }
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(E::custom(format!(
            "{} must be a JSON number, not boolean",
            self.field
        )))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Some(v as f64))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v as f64))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        if !v.is_finite() {
            return Err(E::custom(format!(
                "{}: must be finite, got {v}",
                self.field
            )));
        }
        Ok(Some(v))
    }
}

struct StrictStrSeed {
    field: &'static str,
    allow_null: bool,
    trim_to_none: bool,
}

impl<'de> DeserializeSeed<'de> for StrictStrSeed {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictStrVisitor {
            field: self.field,
            allow_null: self.allow_null,
            trim_to_none: self.trim_to_none,
        })
    }
}

struct StrictStrVisitor {
    field: &'static str,
    allow_null: bool,
    trim_to_none: bool,
}

impl<'de> Visitor<'de> for StrictStrVisitor {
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
        if self.trim_to_none {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_string()))
            }
        } else {
            Ok(Some(v.to_string()))
        }
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        if self.trim_to_none {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else if trimmed.len() == v.len() {
                Ok(Some(v))
            } else {
                Ok(Some(trimmed.to_string()))
            }
        } else {
            Ok(Some(v))
        }
    }
}

struct StrictBoolSeed {
    field: &'static str,
    allow_null: bool,
}

impl<'de> DeserializeSeed<'de> for StrictBoolSeed {
    type Value = Option<bool>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictBoolVisitor {
            field: self.field,
            allow_null: self.allow_null,
        })
    }
}

struct StrictBoolVisitor {
    field: &'static str,
    allow_null: bool,
}

impl<'de> Visitor<'de> for StrictBoolVisitor {
    type Value = Option<bool>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON boolean for {}", self.field)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        if self.allow_null {
            Ok(None)
        } else {
            Err(E::custom(format!(
                "{} must be a JSON boolean when present, got null",
                self.field
            )))
        }
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Some(v))
    }
}

struct StrictOptPositionVisitor;

impl<'de> Visitor<'de> for StrictOptPositionVisitor {
    type Value = Option<u64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a non-negative JSON integer or null for position")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        if v < 0 {
            return Err(E::custom(format!("position: must be >= 0, got {v}")));
        }
        Ok(Some(v as u64))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(E::custom(
            "position must be a JSON integer when present, got float",
        ))
    }
}

struct PositionSeed;

impl<'de> DeserializeSeed<'de> for PositionSeed {
    type Value = Option<u64>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(StrictOptPositionVisitor)
    }
}

/// Validates a reserved provenance metadata string in-place without storing it.
struct ReservedProvenanceSeed<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for ReservedProvenanceSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(ReservedProvenanceVisitor(self.0))
    }
}

struct ReservedProvenanceVisitor<'a>(&'a str);

impl<'de> Visitor<'de> for ReservedProvenanceVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a string for metadata.{}", self.0)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<(), E> {
        validate_reserved_provenance_str(self.0, v).map_err(E::custom)
    }
}

/// Extracts a string value if present, or ignores any other JSON value (for `unavailable_reason`).
struct OptStringOrIgnore;

impl<'de> DeserializeSeed<'de> for OptStringOrIgnore {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(OptStringOrIgnoreVisitor)
    }
}

struct OptStringOrIgnoreVisitor;

impl<'de> Visitor<'de> for OptStringOrIgnoreVisitor {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "any JSON value")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Some(v))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Streaming zero-allocation validator for `metadata` that extracts only `unavailable_reason`.
struct MetadataSeed;

impl<'de> DeserializeSeed<'de> for MetadataSeed {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(MetadataVisitor)
    }
}

struct MetadataVisitor;

impl<'de> Visitor<'de> for MetadataVisitor {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON object or null for metadata")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut unavailable_reason = None;
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            let k = key.as_ref();
            if k == UNAVAILABLE_REASON_METADATA_KEY {
                unavailable_reason = map.next_value_seed(OptStringOrIgnore)?;
            } else if RESERVED_PROVENANCE_FIELDS.contains(&k) {
                map.next_value_seed(ReservedProvenanceSeed(k))?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(unavailable_reason)
    }
}

/// Validates a single feature value (finite number or boolean) without storing it.
struct StrictFeatureValueSeed<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for StrictFeatureValueSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(StrictFeatureValueVisitor(self.0))
    }
}

struct StrictFeatureValueVisitor<'a>(&'a str);

impl<'de> Visitor<'de> for StrictFeatureValueVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a finite numeric or boolean value for feature {:?}",
            self.0
        )
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<(), E> {
        if !v.is_finite() {
            return Err(E::custom(format!(
                "features.{}: must be finite, got {v}",
                self.0
            )));
        }
        Ok(())
    }
}

/// Streaming zero-allocation validator for `features`.
struct FeaturesSeed;

impl<'de> DeserializeSeed<'de> for FeaturesSeed {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(FeaturesVisitor)
    }
}

struct FeaturesVisitor;

impl<'de> Visitor<'de> for FeaturesVisitor {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON object or null for features")
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            if let Some(reason) = feature_key_reason(key.as_ref()) {
                return Err(de::Error::custom(format!(
                    "feature name {:?} {reason} — hash or rename the feature key",
                    key.as_ref()
                )));
            }
            map.next_value_seed(StrictFeatureValueSeed(key.as_ref()))?;
        }
        Ok(())
    }
}

struct OutcomeRowVisitor;

impl<'de> Visitor<'de> for OutcomeRowVisitor {
    type Value = OutcomeRow;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "expected JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut benchmark: Option<String> = None;
        let mut task: String = String::new();
        let mut instance_id: Option<String> = None;
        let mut policy: Option<String> = None;
        let mut score: Option<f64> = None;
        let mut failure_floor: f64 = 0.0;
        let mut success: Option<bool> = None;
        let mut budget: Option<String> = None;
        let mut cost: Option<f64> = None;
        let mut unavailable_reason: Option<String> = None;
        let mut has_attempt_id = false;
        let mut attempt_opt: Option<String> = None;
        let mut has_replicate_id = false;
        let mut replicate_opt: Option<String> = None;
        let mut position: Option<u64> = None;
        let mut system_class: Option<String> = None;
        let mut available: bool = true;
        let mut extra: Vec<String> = Vec::new();

        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
            match key.as_ref() {
                "benchmark" => {
                    benchmark = map.next_value_seed(StrictStrSeed {
                        field: "benchmark",
                        allow_null: false,
                        trim_to_none: false,
                    })?;
                }
                "task" => {
                    task = map
                        .next_value_seed(StrictStrSeed {
                            field: "task",
                            allow_null: true,
                            trim_to_none: false,
                        })?
                        .unwrap_or_default();
                }
                "instance_id" => {
                    instance_id = map.next_value_seed(StrictStrSeed {
                        field: "instance_id",
                        allow_null: false,
                        trim_to_none: false,
                    })?;
                }
                "policy" => {
                    policy = map.next_value_seed(StrictStrSeed {
                        field: "policy",
                        allow_null: false,
                        trim_to_none: false,
                    })?;
                }
                "score" => {
                    score = map.next_value_seed(StrictNumberSeed {
                        field: "score",
                        allow_null: false,
                    })?;
                }
                "failure_floor" => {
                    failure_floor = map
                        .next_value_seed(StrictNumberSeed {
                            field: "failure_floor",
                            allow_null: false,
                        })?
                        .unwrap_or(0.0);
                }
                "cost" => {
                    cost = map.next_value_seed(StrictNumberSeed {
                        field: "cost",
                        allow_null: true,
                    })?;
                }
                "success" => {
                    success = map.next_value_seed(StrictBoolSeed {
                        field: "success",
                        allow_null: true,
                    })?;
                }
                "available" => {
                    available = map
                        .next_value_seed(StrictBoolSeed {
                            field: "available",
                            allow_null: false,
                        })?
                        .unwrap_or(true);
                }
                "budget" => {
                    budget = map.next_value_seed(StrictStrSeed {
                        field: "budget",
                        allow_null: true,
                        trim_to_none: true,
                    })?;
                }
                "system_class" => {
                    system_class = map.next_value_seed(StrictStrSeed {
                        field: "system_class",
                        allow_null: true,
                        trim_to_none: true,
                    })?;
                }
                "attempt_id" => {
                    has_attempt_id = true;
                    attempt_opt = map.next_value_seed(StrictStrSeed {
                        field: "attempt_id",
                        allow_null: true,
                        trim_to_none: true,
                    })?;
                }
                "replicate_id" => {
                    has_replicate_id = true;
                    replicate_opt = map.next_value_seed(StrictStrSeed {
                        field: "replicate_id",
                        allow_null: true,
                        trim_to_none: true,
                    })?;
                }
                "position" => {
                    position = map.next_value_seed(PositionSeed)?;
                }
                "metadata" => {
                    unavailable_reason = map.next_value_seed(MetadataSeed)?;
                }
                "features" => {
                    map.next_value_seed(FeaturesSeed)?;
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
                "non-canonical OutcomeRow field(s): {}",
                extra.join(", ")
            )));
        }

        let score = score.ok_or_else(|| de::Error::custom("score is required"))?;
        let benchmark = benchmark.ok_or_else(|| de::Error::custom("benchmark is required"))?;
        let instance_id =
            instance_id.ok_or_else(|| de::Error::custom("instance_id is required"))?;
        let policy = policy.ok_or_else(|| de::Error::custom("policy is required"))?;

        if has_attempt_id && has_replicate_id && attempt_opt != replicate_opt {
            return Err(de::Error::custom(format!(
                "attempt_id and replicate_id aliases disagree: {attempt_opt:?} != {replicate_opt:?}"
            )));
        }
        let attempt_id = if has_attempt_id {
            attempt_opt
        } else {
            replicate_opt
        };

        let row = OutcomeRow {
            benchmark,
            task,
            instance_id,
            policy,
            score,
            failure_floor,
            success,
            budget,
            cost,
            unavailable_reason,
            attempt_id,
            position,
            system_class,
            available,
        };

        row.validate().map_err(de::Error::custom)?;

        if row.explicit_success_disagrees(1e-12) {
            let derived = row.score_based_success(1e-12);
            return Err(de::Error::custom(format!(
                "explicit success={:?} contradicts score-derived success={derived} from score={}, failure_floor={}, epsilon=1e-12. To declare a cell-level pass cutpoint on continuous scores, leave `success` null and pass `--pass-threshold CUTPOINT` (inclusive: score >= cutpoint) or `--failure-floor FLOOR` (strict: score > floor + epsilon) to `telltail analyze`, or set `failure_floor` on each row; alternatively, encode binary pass/fail scores in {{0.0, 1.0}} and carry the raw continuous score in `metadata`.",
                row.success, row.score, row.failure_floor
            )));
        }

        Ok(row)
    }
}

impl<'de> Deserialize<'de> for OutcomeRow {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(OutcomeRowVisitor)
    }
}

/// Strictly parse and validate an `OutcomeRow` from a `serde_json::Value`.
pub fn strict_outcome_from_value(payload: &Value) -> Result<OutcomeRow, String> {
    OutcomeRow::deserialize(payload).map_err(|e| e.to_string())
}

/// Strictly parse and validate an `OutcomeRow` directly from a JSON line with zero DOM allocation.
pub fn strict_outcome_from_str(line: &str) -> Result<OutcomeRow, String> {
    serde_json::from_str::<OutcomeRow>(line).map_err(|e| e.to_string())
}

pub fn load_outcomes_jsonl(path: &Path) -> Result<Vec<OutcomeRow>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let est_rows = file
        .metadata()
        .map(|m| (m.len() as usize / 180).min(1_000_000))
        .unwrap_or(0);
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut outcomes = Vec::with_capacity(est_rows);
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
        let row = strict_outcome_from_str(trimmed)
            .map_err(|e| format!("invalid outcome row at {}:{lineno}: {e}", path.display()))?;
        outcomes.push(row);
    }
    Ok(outcomes)
}
