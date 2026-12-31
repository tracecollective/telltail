//! Reusable fail-closed typed-contract validators (F52/F61/F62/F66/F68).
//!
//! Mirrors `telltail._contracts` so that canonical `OutcomeRow` ingress and
//! public report egress enforce identical privacy, finiteness, and shape rules.

use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

pub const MAX_FEATURE_KEY_LEN: usize = 128;

const PATH_SUBSTRINGS: &[&str] = &["/home/", "/Users/", "\\Users\\", "/tmp/", "/var/"];

static URL_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[a-z][a-z0-9+.-]*://").unwrap());
static EMAIL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^@\s]+@[^@\s]+\.[^@\s]+").unwrap());
static SHA256_HEX_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9a-f]{64}$").unwrap());
static SHA256_KEY_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(^|_)sha256$").unwrap());

pub fn looks_like_local_path(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes[0] == b'/' || bytes[0] == b'~' {
        return true;
    }
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    if !bytes.contains(&b'/') && !bytes.contains(&b'\\') {
        return false;
    }
    PATH_SUBSTRINGS.iter().any(|part| value.contains(part))
}

pub fn looks_like_external_locator(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.contains(&b':') && value.contains("://") && URL_RE.is_match(value) {
        return true;
    }
    if bytes.contains(&b'@') && bytes.contains(&b'.') && EMAIL_RE.is_match(value) {
        return true;
    }
    false
}

pub fn is_locator(value: &str) -> bool {
    looks_like_local_path(value) || looks_like_external_locator(value)
}

pub fn locator_bare_reason(value: &str) -> Option<&'static str> {
    if looks_like_local_path(value) {
        return Some("looks like a local filesystem path");
    }
    if looks_like_external_locator(value) {
        return Some("looks like a URL or email address");
    }
    None
}

pub fn locator_reason(field: &str, value: &str) -> Option<String> {
    locator_bare_reason(value).map(|reason| format!("{field}: {reason}"))
}

pub fn feature_key_reason(key: &str) -> Option<String> {
    if key.is_empty() || key.trim().is_empty() {
        return Some("must be a non-empty string".to_string());
    }
    if key.chars().count() > MAX_FEATURE_KEY_LEN {
        return Some(format!(
            "exceeds the {MAX_FEATURE_KEY_LEN}-char feature-key bound"
        ));
    }
    if let Some(loc) = locator_bare_reason(key) {
        return Some(format!(
            "{loc}; feature names must not carry privacy locators"
        ));
    }
    if !value_is_feature_key_grammar(key) {
        return Some(
            "is not a bounded feature-key token (allowed: letters, digits, and _ . : / @ -); free-form text must not become a feature name"
                .to_string(),
        );
    }
    None
}

#[inline]
fn value_is_feature_key_grammar(key: &str) -> bool {
    let bytes = key.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_FEATURE_KEY_LEN
        && bytes.iter().all(|&b| {
            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'/' | b'@' | b'-')
        })
}

pub fn require_str_id<'a>(field: &str, value: &'a str) -> Result<&'a str, String> {
    if value.is_empty() || value.trim().is_empty() {
        return Err(format!("{field}: must be a non-empty string"));
    }
    if value.trim() != value {
        return Err(format!(
            "{field}: must not have leading or trailing whitespace, got {value:?}"
        ));
    }
    Ok(value)
}

pub fn require_finite_f64(field: &str, value: f64) -> Result<f64, String> {
    if !value.is_finite() {
        return Err(format!("{field}: must be finite, got {value:?}"));
    }
    Ok(value)
}

/// Strictly parse JSON (serde_json already rejects NaN/Infinity/-Infinity per RFC 8259).
pub fn loads_no_nonfinite(text: &str) -> Result<Value, String> {
    serde_json::from_str::<Value>(text).map_err(|e| format!("invalid JSON: {e}"))
}

/// Recursively scan a public-output JSON value; return the first leak, else None.
pub fn scan_public_value(field: &str, value: &Value) -> Option<String> {
    match value {
        Value::Object(map) => {
            for (key, leaf) in map {
                if let Some(loc) = locator_reason(&format!("{field}.{{key {key:?}}}"), key) {
                    return Some(loc);
                }
                if SHA256_KEY_RE.is_match(key)
                    && let Some(s) = leaf.as_str()
                    && !SHA256_HEX_RE.is_match(s)
                {
                    return Some(format!(
                        "{field}.{key}: looks like raw content, not a sha256 digest"
                    ));
                }
                if let Some(child) = scan_public_value(&format!("{field}.{key}"), leaf) {
                    return Some(child);
                }
            }
            None
        }
        Value::Array(items) => {
            for (idx, leaf) in items.iter().enumerate() {
                if let Some(child) = scan_public_value(&format!("{field}[{idx}]"), leaf) {
                    return Some(child);
                }
            }
            None
        }
        Value::String(s) => locator_reason(field, s),
        Value::Null | Value::Bool(_) | Value::Number(_) => None,
    }
}

/// Neutralize spreadsheet formula prefixes in CSV cells, matching `telltail.export_safety.csv_cell`.
pub fn csv_cell(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => neutralize_csv_str(s),
        Value::Array(_) | Value::Object(_) => {
            let rendered = render_compact_sorted_json(value);
            neutralize_csv_str(&rendered)
        }
    }
}

fn neutralize_csv_str(s: &str) -> String {
    let trimmed = s.trim_start_matches([' ', '\t', '\r', '\n']);
    if let Some(first) = trimmed.chars().next()
        && (matches!(first, '=' | '+' | '-' | '@') || (first as u32) < 32)
    {
        return format!("'{s}");
    }
    s.to_string()
}

/// Recursively sort all object keys for deterministic JSON serialization.
///
/// With `serde_json`'s default `BTreeMap`-backed `Map`, object keys are already stored
/// in lexicographic order.
pub fn sort_json_value(value: &Value) -> Value {
    value.clone()
}

pub fn render_report_json(value: &Value) -> Result<String, String> {
    let mut s = serde_json::to_string_pretty(value)
        .map_err(|e| format!("failed to serialize JSON: {e}"))?;
    s.push('\n');
    Ok(s)
}

pub fn render_compact_sorted_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}
