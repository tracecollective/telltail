use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Command;
use telltail::analysis::{
    AnalysisSpec, analyze_outcomes, discover_auto_baselines, headline_digest_text,
    validate_outcomes, write_analysis_outputs,
};
use telltail::contracts::{feature_key_reason, is_locator, scan_public_value};
use telltail::fragility::{
    exact_flip_number_rates, fragility_paired, fragility_rates, verify_rates_certificate,
};
use telltail::intervals::{
    Z_95, exact_binomial_two_sided_log_pvalue, exact_binomial_two_sided_pvalue, wilson_interval,
};
use telltail::paired_discordance::{
    exact_mcnemar_log_pvalue, exact_mcnemar_pvalue, holm_adjusted_pvalues, paired_discordance_scan,
};
use telltail::schema::{load_outcomes_jsonl, strict_outcome_from_value};
use telltail::set_coverage::{
    DEFAULT_MAX_EXACT_COMBINATIONS, set_coverage_confirm, set_coverage_scan,
};

fn approx_eq(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a} ≈ {b} (diff={}, tol={tol})",
        (a - b).abs()
    );
}

#[test]
fn test_wilson_and_binomial_reference_values() {
    let (l0, h0) = wilson_interval(0, 7, Z_95).unwrap();
    assert_eq!(l0, 0.0);
    approx_eq(h0, 0.35433043506668743, 1e-15);

    let (l4, h4) = wilson_interval(4, 7, Z_95).unwrap();
    approx_eq(l4, 0.2504583645276572, 1e-15);
    approx_eq(h4, 0.8417801447485302, 1e-15);

    let (ln, hn) = wilson_interval(10, 10, Z_95).unwrap();
    assert!(ln > 0.7 && ln < 1.0);
    assert_eq!(hn, 1.0);

    let (lz, hz) = wilson_interval(0, 0, Z_95).unwrap();
    assert!(lz.is_nan() && hz.is_nan());

    let p = exact_binomial_two_sided_pvalue(0, 7, 0.22).unwrap();
    approx_eq(p, 0.35974021215232016, 1e-14);

    approx_eq(exact_mcnemar_pvalue(2, 0).unwrap(), 0.5, 1e-15);
    approx_eq(exact_mcnemar_log_pvalue(2, 0).unwrap(), 0.5_f64.ln(), 1e-14);
    assert_eq!(exact_mcnemar_pvalue(0, 0), None);

    let p_huge = exact_mcnemar_pvalue(1200, 0).unwrap();
    let lp_huge = exact_mcnemar_log_pvalue(1200, 0).unwrap();
    assert_eq!(p_huge, 0.0);
    approx_eq(lp_huge, -(1199.0_f64) * 2.0_f64.ln(), 1e-9);

    let adj = holm_adjusted_pvalues(&[0.01, 0.04, 0.03, 0.005]).unwrap();
    approx_eq(adj[0], 0.03, 1e-15);
    approx_eq(adj[1], 0.06, 1e-15);
    approx_eq(adj[2], 0.06, 1e-15);
    approx_eq(adj[3], 0.02, 1e-15);
}

#[test]
fn test_exact_flip_number_rates_and_self_verification() {
    let cases = [
        (7, 10, 3, 10),
        (5, 10, 0, 10),
        (1, 2, 0, 100),
        (80, 100, 75, 100),
        (15, 20, 10, 20),
        (3, 5, 1, 5),
    ];
    for (k1, n1, k2, n2) in cases {
        let flip = exact_flip_number_rates(k1, n1, k2, n2).unwrap();
        assert!(
            verify_rates_certificate(k1, n1, k2, n2, flip),
            "certificate failed for ({k1}/{n1} vs {k2}/{n2}) -> {flip:?}"
        );
    }
    assert!(exact_flip_number_rates(3, 10, 3, 10).is_err());
    assert!(exact_flip_number_rates(2, 10, 3, 10).is_err());
}

#[test]
fn test_fail_closed_schema_and_privacy_contracts() {
    let good = json!({
        "benchmark": "b1",
        "task": "t1",
        "instance_id": "inst_001",
        "policy": "anthropic/claude-sonnet-4-5",
        "score": 0.5,
        "features": {"metric.ndcg:10": 0.5, "ok": true}
    });
    assert!(strict_outcome_from_value(&good).is_ok());

    // Bool score rejected
    let mut bad = good.clone();
    bad["score"] = json!(true);
    assert!(strict_outcome_from_value(&bad).is_err());

    // String score rejected
    let mut bad = good.clone();
    bad["score"] = json!("0.5");
    assert!(strict_outcome_from_value(&bad).is_err());

    // Out-of-[0,1] score rejected
    let mut bad = good.clone();
    bad["score"] = json!(1.2);
    assert!(strict_outcome_from_value(&bad).is_err());

    // Extra non-canonical column rejected
    let mut bad = good.clone();
    bad["unexpected_col"] = json!(1);
    assert!(strict_outcome_from_value(&bad).is_err());

    // Privacy locators rejected
    assert!(is_locator("/home/alice/secret.jsonl"));
    assert!(is_locator("~/notes.txt"));
    assert!(is_locator("C:\\Users\\alice\\file.json"));
    assert!(is_locator("https://example.com/run/1"));
    assert!(is_locator("alice@example.com"));
    assert!(!is_locator("anthropic/claude-sonnet-4-5"));

    let mut bad = good.clone();
    bad["instance_id"] = json!("/home/alice/case_1");
    assert!(strict_outcome_from_value(&bad).is_err());

    // Feature key grammar
    assert!(feature_key_reason("metric.ndcg:10").is_none());
    assert!(feature_key_reason("free form prompt text").is_some());
    assert!(feature_key_reason("https://evil.test/x").is_some());
    assert!(feature_key_reason(&"a".repeat(129)).is_some());

    // Conflicting attempt_id / replicate_id rejected
    let mut bad = good.clone();
    bad["attempt_id"] = json!("a1");
    bad["replicate_id"] = json!("a2");
    assert!(strict_outcome_from_value(&bad).is_err());

    // Explicit success contradicting score rejected
    let mut bad = good.clone();
    bad["score"] = json!(0.0);
    bad["success"] = json!(true);
    assert!(strict_outcome_from_value(&bad).is_err());

    // Public output scanner rejects raw non-hex sha256 and paths
    assert!(scan_public_value("out", &json!({"log_sha256": "raw prompt text"})).is_some());
    assert!(
        scan_public_value(
            "out",
            &json!({"log_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"})
        )
        .is_none()
    );
    assert!(scan_public_value("out", &json!({"nested": ["/Users/bob/file"]})).is_some());
}

#[test]
fn test_sample_fixture_end_to_end_pipeline() {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample_outcomes.jsonl");
    let tmp = std::env::temp_dir().join(format!("telltail_sample_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let out_dir = tmp.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let outcomes = load_outcomes_jsonl(&fixture).unwrap();
    assert_eq!(outcomes.len(), 40);

    let spec = AnalysisSpec {
        family: "coding".to_string(),
        baselines: discover_auto_baselines(&outcomes),
        ..Default::default()
    };
    let val = validate_outcomes(&outcomes, &spec);
    assert_eq!(val["ok"], Value::Bool(true));

    let analyzed = analyze_outcomes(&outcomes, &spec, Some("sample_outcomes.jsonl")).unwrap();
    write_analysis_outputs(&out_dir, &analyzed).unwrap();

    let task = &analyzed.report["tasks"][0];
    assert_eq!(task["n_instances"], json!(10));
    assert_eq!(task["n_failure_floor"], json!(2));
    assert_eq!(task["n_non_floor"], json!(8));
    assert_eq!(task["n_success_ceiling"], json!(3));
    approx_eq(task["pi_hat"].as_f64().unwrap(), 0.2, 1e-15);
    approx_eq(task["pi_hat_1"].as_f64().unwrap(), 0.3, 1e-15);

    let hl = headline_digest_text(&analyzed.report);
    assert!(hl.contains("pi_hat=0.200"));
    assert!(hl.contains("pi_hat_1=0.300"));

    // Paired discordance
    let matrix = out_dir.join("instance-matrix.jsonl");
    let pd = paired_discordance_scan(std::slice::from_ref(&matrix), None).unwrap();
    assert_eq!(pd.report["n_comparisons"], json!(6));

    // Set coverage scan with exact-k=3
    let sc = set_coverage_scan(
        std::slice::from_ref(&matrix),
        None,
        &[3],
        DEFAULT_MAX_EXACT_COMBINATIONS,
    )
    .unwrap();
    assert_eq!(sc.report["exact_k_best"][0]["k"], json!(3));
    assert_eq!(sc.report["exact_k_best"][0]["union_success_n"], json!(8));

    // Set coverage confirm: in-sample vs undeclared
    let conf_same = set_coverage_confirm(
        std::slice::from_ref(&matrix),
        "agent_alpha,agent_beta",
        Some("same"),
        None,
    )
    .unwrap();
    assert_eq!(
        conf_same.report["confirmatory_status"],
        "in_sample_reuse_not_confirmatory"
    );
    let conf_undecl = set_coverage_confirm(
        std::slice::from_ref(&matrix),
        "agent_alpha,agent_beta",
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        conf_undecl.report["confirmatory_status"],
        "not_confirmatory_selection_panel_undeclared"
    );

    // Fragility paired: agent_alpha (6/10) vs agent_delta (4/10) -> flip number 2
    let frag = fragility_paired(&[matrix], "agent_delta", "agent_alpha", None).unwrap();
    assert_eq!(frag["comparisons"][0]["verdict_holds"], json!(true));
    assert_eq!(frag["comparisons"][0]["flip_number"], json!(2));

    // Fragility rates: comparing identical summary files -> no verdict holds
    let summary_path = out_dir.join("summary.json");
    let rates = fragility_rates(
        std::slice::from_ref(&summary_path),
        std::slice::from_ref(&summary_path),
        "pi_hat_1",
        Some("side_a"),
        Some("side_b"),
    )
    .unwrap();
    assert_eq!(rates["verdict_holds"], Value::Bool(false));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_large_panel_bitset_and_availability_brackets() {
    // 150 instances (> 64-bit word boundary -> tests 3-word BitSet) x 12 policies
    // with 42 all-fail instances and 5 unavailable instances.
    let tmp = std::env::temp_dir().join(format!("telltail_large_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let out_dir = tmp.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let outcomes_path = tmp.join("large_outcomes.jsonl");
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&outcomes_path).unwrap();
        let policies: Vec<String> = (0..12).map(|p| format!("pol_{p:02}")).collect();
        for i in 0..150usize {
            let iid = format!("inst_{i:04}");
            let is_unavail = i >= 145;
            let all_fail = i < 42;
            for (p_idx, pol) in policies.iter().enumerate() {
                let score = if is_unavail || all_fail {
                    0.0
                } else if (i * 7 + p_idx * 13) % 5 == 0 {
                    0.8
                } else if (i + p_idx) % 3 == 0 {
                    0.4
                } else {
                    0.0
                };
                let row = if is_unavail {
                    json!({
                        "benchmark": "bench_large",
                        "task": "task_150",
                        "instance_id": iid,
                        "policy": pol,
                        "score": 0.0,
                        "available": false,
                        "metadata": {"unavailable_reason": "no_positive_qrels"},
                    })
                } else {
                    json!({
                        "benchmark": "bench_large",
                        "task": "task_150",
                        "instance_id": iid,
                        "policy": pol,
                        "score": score,
                    })
                };
                writeln!(f, "{}", serde_json::to_string(&row).unwrap()).unwrap();
            }
        }
    }

    let outcomes = load_outcomes_jsonl(&outcomes_path).unwrap();
    let spec = AnalysisSpec {
        family: "agentic".to_string(),
        baselines: discover_auto_baselines(&outcomes),
        ..Default::default()
    };
    let analyzed = analyze_outcomes(&outcomes, &spec, Some("large_outcomes.jsonl")).unwrap();
    write_analysis_outputs(&out_dir, &analyzed).unwrap();

    let rt = &analyzed.report["tasks"][0];
    assert_eq!(rt["n_instances"], json!(145));
    assert_eq!(rt["n_failure_floor"], json!(42));
    assert_eq!(rt["availability"]["n_unavailable"], json!(5));
    approx_eq(rt["pi_hat"].as_f64().unwrap(), 42.0 / 145.0, 1e-15);
    approx_eq(
        rt["availability"]["pi_hat_bracket"]["unavailable_as_success"]
            .as_f64()
            .unwrap(),
        42.0 / 150.0,
        1e-15,
    );
    approx_eq(
        rt["availability"]["pi_hat_bracket"]["unavailable_as_failure"]
            .as_f64()
            .unwrap(),
        47.0 / 150.0,
        1e-15,
    );

    // Exact-k=3 over 12 policies (220 triples) and 145 instances (> 2 u64 words)
    let sc = set_coverage_scan(
        &[out_dir.join("instance-matrix.jsonl")],
        None,
        &[3],
        DEFAULT_MAX_EXACT_COMBINATIONS,
    )
    .unwrap();
    assert_eq!(sc.report["exact_k_best"][0]["union_success_n"], json!(103));
    assert_eq!(sc.report["greedy_coverage"].as_array().unwrap().len(), 12);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_ergonomics_flags_validate_and_streaming() {
    let bin = env!("CARGO_BIN_EXE_telltail");
    let tmp = std::env::temp_dir().join(format!("telltail_cli_ergo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let outcomes_path = tmp.join("continuous.jsonl");
    let rows = [
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i1", "policy": "base", "score": 0.05}),
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i1", "policy": "cand", "score": 0.10}),
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i2", "policy": "base", "score": 0.20}),
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i2", "policy": "cand", "score": 0.50}),
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i3", "policy": "base", "score": 0.50}),
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i3", "policy": "cand", "score": 0.85}),
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i4", "policy": "base", "score": 0.90}),
        json!({"benchmark": "rubric-eval", "task": "rubric", "instance_id": "i4", "policy": "cand", "score": 0.49}),
    ];
    let body = rows
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&outcomes_path, body).unwrap();

    // Default failure_floor=0.0 warns on continuous partial-credit scores
    let out_default = tmp.join("out_default");
    let res = Command::new(bin)
        .args([
            "analyze",
            outcomes_path.to_str().unwrap(),
            "--family",
            "rubric",
            "--policy-pool",
            "auto",
            "--out",
            out_default.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let default_report: Value = serde_json::from_slice(&res.stdout).unwrap();
    let warns = default_report["methodological_warnings"]
        .as_array()
        .unwrap();
    assert!(warns.iter().any(|w| {
        let s = w.as_str().unwrap_or("");
        s.contains("positive-continuum partial-credit scores with failure_floor=0.0")
            && s.contains("--pass-threshold")
    }));

    // Custom bucket thresholds on continuous scores warns clearly
    let res = Command::new(bin)
        .args([
            "analyze",
            outcomes_path.to_str().unwrap(),
            "--family",
            "rubric",
            "--policy-pool",
            "auto",
            "--threshold-low",
            "0.5",
            "--threshold-high",
            "0.8",
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let custom_report: Value = serde_json::from_slice(&res.stdout).unwrap();
    let custom_warns = custom_report["methodological_warnings"].as_array().unwrap();
    assert!(custom_warns.iter().any(|w| {
        let s = w.as_str().unwrap_or("");
        s.contains("classify pi_hat (the all-fail rate), not cell-level score pass/fail")
            && s.contains("--pass-threshold")
    }));

    // Inclusive --pass-threshold 0.5 vs strict --failure-floor 0.5
    let out_strict = tmp.join("out_strict");
    let res = Command::new(bin)
        .args([
            "analyze",
            outcomes_path.to_str().unwrap(),
            "--family",
            "rubric",
            "--policy-pool",
            "auto",
            "--failure-floor",
            "0.5",
            "--out",
            out_strict.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let strict_report: Value = serde_json::from_slice(&res.stdout).unwrap();
    approx_eq(
        strict_report["tasks"][0]["pi_hat"].as_f64().unwrap(),
        0.5,
        1e-15,
    );

    let out_incl = tmp.join("out_incl");
    let res = Command::new(bin)
        .args([
            "analyze",
            outcomes_path.to_str().unwrap(),
            "--family",
            "rubric",
            "--policy-pool",
            "auto",
            "--pass-threshold",
            "0.5",
            "--out",
            out_incl.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let incl_report: Value = serde_json::from_slice(&res.stdout).unwrap();
    approx_eq(
        incl_report["tasks"][0]["pi_hat"].as_f64().unwrap(),
        0.25,
        1e-15,
    );
    assert_eq!(
        incl_report["tasks"][0]["assumptions"]["pass_threshold"],
        json!(0.5)
    );
    assert_eq!(
        incl_report["tasks"][0]["assumptions"]["pass_threshold_boundary"],
        json!("inclusive")
    );

    // Mutually exclusive flags and out-of-range --pass-threshold fail closed
    assert!(
        !Command::new(bin)
            .args([
                "analyze",
                outcomes_path.to_str().unwrap(),
                "--family",
                "rubric",
                "--policy-pool",
                "auto",
                "--failure-floor",
                "0.5",
                "--pass-threshold",
                "0.5",
            ])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        !Command::new(bin)
            .args([
                "analyze",
                outcomes_path.to_str().unwrap(),
                "--family",
                "rubric",
                "--policy-pool",
                "auto",
                "--pass-threshold",
                "0.0",
            ])
            .output()
            .unwrap()
            .status
            .success()
    );

    // --headline, --compact, --quiet stdout modes
    let out_hl = tmp.join("out_hl");
    let res_hl = Command::new(bin)
        .args([
            "analyze",
            outcomes_path.to_str().unwrap(),
            "--family",
            "rubric",
            "--policy-pool",
            "auto",
            "--pass-threshold",
            "0.5",
            "--out",
            out_hl.to_str().unwrap(),
            "--headline",
        ])
        .output()
        .unwrap();
    assert!(res_hl.status.success());
    let inline_hl = String::from_utf8(res_hl.stdout).unwrap();
    assert!(inline_hl.contains("  estimand: conditioning=overall; panel_key="));
    let standalone_hl = Command::new(bin)
        .args(["headline", out_hl.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(standalone_hl.status.success());
    assert_eq!(inline_hl, String::from_utf8(standalone_hl.stdout).unwrap());

    let out_cmp = tmp.join("out_cmp");
    let res_cmp = Command::new(bin)
        .args([
            "analyze",
            outcomes_path.to_str().unwrap(),
            "--family",
            "rubric",
            "--policy-pool",
            "auto",
            "--pass-threshold",
            "0.5",
            "--out",
            out_cmp.to_str().unwrap(),
            "--compact",
        ])
        .output()
        .unwrap();
    assert!(res_cmp.status.success());
    let cmp_json: Value = serde_json::from_slice(&res_cmp.stdout).unwrap();
    assert_eq!(
        cmp_json["schema_version"],
        json!("telltail.analyze_compact.v0")
    );
    assert_eq!(cmp_json["headline"].as_array().unwrap().len(), 1);

    // fragility paired accepts --baseline-policy / --candidate-policy and short aliases
    let mat = out_incl.join("instance-matrix.jsonl");
    let res_frag_full = Command::new(bin)
        .args([
            "fragility",
            "paired",
            mat.to_str().unwrap(),
            "--baseline-policy",
            "base",
            "--candidate-policy",
            "cand",
        ])
        .output()
        .unwrap();
    assert!(res_frag_full.status.success());
    let res_frag_alias = Command::new(bin)
        .args([
            "fragility",
            "paired",
            mat.to_str().unwrap(),
            "--baseline",
            "base",
            "--candidate",
            "cand",
        ])
        .output()
        .unwrap();
    assert!(res_frag_alias.status.success());
    assert_eq!(res_frag_full.stdout, res_frag_alias.stdout);

    // Structured validate failure JSON on stdout with clean stderr
    let dup_path = tmp.join("dup.jsonl");
    std::fs::write(
        &dup_path,
        concat!(
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p1\",\"score\":1.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p1\",\"score\":0.0}\n"
        ),
    )
    .unwrap();
    let res_val = Command::new(bin)
        .args([
            "validate",
            dup_path.to_str().unwrap(),
            "--family",
            "b",
            "--policy-pool",
            "auto",
        ])
        .output()
        .unwrap();
    assert_eq!(res_val.status.code(), Some(1));
    assert!(res_val.stderr.is_empty());
    let val_json: Value = serde_json::from_slice(&res_val.stdout).unwrap();
    assert_eq!(val_json["ok"], json!(false));
    assert!(!val_json["errors"].as_array().unwrap().is_empty());

    // Streamed witnesses.jsonl in paired-discordance scan and set-coverage scan
    let out_pd = tmp.join("pd");
    assert!(
        Command::new(bin)
            .args([
                "paired-discordance",
                "scan",
                mat.to_str().unwrap(),
                "--out",
                out_pd.to_str().unwrap(),
            ])
            .output()
            .unwrap()
            .status
            .success()
    );
    let pd_witnesses: Vec<Value> = std::fs::read_to_string(out_pd.join("witnesses.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(pd_witnesses.len(), 4);

    let out_sc = tmp.join("sc");
    assert!(
        Command::new(bin)
            .args([
                "set-coverage",
                "scan",
                mat.to_str().unwrap(),
                "--out",
                out_sc.to_str().unwrap(),
            ])
            .output()
            .unwrap()
            .status
            .success()
    );
    let sc_witnesses: Vec<Value> = std::fs::read_to_string(out_sc.join("witnesses.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(sc_witnesses.len() >= 4);
    assert_eq!(sc_witnesses[0]["artifact"], json!("pair_complementarity"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_edge_cases_floor_override_partial_availability_empty_panel_and_attempts() {
    let bin = env!("CARGO_BIN_EXE_telltail");
    let tmp = std::env::temp_dir().join(format!("telltail_edges_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. --failure-floor clears explicit row.success so scores are re-evaluated cleanly
    let floor_path = tmp.join("explicit_success_floor.jsonl");
    std::fs::write(
        &floor_path,
        concat!(
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p1\",\"score\":0.5,\"failure_floor\":0.0,\"success\":true}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p2\",\"score\":0.6,\"failure_floor\":0.0,\"success\":true}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p1\",\"score\":0.8,\"failure_floor\":0.0,\"success\":true}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p2\",\"score\":0.4,\"failure_floor\":0.0,\"success\":true}\n",
        ),
    )
    .unwrap();
    let res = Command::new(bin)
        .args([
            "analyze",
            floor_path.to_str().unwrap(),
            "--family",
            "agentic",
            "--policy-pool",
            "auto",
            "--failure-floor",
            "0.7",
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let report: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(report["tasks"][0]["n_failure_floor"], json!(1));
    approx_eq(report["tasks"][0]["pi_hat"].as_f64().unwrap(), 0.5, 1e-15);

    // 2. Partial available=false keeps instance in denominator
    let partial_path = tmp.join("partial_availability.jsonl");
    std::fs::write(
        &partial_path,
        concat!(
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p1\",\"score\":1.0,\"available\":true}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p2\",\"score\":0.0,\"available\":true}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p1\",\"score\":0.0,\"available\":true}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p2\",\"score\":0.0,\"available\":false,\"metadata\":{\"unavailable_reason\":\"timeout\"}}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i3\",\"policy\":\"p1\",\"score\":0.0,\"available\":false,\"metadata\":{\"unavailable_reason\":\"no_qrels\"}}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i3\",\"policy\":\"p2\",\"score\":0.0,\"available\":false,\"metadata\":{\"unavailable_reason\":\"no_qrels\"}}\n",
        ),
    )
    .unwrap();
    let res = Command::new(bin)
        .args([
            "analyze",
            partial_path.to_str().unwrap(),
            "--family",
            "agentic",
            "--policy-pool",
            "auto",
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let rt = &serde_json::from_slice::<Value>(&res.stdout).unwrap()["tasks"][0];
    assert_eq!(rt["n_instances"], json!(2));
    assert_eq!(rt["n_failure_floor"], json!(1));
    assert_eq!(rt["availability"]["n_unavailable"], json!(1));
    assert_eq!(
        rt["failure_witnesses"]["per_instance"]["i2"]["measured_policy_count"],
        json!(1)
    );
    assert_eq!(rt["per_policy"]["p1"]["n"], json!(2));
    assert_eq!(rt["per_policy"]["p2"]["n"], json!(1));

    // 3. n == 0 (all unavailable) emits not_applicable task cleanly
    let none_avail_path = tmp.join("all_unavailable.jsonl");
    std::fs::write(
        &none_avail_path,
        concat!(
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p1\",\"score\":0.0,\"available\":false,\"metadata\":{\"unavailable_reason\":\"no_qrels\"}}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p2\",\"score\":0.0,\"available\":false,\"metadata\":{\"unavailable_reason\":\"no_qrels\"}}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p1\",\"score\":0.0,\"available\":false,\"metadata\":{\"unavailable_reason\":\"timeout\"}}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p2\",\"score\":0.0,\"available\":false,\"metadata\":{\"unavailable_reason\":\"timeout\"}}\n",
        ),
    )
    .unwrap();
    let res = Command::new(bin)
        .args([
            "analyze",
            none_avail_path.to_str().unwrap(),
            "--family",
            "agentic",
            "--policy-pool",
            "auto",
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let na = &serde_json::from_slice::<Value>(&res.stdout).unwrap()["tasks"][0];
    assert_eq!(na["n_instances"], json!(0));
    assert_eq!(na["bucket"], json!("not_applicable"));
    assert_eq!(na["pi_hat"], Value::Null);

    // 4. Numeric signed ASCII attempt_id ordering (not file order)
    let attempt_path = tmp.join("numeric_attempts.jsonl");
    std::fs::write(
        &attempt_path,
        concat!(
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p1\",\"attempt_id\":\"10\",\"score\":0.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p1\",\"attempt_id\":\"2\",\"score\":1.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p2\",\"attempt_id\":\"10\",\"score\":0.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i1\",\"policy\":\"p2\",\"attempt_id\":\"2\",\"score\":0.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p1\",\"attempt_id\":\"0\",\"score\":0.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p1\",\"attempt_id\":\"-1\",\"score\":1.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p2\",\"attempt_id\":\"0\",\"score\":0.0}\n",
            "{\"benchmark\":\"b\",\"task\":\"t\",\"instance_id\":\"i2\",\"policy\":\"p2\",\"attempt_id\":\"-1\",\"score\":0.0}\n",
        ),
    )
    .unwrap();
    let res = Command::new(bin)
        .args([
            "analyze",
            attempt_path.to_str().unwrap(),
            "--family",
            "agentic",
            "--policy-pool",
            "auto",
        ])
        .output()
        .unwrap();
    assert!(res.status.success());
    let att = &serde_json::from_slice::<Value>(&res.stdout).unwrap()["tasks"][0];
    assert_eq!(att["n_failure_floor"], json!(0));
    approx_eq(att["pi_hat"].as_f64().unwrap(), 0.0, 1e-15);
    assert_eq!(att["per_policy"]["p1"]["n_success"], json!(2));

    // 5. Log p-values are clamped to <= 0.0
    for (k, n) in [(3, 6), (25, 50), (50, 100)] {
        let lp = exact_binomial_two_sided_log_pvalue(k, n, 0.5).unwrap();
        assert!(lp <= 0.0);
        approx_eq(lp, 0.0, 1e-12);
        let m_lp = exact_mcnemar_log_pvalue(k, k).unwrap();
        assert!(m_lp <= 0.0);
        approx_eq(m_lp, 0.0, 1e-12);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_trials_worst_of_n_and_best_of_n_cli_and_math() {
    let bin = env!("CARGO_BIN_EXE_telltail");
    let tmp = std::env::temp_dir().join(format!("telltail_trials_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Continuous 0.0..1.0 rubric scores with canonical instance_id + attempt_id
    let unit_path = tmp.join("continuous_unit.jsonl");
    std::fs::write(
        &unit_path,
        concat!(
            // policy_a: item1=[0.2, 0.5, 0.8] (min 0.2, mean 0.5, max 0.8), item2=[0.6, 0.9, 0.9] (min 0.6, mean 0.8, max 0.9)
            // -> worst_of_n=0.4, mean_of_n=0.65, best_of_n=0.85, spread=0.45
            "{\"benchmark\":\"rubric-v1\",\"task\":\"grade\",\"instance_id\":\"i1\",\"policy\":\"policy_a\",\"attempt_id\":\"1\",\"score\":0.2}\n",
            "{\"benchmark\":\"rubric-v1\",\"task\":\"grade\",\"instance_id\":\"i1\",\"policy\":\"policy_a\",\"attempt_id\":\"2\",\"score\":0.5}\n",
            "{\"benchmark\":\"rubric-v1\",\"task\":\"grade\",\"instance_id\":\"i1\",\"policy\":\"policy_a\",\"attempt_id\":\"3\",\"score\":0.8}\n",
            "{\"benchmark\":\"rubric-v1\",\"task\":\"grade\",\"instance_id\":\"i2\",\"policy\":\"policy_a\",\"attempt_id\":\"1\",\"score\":0.6}\n",
            "{\"benchmark\":\"rubric-v1\",\"task\":\"grade\",\"instance_id\":\"i2\",\"policy\":\"policy_a\",\"attempt_id\":\"2\",\"score\":0.9}\n",
            "{\"benchmark\":\"rubric-v1\",\"task\":\"grade\",\"instance_id\":\"i2\",\"policy\":\"policy_a\",\"attempt_id\":\"3\",\"score\":0.9}\n",
        ),
    )
    .unwrap();

    // Verify all three CLI invocations (`trials`, `worst-of-n`, `best-of-n`) produce identical JSON
    let mut reports = Vec::new();
    for subcmd in ["trials", "worst-of-n", "best-of-n"] {
        let out_dir = tmp.join(format!("out_{subcmd}"));
        let res = Command::new(bin)
            .args([
                subcmd,
                unit_path.to_str().unwrap(),
                "--out",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "subcommand {subcmd} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let report: Value = serde_json::from_slice(&res.stdout).unwrap();
        let pa = &report["policies"]["policy_a"];
        assert_eq!(pa["n_items"], json!(2));
        assert_eq!(pa["trials_per_item"]["min"], json!(3));
        assert_eq!(pa["trials_per_item"]["max"], json!(3));
        approx_eq(pa["worst_of_n"].as_f64().unwrap(), 0.4, 1e-12);
        approx_eq(pa["mean_of_n"].as_f64().unwrap(), 0.65, 1e-12);
        approx_eq(pa["best_of_n"].as_f64().unwrap(), 0.85, 1e-12);
        approx_eq(pa["spread"].as_f64().unwrap(), 0.45, 1e-12);
        assert_eq!(pa["is_binary_scores"], json!(false));
        assert!(out_dir.join("summary.json").exists());
        assert!(out_dir.join("per-item.jsonl").exists());
        reports.push(report);
    }
    assert_eq!(reports[0], reports[1]);
    assert_eq!(reports[1], reports[2]);

    // 2. Continuous 0..100 rubric scores with item_id + seed
    let hundred_path = tmp.join("continuous_100.jsonl");
    std::fs::write(
        &hundred_path,
        concat!(
            // item q1: [50, 70, 90] -> min=50, mean=70, max=90
            // item q2: [80, 90, 100] -> min=80, mean=90, max=100
            // -> worst_of_n=65, mean_of_n=80, best_of_n=95, spread=30
            "{\"policy\":\"grader\",\"item_id\":\"q1\",\"seed\":1,\"score\":50}\n",
            "{\"policy\":\"grader\",\"item_id\":\"q1\",\"seed\":2,\"score\":70}\n",
            "{\"policy\":\"grader\",\"item_id\":\"q1\",\"seed\":3,\"score\":90}\n",
            "{\"policy\":\"grader\",\"item_id\":\"q2\",\"seed\":1,\"score\":80}\n",
            "{\"policy\":\"grader\",\"item_id\":\"q2\",\"seed\":2,\"score\":90}\n",
            "{\"policy\":\"grader\",\"item_id\":\"q2\",\"seed\":3,\"score\":100}\n",
        ),
    )
    .unwrap();

    let res = Command::new(bin)
        .args(["worst-of-n", hundred_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "worst-of-n 0..100 failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let r100: Value = serde_json::from_slice(&res.stdout).unwrap();
    let g = &r100["policies"]["grader"];
    assert_eq!(g["n_items"], json!(2));
    assert_eq!(g["trials_per_item"]["min"], json!(3));
    assert_eq!(g["trials_per_item"]["max"], json!(3));
    approx_eq(g["worst_of_n"].as_f64().unwrap(), 65.0, 1e-12);
    approx_eq(g["mean_of_n"].as_f64().unwrap(), 80.0, 1e-12);
    approx_eq(g["best_of_n"].as_f64().unwrap(), 95.0, 1e-12);
    approx_eq(g["spread"].as_f64().unwrap(), 30.0, 1e-12);
    assert_eq!(g["is_binary_scores"], json!(false));

    // 3. Binary {0, 1} scores: exact identity worst_of_n === pass^n and best_of_n === pass@n
    let binary_path = tmp.join("binary_trials.jsonl");
    std::fs::write(
        &binary_path,
        concat!(
            // t1: [1, 1, 1] -> min=1, mean=1, max=1
            // t2: [1, 0, 1] -> min=0, mean=2/3, max=1
            // t3: [0, 0, 1] -> min=0, mean=1/3, max=1
            // t4: [0, 0, 0] -> min=0, mean=0, max=0
            // pass^3 = 1/4 = 0.25, mean = 0.5, pass@3 = 3/4 = 0.75, spread = 0.5
            "{\"policy\":\"coder\",\"item_id\":\"t1\",\"trial\":1,\"score\":1}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t1\",\"trial\":2,\"score\":1}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t1\",\"trial\":3,\"score\":1}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t2\",\"trial\":1,\"score\":1}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t2\",\"trial\":2,\"score\":0}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t2\",\"trial\":3,\"score\":1}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t3\",\"trial\":1,\"score\":0}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t3\",\"trial\":2,\"score\":0}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t3\",\"trial\":3,\"score\":1}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t4\",\"trial\":1,\"score\":0}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t4\",\"trial\":2,\"score\":0}\n",
            "{\"policy\":\"coder\",\"item_id\":\"t4\",\"trial\":3,\"score\":0}\n",
        ),
    )
    .unwrap();

    let res = Command::new(bin)
        .args(["best-of-n", binary_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(res.status.success());
    let rb: Value = serde_json::from_slice(&res.stdout).unwrap();
    let c = &rb["policies"]["coder"];
    assert_eq!(c["n_items"], json!(4));
    assert_eq!(c["trials_per_item"]["min"], json!(3));
    assert_eq!(c["trials_per_item"]["max"], json!(3));
    approx_eq(c["worst_of_n"].as_f64().unwrap(), 0.25, 1e-12);
    approx_eq(c["mean_of_n"].as_f64().unwrap(), 0.5, 1e-12);
    approx_eq(c["best_of_n"].as_f64().unwrap(), 0.75, 1e-12);
    approx_eq(c["spread"].as_f64().unwrap(), 0.5, 1e-12);
    assert_eq!(c["is_binary_scores"], json!(true));
    assert_eq!(
        c["binary_equivalence_note"],
        json!("on {0, 1} scores, worst_of_n === pass^n and best_of_n === pass@n")
    );

    // Verify --headline text output mode works cleanly
    let headline_res = Command::new(bin)
        .args(["trials", binary_path.to_str().unwrap(), "--headline"])
        .output()
        .unwrap();
    assert!(headline_res.status.success());
    let headline_str = String::from_utf8(headline_res.stdout).unwrap();
    assert!(headline_str.contains("coder:"));
    assert!(headline_str.contains("worst_of_n=0.2500"));
    assert!(headline_str.contains("best_of_n=0.7500"));
    assert!(headline_str.contains("worst_of_n === pass^n"));

    let _ = std::fs::remove_dir_all(&tmp);
}
