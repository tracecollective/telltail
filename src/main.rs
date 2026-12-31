use clap::{Args, Parser, Subcommand};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use telltail::analysis::{
    AnalysisSpec, analyze_compact_json, analyze_outcomes, analyze_receipt_json,
    discover_auto_baselines, headline_digest_text, validate_outcomes, write_analysis_outputs,
};
use telltail::contracts::render_report_json;
use telltail::fragility::{fragility_paired, fragility_rates, write_fragility_outputs};
use telltail::paired_discordance::paired_discordance_scan_to_dir;
use telltail::schema::load_outcomes_jsonl;
use telltail::set_coverage::{
    DEFAULT_MAX_EXACT_COMBINATIONS, set_coverage_confirm, set_coverage_scan_to_dir,
    write_set_coverage_confirm_outputs,
};
use telltail::trials::{
    analyze_trials, load_trial_rows_jsonl, trials_headline_text, write_trials_outputs,
};

#[derive(Parser)]
#[command(
    name = "telltail",
    version,
    about = "Fail-closed statistical instrument suite for AI evaluation outcome geometry",
    long_about = "Measure shared-failure floors (pi_hat), shared-success ceilings (pi_hat_1), \
paired policy discordance, ensemble set coverage, and exact verdict fragility from streaming \
canonical JSONL benchmark outcomes. Learn more at https://telltail.ai/."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Validate canonical outcome JSONL against schema, privacy, and panel contracts.
    Validate(ValidateArgs),
    /// Analyze outcome JSONL into endpoint atoms, intervals, witnesses, and instance matrices.
    Analyze(AnalyzeArgs),
    /// Print a concise human-readable digest from an analyze summary.json or output directory.
    Headline {
        /// Path to summary.json or an analyze --out directory.
        summary: PathBuf,
    },
    /// Scan all policy-pair 2x2 discordance tables with exact McNemar and Holm FWER p-values.
    #[command(name = "paired-discordance", alias = "paired_discordance")]
    PairedDiscordance {
        #[command(subcommand)]
        sub: PairedDiscordanceSub,
    },
    /// Measure pair complementarity, greedy/exact-k set coverage, or confirm a fixed policy set.
    #[command(name = "set-coverage", alias = "set_coverage")]
    SetCoverage {
        #[command(subcommand)]
        sub: SetCoverageSub,
    },
    /// Compute exact verdict flip-numbers with self-verifying witness certificates.
    Fragility {
        #[command(subcommand)]
        sub: FragilitySub,
    },
    /// Measure continuous k-trial reliability (worst-of-n) and capability (best-of-n) across repeated trials.
    #[command(
        name = "trials",
        visible_aliases = ["worst-of-n", "best-of-n"],
        aliases = ["worst_of_n", "best_of_n"]
    )]
    Trials(TrialsArgs),
}

#[derive(Args)]
struct CommonSpecArgs {
    /// Benchmark family label (for example: agentic, ir, coding, rubric).
    #[arg(long)]
    family: String,
    /// Policy to include in the comparison pool (repeatable; mutually exclusive with --policy-pool).
    #[arg(long = "baseline", conflicts_with = "policy_pool")]
    baselines: Vec<String>,
    /// Policy pool selection mode (pass 'auto' to include all observed policies).
    #[arg(long = "policy-pool", conflicts_with = "baselines")]
    policy_pool: Option<String>,
    /// Human-readable unit name for instances (for example: query, task, repo).
    #[arg(long = "instance-unit", default_value = "instance")]
    instance_unit: String,
    /// Override cell-level failure_floor on all loaded rows (strict pass: score > floor + epsilon).
    #[arg(long = "failure-floor", conflicts_with = "pass_threshold")]
    failure_floor: Option<f64>,
    /// Declare an inclusive cell-level pass cutpoint in (0, 1] (pass: score >= cutpoint - epsilon).
    #[arg(long = "pass-threshold", conflicts_with = "failure_floor")]
    pass_threshold: Option<f64>,
    /// Floating-point tolerance epsilon for cell-level score pass/fail comparisons.
    #[arg(long, default_value_t = 1e-12)]
    epsilon: f64,
    /// Low shared-failure bucket threshold on pi_hat (not a cell-level score pass/fail cutoff).
    #[arg(long = "threshold-low", default_value_t = 0.22)]
    threshold_low: f64,
    /// High shared-failure bucket threshold on pi_hat (not a cell-level score pass/fail cutoff).
    #[arg(long = "threshold-high", default_value_t = 0.78)]
    threshold_high: f64,
    /// Provenance label describing where the bucket thresholds came from.
    #[arg(
        long = "threshold-source",
        default_value = "package_default_unvalidated"
    )]
    threshold_source: String,
    /// Optional explanation for custom bucket thresholds.
    #[arg(long = "threshold-rationale")]
    threshold_rationale: Option<String>,
    /// Ceiling interpretation mode: 'none' or 'justified'.
    #[arg(long = "ceiling-mode", default_value = "none")]
    ceiling_mode: String,
    /// Justification required when --ceiling-mode=justified.
    #[arg(long = "ceiling-justification")]
    ceiling_justification: Option<String>,
    /// Missing-cell handling policy: 'error' (fail closed) or 'warn'.
    #[arg(long = "missing-policy", default_value = "error")]
    missing_policy: String,
    /// Fail if any instance is missing a cell for any selected policy.
    #[arg(long = "require-matched-pool")]
    require_matched_pool: bool,
}

#[derive(Args)]
struct ValidateArgs {
    /// Path to canonical outcomes JSONL file.
    outcomes: PathBuf,
    #[command(flatten)]
    spec: CommonSpecArgs,
}

#[derive(Args)]
struct AnalyzeArgs {
    /// Path to canonical outcomes JSONL file.
    outcomes: PathBuf,
    /// Output directory for summary.json, instance-matrix.jsonl, witnesses.jsonl, and always-wrong.jsonl.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Print only the compact headline text digest to stdout (full artifacts still written to --out).
    #[arg(long, conflicts_with_all = ["compact", "quiet"])]
    headline: bool,
    /// Print only a compact JSON summary (headline rows + warnings) to stdout.
    #[arg(long, conflicts_with_all = ["headline", "quiet"])]
    compact: bool,
    /// Print only a compact JSON write receipt to stdout.
    #[arg(short = 'q', long, conflicts_with_all = ["headline", "compact"])]
    quiet: bool,
    #[command(flatten)]
    spec: CommonSpecArgs,
}

#[derive(Subcommand)]
enum PairedDiscordanceSub {
    /// Scan all policy pairs in one or more instance-matrix.jsonl files.
    Scan {
        /// One or more instance-matrix.jsonl paths emitted by `telltail analyze --out`.
        #[arg(required = true)]
        matrices: Vec<PathBuf>,
        /// Optional root directory for relative source labels in reports.
        #[arg(long = "source-root")]
        source_root: Option<PathBuf>,
        /// Output directory for summary.json, paired-discordance.csv, and witnesses.jsonl.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum SetCoverageSub {
    /// Scan pair complementarity, greedy max-marginal coverage, and optional exact-k coverage.
    Scan {
        /// One or more instance-matrix.jsonl paths emitted by `telltail analyze --out`.
        #[arg(required = true)]
        matrices: Vec<PathBuf>,
        /// Optional root directory for relative source labels in reports.
        #[arg(long = "source-root")]
        source_root: Option<PathBuf>,
        /// Request exhaustive exact-k subset coverage (currently supports k=3).
        #[arg(long = "exact-k")]
        exact_k: Vec<usize>,
        /// Cap on exact-k combinations evaluated per panel.
        #[arg(long = "max-exact-combinations", default_value_t = DEFAULT_MAX_EXACT_COMBINATIONS)]
        max_exact_combinations: usize,
        /// Output directory for summary.json, CSVs, and witnesses.jsonl.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Measure a fixed user-declared policy set without selection or search.
    Confirm {
        /// One or more instance-matrix.jsonl paths emitted by `telltail analyze --out`.
        #[arg(required = true)]
        matrices: Vec<PathBuf>,
        /// Comma-separated policy labels, inline JSON array, or path to a JSON array file.
        #[arg(long)]
        policies: String,
        /// Selection panel declaration ('same' or external panel label) for confirmatory status.
        #[arg(long = "selection-panel")]
        selection_panel: Option<String>,
        /// Optional root directory for relative source labels in reports.
        #[arg(long = "source-root")]
        source_root: Option<PathBuf>,
        /// Output directory for summary.json, CSVs, and witnesses.jsonl.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum FragilitySub {
    /// Exact flip number for a paired within-panel policy success-rate verdict.
    Paired {
        /// One or more instance-matrix.jsonl paths emitted by `telltail analyze --out`.
        #[arg(required = true)]
        matrices: Vec<PathBuf>,
        /// Baseline policy name.
        #[arg(long = "baseline-policy", visible_alias = "baseline")]
        baseline: String,
        /// Candidate policy name.
        #[arg(long = "candidate-policy", visible_alias = "candidate")]
        candidate: String,
        /// Optional root directory for relative source labels in reports.
        #[arg(long = "source-root")]
        source_root: Option<PathBuf>,
        /// Output directory for fragility.json and witnesses.jsonl.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Exact flip number for an unpaired two-side endpoint-rate verdict from summary.json files.
    Rates {
        /// Side A summary.json file(s) (repeatable).
        #[arg(long = "side-a", required = true)]
        side_a: Vec<PathBuf>,
        /// Side B summary.json file(s) (repeatable).
        #[arg(long = "side-b", required = true)]
        side_b: Vec<PathBuf>,
        /// Endpoint statistic to compare: 'pi_hat' or 'pi_hat_1'.
        #[arg(long, default_value = "pi_hat")]
        statistic: String,
        /// Optional display label for side A.
        #[arg(long = "label-a")]
        label_a: Option<String>,
        /// Optional display label for side B.
        #[arg(long = "label-b")]
        label_b: Option<String>,
        /// Output directory for fragility.json.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Args)]
struct TrialsArgs {
    /// Path to JSONL file with repeated trials per (policy, item_id) or (policy, instance_id).
    outcomes: PathBuf,
    /// Optional policy filter (repeatable; defaults to all observed policies).
    #[arg(long = "policy")]
    policies: Vec<String>,
    /// Print a concise human-readable text digest to stdout instead of JSON.
    #[arg(long, visible_alias = "text")]
    headline: bool,
    /// Optional output directory for summary.json and per-item.jsonl.
    #[arg(long)]
    out: Option<PathBuf>,
}

fn build_spec(
    args: &CommonSpecArgs,
    outcomes: &[telltail::schema::OutcomeRow],
) -> Result<AnalysisSpec, String> {
    let baselines = if !args.baselines.is_empty() {
        args.baselines.clone()
    } else if args.policy_pool.as_deref() == Some("auto") {
        discover_auto_baselines(outcomes)
    } else {
        return Err("provide at least one --baseline or pass --policy-pool auto".to_string());
    };
    Ok(AnalysisSpec {
        family: args.family.clone(),
        baselines,
        instance_unit: args.instance_unit.clone(),
        epsilon: args.epsilon,
        pass_threshold: args.pass_threshold,
        threshold_low: args.threshold_low,
        threshold_high: args.threshold_high,
        threshold_source: args.threshold_source.clone(),
        threshold_rationale: args.threshold_rationale.clone(),
        ceiling_mode: args.ceiling_mode.clone(),
        ceiling_justification: args.ceiling_justification.clone(),
        missing_policy: args.missing_policy.clone(),
        require_matched_pool: args.require_matched_pool,
    })
}

fn run() -> Result<ExitCode, String> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Validate(args) => {
            let mut outcomes = load_outcomes_jsonl(&args.outcomes)?;
            if let Some(floor) = args.spec.failure_floor {
                for row in &mut outcomes {
                    row.failure_floor = floor;
                    row.success = None;
                }
            }
            let spec = build_spec(&args.spec, &outcomes)?;
            let validation = validate_outcomes(&outcomes, &spec);
            print!("{}", render_report_json(&validation)?);
            if !validation["ok"].as_bool().unwrap_or(false) {
                return Ok(ExitCode::from(1));
            }
        }
        Commands::Analyze(args) => {
            let mut outcomes = load_outcomes_jsonl(&args.outcomes)?;
            if let Some(floor) = args.spec.failure_floor {
                for row in &mut outcomes {
                    row.failure_floor = floor;
                    row.success = None;
                }
            }
            let spec = build_spec(&args.spec, &outcomes)?;
            let filename = args.outcomes.file_name().and_then(|s| s.to_str());
            let output = analyze_outcomes(&outcomes, &spec, filename)?;
            if let Some(out_dir) = &args.out {
                write_analysis_outputs(out_dir, &output)?;
            }
            if args.headline {
                print!("{}", headline_digest_text(&output.report));
            } else if args.compact {
                let compact = analyze_compact_json(&output.report, args.out.as_deref());
                print!("{}", render_report_json(&compact)?);
            } else if args.quiet {
                let receipt = analyze_receipt_json(&output.report, args.out.as_deref());
                print!("{}", render_report_json(&receipt)?);
            } else {
                print!("{}", render_report_json(&output.report)?);
            }
        }
        Commands::Headline { summary } => {
            let path = if summary.is_dir() {
                summary.join("summary.json")
            } else {
                summary
            };
            let text = fs::read_to_string(&path)
                .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
            let report: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
            print!("{}", headline_digest_text(&report));
        }
        Commands::PairedDiscordance { sub } => match sub {
            PairedDiscordanceSub::Scan {
                matrices,
                source_root,
                out,
            } => {
                let report = paired_discordance_scan_to_dir(
                    &matrices,
                    source_root.as_deref(),
                    out.as_deref(),
                )?;
                print!("{}", render_report_json(&report)?);
            }
        },
        Commands::SetCoverage { sub } => match sub {
            SetCoverageSub::Scan {
                matrices,
                source_root,
                exact_k,
                max_exact_combinations,
                out,
            } => {
                let report = set_coverage_scan_to_dir(
                    &matrices,
                    source_root.as_deref(),
                    &exact_k,
                    max_exact_combinations,
                    out.as_deref(),
                )?;
                print!("{}", render_report_json(&report)?);
            }
            SetCoverageSub::Confirm {
                matrices,
                policies,
                selection_panel,
                source_root,
                out,
            } => {
                let output = set_coverage_confirm(
                    &matrices,
                    &policies,
                    selection_panel.as_deref(),
                    source_root.as_deref(),
                )?;
                if let Some(out_dir) = &out {
                    write_set_coverage_confirm_outputs(out_dir, &output)?;
                }
                print!("{}", render_report_json(&output.report)?);
            }
        },
        Commands::Fragility { sub } => match sub {
            FragilitySub::Paired {
                matrices,
                baseline,
                candidate,
                source_root,
                out,
            } => {
                let report =
                    fragility_paired(&matrices, &baseline, &candidate, source_root.as_deref())?;
                if let Some(out_dir) = &out {
                    write_fragility_outputs(out_dir, &report)?;
                }
                print!("{}", render_report_json(&report)?);
            }
            FragilitySub::Rates {
                side_a,
                side_b,
                statistic,
                label_a,
                label_b,
                out,
            } => {
                let report = fragility_rates(
                    &side_a,
                    &side_b,
                    &statistic,
                    label_a.as_deref(),
                    label_b.as_deref(),
                )?;
                if let Some(out_dir) = &out {
                    write_fragility_outputs(out_dir, &report)?;
                }
                print!("{}", render_report_json(&report)?);
            }
        },
        Commands::Trials(args) => {
            let rows = load_trial_rows_jsonl(&args.outcomes)?;
            let filename = args.outcomes.file_name().and_then(|s| s.to_str());
            let output = analyze_trials(&rows, &args.policies, filename)?;
            if let Some(out_dir) = &args.out {
                write_trials_outputs(out_dir, &output)?;
            }
            if args.headline {
                print!("{}", trials_headline_text(&output.report));
            } else {
                print!("{}", render_report_json(&output.report)?);
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}
