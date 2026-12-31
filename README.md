# telltail

**Fail-closed statistical instrument suite for AI evaluation outcome geometry.**

`telltail` measures what average accuracy hides: the **shared-failure floor** ($\hat{\pi}_0$, instances every model fails), the **shared-success ceiling** ($\hat{\pi}_1$, instances every model solves), **paired policy discordance** (exact McNemar + Holm FWER), **ensemble set coverage** (pair complementarity, greedy, and exact-`k`), **exact verdict fragility** (minimum instance flips to overturn a leaderboard claim, backed by self-verifying witness certificates), and **continuous k-trial reliability & capability** (`worst-of-n` / `best-of-n` across repeated trials, reducing identically to `pass^n` and `pass@n` on binary `{0, 1}` scores).

Learn more at **[https://telltail.ai/](https://telltail.ai/)**.

---

## Install

Supported platforms: **Linux (`x86_64`, `aarch64`)** and **macOS Apple Silicon (`aarch64`)** — pure Rust with zero external runtime dependencies.

### One-liner (prebuilt binary with automatic Cargo fallback)

```sh
curl -fsSL https://raw.githubusercontent.com/tracecollective/telltail/main/install.sh | sh
```

### With Cargo (Rust 1.85+, edition 2024)

```bash
# From Git
cargo install --git https://github.com/tracecollective/telltail --locked

# Or from a local checkout
cargo install --path . --locked
```

---

## 60-Second Quickstart

Run the full workflow on the included synthetic benchmark fixture (`tests/fixtures/sample_outcomes.jsonl`, 10 instances × 4 policies):

```bash
# 1. Analyze endpoint geometry and write machine-readable artifacts
telltail analyze tests/fixtures/sample_outcomes.jsonl \
  --family coding \
  --policy-pool auto \
  --out ./out \
  --headline

# 2. Scan all policy pairs for discordant wins/losses (exact McNemar + Holm FWER)
telltail paired-discordance scan ./out/instance-matrix.jsonl \
  --out ./out/paired

# 3. Measure ensemble complementarity and exhaustive exact-3 coverage
telltail set-coverage scan ./out/instance-matrix.jsonl \
  --exact-k 3 \
  --out ./out/coverage

# 4. Compute the exact flip-number between two policies with witness certificates
telltail fragility paired ./out/instance-matrix.jsonl \
  --baseline agent_delta \
  --candidate agent_alpha \
  --out ./out/fragility
```

### Continuous k-Trial Reliability & Capability (`worst-of-n` / `best-of-n`)

For repeated trials per `(policy, item_id)` (or `(policy, instance_id)`) — whether continuous rubric scores (`0.0..1.0`, `0..100`) or binary `{0, 1}` outcomes — run `telltail worst-of-n`, `telltail best-of-n`, or `telltail trials`:

```bash
# Equivalent invocations: `trials`, `worst-of-n`, and `best-of-n`
telltail worst-of-n repeated_trials.jsonl --headline
telltail best-of-n repeated_trials.jsonl --out ./out/trials
```

Each policy reports `n_items`, `trials_per_item` (`min`/`max`), `worst_of_n` (`mean(min)`), `mean_of_n` (`mean(mean)`), `best_of_n` (`mean(max)`), and `spread` (`best_of_n - worst_of_n`). On binary `{0, 1}` scores, `worst_of_n === pass^n` and `best_of_n === pass@n` identically.

---

## Streaming JSONL Input Format

`telltail` consumes canonical newline-delimited JSON (`.jsonl`), one `(instance_id, policy)` evaluation cell per line:

```json
{"benchmark":"sample-eval","task":"code-fix","instance_id":"q01","policy":"agent_alpha","score":0.0}
{"benchmark":"sample-eval","task":"code-fix","instance_id":"q01","policy":"agent_beta","score":1.0}
{"benchmark":"sample-eval","task":"code-fix","instance_id":"q02","policy":"agent_alpha","score":0.85,"failure_floor":0.0}
```

### Canonical Fields

| Field | Required | Type | Notes |
| --- | --- | --- | --- |
| `benchmark` | yes | string | Non-empty benchmark identifier |
| `task` | yes | string | Task or split identifier |
| `instance_id` | yes | string | Unique problem/query identifier |
| `policy` | yes | string | Model, prompt, or agent identifier |
| `score` | yes | number | Finite float in `[0.0, 1.0]` (booleans and strings are rejected) |
| `failure_floor` | no | number | Strict pass cutoff (`score > failure_floor + epsilon`, default `0.0`) |
| `success` | no | boolean | Explicit pass/fail; must agree with `score` and `failure_floor` if set |
| `available` | no | boolean | Set `false` for unscorable instances; tracked in availability brackets |
| `attempt_id` | no | string | Replicate identifier (signed ASCII integers sort numerically) |
| `features` | no | object | Flat key-value metadata with bounded identifier keys |
| `metadata` | no | object | Optional structured metadata (for example `unavailable_reason`) |

### Fail-Closed Contracts

- **Strict schema**: Unknown columns, non-finite numbers (`NaN`/`Infinity`), string-encoded or boolean scores, and conflicting `attempt_id` / `replicate_id` aliases are rejected before analysis runs.
- **Privacy & locator guard**: Local filesystem paths, home-directory paths, URLs, email addresses, and raw unhashed prompt strings are rejected in identifiers and public output artifacts.
- **Continuous partial-credit safety**: Passing continuous rubric scores with the default `failure_floor=0.0` emits an explicit methodological warning; declare an inclusive cutpoint with `--pass-threshold <c>` (in `(0, 1]`) or a strict floor with `--failure-floor <f>`.

---

## Commands

| Command | Purpose |
| --- | --- |
| `telltail validate <outcomes.jsonl> --family <FAMILY> [--policy-pool auto \| --baseline ...]` | Validate schema, privacy, and panel completeness; emits structured JSON. |
| `telltail analyze <outcomes.jsonl> --family <FAMILY> [--policy-pool auto \| --baseline ...] [--out DIR]` | Compute $\hat{\pi}_0$, $\hat{\pi}_1$, Wilson 95% intervals, threshold/bucket evidence, sample-size guidance, witnesses, and `instance-matrix.jsonl`. Supports `--headline`, `--compact`, and `--quiet` stdout modes. |
| `telltail headline <summary.json \| DIR>` | Print a concise human-readable digest from an `analyze` output. |
| `telltail paired-discordance scan <instance-matrix.jsonl>... [--out DIR]` | All-pair 2×2 discordance tables, exact two-sided McNemar $p$ and $\log p$, Holm step-down FWER adjustment, CSV and witness export. |
| `telltail set-coverage scan <instance-matrix.jsonl>... [--exact-k 3] [--out DIR]` | Pair complementarity, greedy max-marginal coverage, and exhaustive exact-`k` subset coverage via arbitrary-width `u64` bitsets. |
| `telltail set-coverage confirm <instance-matrix.jsonl>... --policies <SET> [--selection-panel PANEL] [--out DIR]` | Evaluate a fixed declared policy set without search, tagging confirmatory vs. in-sample reuse status. |
| `telltail fragility paired <instance-matrix.jsonl>... --baseline <A> --candidate <B> [--out DIR]` | Exact integer flip-number and witness certificate for a paired within-panel policy comparison. |
| `telltail fragility rates --side-a <summary.json>... --side-b <summary.json>... [--statistic pi_hat\|pi_hat_1] [--out DIR]` | Exact integer flip-number and self-verifying certificate for an unpaired two-side endpoint-rate verdict. |
| `telltail trials \| worst-of-n \| best-of-n <trials.jsonl> [--policy P]... [--headline] [--out DIR]` | Continuous k-trial reliability (`worst_of_n = mean(min)`), expected score (`mean_of_n`), capability (`best_of_n = mean(max)`), and `spread` across repeated trials; reduces identically to `pass^n` and `pass@n` on `{0, 1}` scores. |

Run `telltail --help` or `telltail <subcommand> --help` for full flag documentation.

---

## Performance

- **Single-pass zero-DOM streaming**: JSONL rows are deserialized directly into typed structs without building intermediate `serde_json::Value` trees.
- **Bitset set-coverage**: Arbitrary-width `Vec<u64>` bitsets evaluate pair complementarity, greedy coverage, and exhaustive `exact-k` combinations in microseconds.
- **Typical latency**: End-to-end streaming analysis runs in **~25 ms** on standard evaluation panels with zero external runtime dependencies.

---

## Architecture

- [`src/schema.rs`](src/schema.rs) — Canonical `OutcomeRow` streaming JSONL loader and strict validator.
- [`src/contracts.rs`](src/contracts.rs) — Fail-closed typed-contract guards, privacy locator scanner, CSV formula neutralization, deterministic sorted JSON.
- [`src/intervals.rs`](src/intervals.rs) — Wilson score intervals and exact two-sided probability-ordering binomial $p$-values / $\log p$-values (`libm::lgamma`).
- [`src/analysis.rs`](src/analysis.rs) — Panel validation, availability brackets, $\hat{\pi}_0$ / $\hat{\pi}_1$, threshold & bucket evidence, sample-size guidance, witnesses, `instance-matrix.jsonl`, and `headline` digest.
- [`src/paired_discordance.rs`](src/paired_discordance.rs) — All-pair 2×2 discordance tables, exact McNemar $p$ / $\log p$, Holm FWER, CSV/JSON/witness export.
- [`src/set_coverage.rs`](src/set_coverage.rs) — Pair complementarity, greedy max-marginal coverage, exact-`k` bitset search, and fixed-set confirmation.
- [`src/fragility.rs`](src/fragility.rs) — Exact integer flip-numbers with self-verifying witness certificates.
- [`src/trials.rs`](src/trials.rs) — Continuous k-trial reliability (`worst-of-n`) and capability (`best-of-n`) streaming analyzer (`pass^n` / `pass@n` generalization).

---

## Academic Lineage & Citation

`telltail` builds on classic finite-sample inference and combinatorial coverage literature:

- J. W. Boag (1949). *Maximum Likelihood Estimates of the Proportion of Patients Cured by Cancer Therapy*. JRSS Series B, 11(1):15–53. [DOI](https://doi.org/10.1111/j.2517-6161.1949.tb00020.x)
- Diane Lambert (1992). *Zero-Inflated Poisson Regression, with an Application to Defects in Manufacturing*. Technometrics, 34(1):1–14.
- Edwin B. Wilson (1927). *Probable Inference, the Law of Succession, and Statistical Inference*. JASA, 22(158):209–212. [DOI](https://doi.org/10.1080/01621459.1927.10502953)
- Quinn McNemar (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika, 12(2):153–157. [DOI](https://doi.org/10.1007/BF02295996)
- Sture Holm (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics, 6(2):65–70. [JSTOR](https://www.jstor.org/stable/4615733)
- G. L. Nemhauser, L. A. Wolsey, & M. L. Fisher (1978). *An Analysis of Approximations for Maximizing Submodular Set Functions—I*. Mathematical Programming, 14:265–294. [DOI](https://doi.org/10.1007/BF01588971)

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). See [`LICENSE`](LICENSE) for license terms.
