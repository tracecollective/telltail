//! Confidence intervals and exact binomial p-values for bounded benchmark diagnostics.

/// Standard normal 97.5th percentile (`Φ⁻¹(0.975)`) for two-sided 95% Wilson score intervals.
pub const Z_95: f64 = 1.959963984540054;

/// Return the Wilson score interval for a binomial proportion `successes / n`.
///
/// # References
/// - `wilson-1927`: Edwin B. Wilson (1927), "Probable Inference, the Law of Succession, and
///   Statistical Inference", *Journal of the American Statistical Association* 22(158):209–212,
///   <https://doi.org/10.1080/01621459.1927.10502953>.
/// - Differential oracle: `statsmodels.stats.proportion.proportion_confint(method="wilson")`.
pub fn wilson_interval(successes: usize, n: usize, z: f64) -> Result<(f64, f64), String> {
    if successes > n {
        return Err("successes cannot exceed n".to_string());
    }
    if n == 0 {
        return Ok((f64::NAN, f64::NAN));
    }
    let (mut low, mut high) = wilson_bounds(successes as f64 / n as f64, n, z);
    if successes == 0 {
        low = 0.0;
    }
    if successes == n {
        high = 1.0;
    }
    Ok((low.max(0.0), high.min(1.0)))
}

/// Return the Wilson score interval evaluated at a hypothesized rate in `[0, 1]`.
///
/// Uses the same closed-form score inversion as [`wilson_interval`] for pre-data planning
/// surfaces where no integer count has been observed.
///
/// # References
/// - `wilson-1927`: Edwin B. Wilson (1927), *JASA* 22(158):209–212,
///   <https://doi.org/10.1080/01621459.1927.10502953>.
pub fn wilson_interval_at_rate(rate: f64, n: usize, z: f64) -> Result<(f64, f64), String> {
    if n == 0 {
        return Err("n must be positive".to_string());
    }
    if !(0.0..=1.0).contains(&rate) {
        return Err("rate must be in [0, 1]".to_string());
    }
    let (mut low, mut high) = wilson_bounds(rate, n, z);
    if rate == 0.0 {
        low = 0.0;
    }
    if rate == 1.0 {
        high = 1.0;
    }
    Ok((low.max(0.0), high.min(1.0)))
}

#[inline]
fn wilson_bounds(p: f64, n: usize, z: f64) -> (f64, f64) {
    let nf = n as f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half_width = z * ((p * (1.0 - p) / nf) + (z2 / (4.0 * nf * nf))).sqrt() / denom;
    (center - half_width, center + half_width)
}

/// Return the natural log of the exact binomial PMF `log P(X = successes)` for `X ~ Binomial(n, p)`
/// using `lgamma` and `ln_1p` for numerical stability.
#[inline]
pub fn binomial_log_pmf(successes: usize, n: usize, p: f64) -> f64 {
    let nf = n as f64;
    let kf = successes as f64;
    libm::lgamma(nf + 1.0) - libm::lgamma(kf + 1.0) - libm::lgamma(nf - kf + 1.0)
        + kf * p.ln()
        + (nf - kf) * (-p).ln_1p()
}

/// Return the exact two-sided binomial p-value under null proportion `p0`
/// using probability-ordering (sum of all `k` with `P(X = k) <= P(X = successes)`),
/// evaluated in log-space via log-sum-exp.
///
/// # References
/// - Probability-ordering exact binomial test; conceptual lineage: `clopper-pearson-1934` —
///   C. J. Clopper & E. S. Pearson (1934), "The Use of Confidence or Fiducial Limits Illustrated
///   in the Case of the Binomial", *Biometrika* 26(4):404–413.
/// - Differential oracle: `scipy.stats.binomtest(successes, n, p0, alternative="two-sided").pvalue`
///   and `telltail.intervals.exact_binomial_two_sided_pvalue`.
pub fn exact_binomial_two_sided_pvalue(successes: usize, n: usize, p0: f64) -> Result<f64, String> {
    if successes > n {
        return Err("successes cannot exceed n".to_string());
    }
    if !(0.0..=1.0).contains(&p0) {
        return Err("p0 must be in [0, 1]".to_string());
    }
    if n == 0 {
        return Ok(f64::NAN);
    }
    if p0 == 0.0 {
        return Ok(if successes == 0 { 1.0 } else { 0.0 });
    }
    if p0 == 1.0 {
        return Ok(if successes == n { 1.0 } else { 0.0 });
    }

    let observed = binomial_log_pmf(successes, n, p0);
    let mut selected: Vec<f64> = Vec::with_capacity(n + 1);
    let mut scale = f64::NEG_INFINITY;
    for k in 0..=n {
        let lp = binomial_log_pmf(k, n, p0);
        if lp <= observed + 1e-12 {
            if lp > scale {
                scale = lp;
            }
            selected.push(lp);
        }
    }
    if selected.is_empty() {
        return Ok(0.0);
    }
    let sum_exp: f64 = selected.iter().map(|&lp| (lp - scale).exp()).sum();
    let total = scale.exp() * sum_exp;
    Ok(total.min(1.0))
}

/// Return the natural log of the exact two-sided binomial p-value for `0 < p0 < 1`, `n > 0`,
/// preserving evidence scale below IEEE 754 `f64` subnormal underflow (~`1e-324`).
///
/// # References
/// - Probability-ordering exact binomial test in log-sum-exp form; matches
///   `telltail.paired_discordance._exact_binomial_two_sided_log_pvalue` and SciPy log-PMF/logsumexp oracle.
pub fn exact_binomial_two_sided_log_pvalue(
    successes: usize,
    n: usize,
    p0: f64,
) -> Result<f64, String> {
    if n == 0 {
        return Err("n must be positive".to_string());
    }
    if successes > n {
        return Err("successes must satisfy 0 <= successes <= n".to_string());
    }
    if !(p0 > 0.0 && p0 < 1.0) {
        return Err("p0 must be strictly between 0 and 1".to_string());
    }

    let observed = binomial_log_pmf(successes, n, p0);
    let mut selected: Vec<f64> = Vec::with_capacity(n + 1);
    let mut scale = f64::NEG_INFINITY;
    for k in 0..=n {
        let lp = binomial_log_pmf(k, n, p0);
        if lp <= observed + 1e-12 {
            if lp > scale {
                scale = lp;
            }
            selected.push(lp);
        }
    }
    let sum_exp: f64 = selected.iter().map(|&lp| (lp - scale).exp()).sum();
    Ok((scale + sum_exp.ln()).min(0.0))
}
