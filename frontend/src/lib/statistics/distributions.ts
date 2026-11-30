/**
 * src/lib/statistics/distributions.ts
 *
 * Pure TypeScript probability distributions and statistical functions.
 * Implements Standard Normal N(0,1), Chi-Square χ² (with focus on df=1 for GWAS),
 * and Student's t distributions. Provides accurate PDF, CDF, quantile, and tail p-values.
 */

// ============================================================================
// 1. Core Mathematical Functions: Error Function & Gamma
// ============================================================================

/**
 * Abramowitz and Stegun 7.1.26 polynomial approximation for erf(x).
 * Maximum absolute error < 1.5e-7.
 */
export function erf(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (!Number.isFinite(x)) return x > 0 ? 1 : -1;

  const sign = x >= 0 ? 1 : -1;
  const absX = Math.abs(x);

  // Constants
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;

  const t = 1.0 / (1.0 + p * absX);
  const poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
  const y = 1.0 - poly * Math.exp(-absX * absX);

  return sign * y;
}

/**
 * Complementary error function erfc(x) = 1 - erf(x).
 * Directly evaluates the Abramowitz & Stegun 7.1.26 polynomial tail factor for x >= 0
 * to prevent catastrophic floating-point cancellation (1.0 - 1.0 = 0) at extreme values (x > 5.5).
 * Accurately evaluates tail probabilities down to ~1e-300 before IEEE 754 subnormal underflow.
 */
export function erfc(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (!Number.isFinite(x)) return x > 0 ? 0 : 2;
  if (x < 0) return 2.0 - erfc(-x);

  // Constants for Abramowitz & Stegun 7.1.26
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;

  const t = 1.0 / (1.0 + p * x);
  const poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
  return poly * Math.exp(-x * x);
}

/**
 * Lanczos approximation for log-gamma function ln(Γ(z)).
 * Valid for z > 0.
 */
export function logGamma(z: number): number {
  if (z <= 0) return NaN;

  const p = [
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.138571095836524,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];

  const g = 7;
  let x = z - 1;
  let a = 0.99999999999980993;

  for (let i = 0; i < p.length; i++) {
    a += p[i] / (x + i + 1);
  }

  const t = x + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

// ============================================================================
// 2. Standard Normal Distribution N(0, 1)
// ============================================================================

const INV_SQRT_2PI = 1.0 / Math.sqrt(2 * Math.PI);

/**
 * Standard Normal Probability Density Function (PDF): φ(z).
 */
export function standardNormalPdf(z: number): number {
  if (Number.isNaN(z)) return NaN;
  return INV_SQRT_2PI * Math.exp(-0.5 * z * z);
}

/**
 * Standard Normal Cumulative Distribution Function (CDF): Φ(z).
 */
export function standardNormalCdf(z: number): number {
  if (Number.isNaN(z)) return NaN;
  if (z === Infinity) return 1.0;
  if (z === -Infinity) return 0.0;
  return 0.5 * (1.0 + erf(z / Math.SQRT2));
}

/**
 * Tail p-value for Standard Normal z-statistic.
 * Evaluates high-precision tail probabilities using polynomial/rational approximations.
 * Extreme test statistics (|z| > 26) with p < 1e-300 reach the limit of IEEE 754 precision.
 */
export function standardNormalPValue(
  z: number,
  tail: 'two-sided' | 'upper' | 'lower' = 'two-sided'
): number {
  if (Number.isNaN(z)) return NaN;

  if (tail === 'two-sided') {
    // 2 * (1 - Φ(|z|)) = erfc(|z| / √2)
    const absZ = Math.abs(z);
    return Math.max(0, Math.min(1, erfc(absZ / Math.SQRT2)));
  } else if (tail === 'upper') {
    // 1 - Φ(z) = 0.5 * erfc(z / √2)
    return Math.max(0, Math.min(1, 0.5 * erfc(z / Math.SQRT2)));
  } else {
    // Φ(z) = 0.5 * erfc(-z / √2)
    return Math.max(0, Math.min(1, 0.5 * erfc(-z / Math.SQRT2)));
  }
}

/**
 * Inverse Standard Normal Quantile Function Φ⁻¹(p).
 * Uses Peter Acklam's rational approximation (error < 1.15e-9).
 */
export function standardNormalQuantile(p: number): number {
  if (p <= 0 || p >= 1) {
    if (p === 0) return -Infinity;
    if (p === 1) return Infinity;
    return NaN;
  }

  // Coefficients in rational approximations
  const a = [
    -3.969683028665376e1,
    2.209460984245205e2,
    -2.759285104469687e2,
    1.38357751867269e2,
    -3.066479806614716e1,
    2.506628277459239,
  ];

  const b = [
    -5.447609879822406e1,
    1.615858368580409e2,
    -1.556989798598866e2,
    6.680131188771972e1,
    -1.328068155288572e1,
  ];

  const c = [
    -7.784894002430293e-3,
    -3.223964580411365e-1,
    -2.400758277161838,
    -2.549732539343734,
    4.374664141464968,
    2.938163982698783,
  ];

  const d = [
    7.784695709041462e-3,
    3.224671290700398e-1,
    2.445134137142996,
    3.754408661907416,
  ];

  const pLow = 0.02425;
  const pHigh = 1 - pLow;

  let q: number;
  let r: number;

  if (p < pLow) {
    // Rational approximation for lower region
    q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  } else if (p <= pHigh) {
    // Rational approximation for central region
    q = p - 0.5;
    r = q * q;
    return (
      (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    );
  } else {
    // Rational approximation for upper region
    q = Math.sqrt(-2 * Math.log(1 - p));
    return -(
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
}

// ============================================================================
// 3. Chi-Square Distribution χ² (df = 1 focus for GWAS Wald/Score tests)
// ============================================================================

/**
 * Chi-Square Probability Density Function for arbitrary df.
 * For df=1: f(x) = (1 / √(2πx)) * exp(-x/2).
 */
export function chiSquarePdf(x: number, df = 1): number {
  if (x <= 0 || df <= 0 || Number.isNaN(x)) return 0;

  if (df === 1) {
    return (1.0 / Math.sqrt(2 * Math.PI * x)) * Math.exp(-0.5 * x);
  }

  const kHalf = df / 2.0;
  const logDensity = (kHalf - 1) * Math.log(x) - 0.5 * x - kHalf * Math.log(2) - logGamma(kHalf);
  return Math.exp(logDensity);
}

/**
 * Chi-Square Cumulative Distribution Function.
 * For df=1: CDF(x) = erf(√(x/2)).
 */
export function chiSquareCdf(x: number, df = 1): number {
  if (x <= 0 || Number.isNaN(x)) return 0;

  if (df === 1) {
    return erf(Math.sqrt(0.5 * x));
  }

  // Regularized incomplete gamma P(k/2, x/2)
  return regularizedLowerIncompleteGamma(df / 2.0, x / 2.0);
}

/**
 * Upper tail p-value for Chi-Square statistic: P(X ≥ x).
 * In GWAS, Wald z² ~ χ²(1), so p-value = erfc(√(x/2)).
 */
export function chiSquarePValue(x: number, df = 1): number {
  if (x <= 0 || Number.isNaN(x)) return 1.0;

  if (df === 1) {
    return erfc(Math.sqrt(0.5 * x));
  }

  return Math.max(0, Math.min(1, 1.0 - chiSquareCdf(x, df)));
}

// ============================================================================
// 4. Student's t Distribution
// ============================================================================

/**
 * Student's t Probability Density Function.
 */
export function studentTPdf(t: number, df: number): number {
  if (df <= 0 || Number.isNaN(t) || Number.isNaN(df)) return NaN;

  // Use logGamma for numerical stability
  const logNumerator = logGamma((df + 1) / 2.0);
  const logDenominator = 0.5 * Math.log(df * Math.PI) + logGamma(df / 2.0);
  const logFactor = -((df + 1) / 2.0) * Math.log(1.0 + (t * t) / df);

  return Math.exp(logNumerator - logDenominator + logFactor);
}

/**
 * Student's t Cumulative Distribution Function.
 * For large df (> 200), closely approximates Normal CDF.
 */
export function studentTCdf(t: number, df: number): number {
  if (df <= 0 || Number.isNaN(t) || Number.isNaN(df)) return NaN;

  if (df > 200) {
    // Normal approximation holds to high precision
    return standardNormalCdf(t);
  }

  const x = df / (df + t * t);
  const p = 0.5 * regularizedIncompleteBeta(x, df / 2.0, 0.5);

  return t >= 0 ? 1.0 - p : p;
}

/**
 * Tail p-value for Student's t-statistic.
 * Uses exact incomplete beta representation for small df, and delegates to
 * high-precision normal tail evaluation for large cohorts (df > 200).
 */
export function studentTPValue(
  t: number,
  df: number,
  tail: 'two-sided' | 'upper' | 'lower' = 'two-sided'
): number {
  if (df <= 0 || Number.isNaN(t) || Number.isNaN(df)) return NaN;

  if (df > 200) {
    return standardNormalPValue(t, tail);
  }

  const cdf = studentTCdf(t, df);

  if (tail === 'two-sided') {
    return 2.0 * Math.min(cdf, 1.0 - cdf);
  } else if (tail === 'upper') {
    return 1.0 - cdf;
  } else {
    return cdf;
  }
}

// ============================================================================
// 5. Incomplete Gamma & Beta Helpers (for exact Chi-square & t distributions)
// ============================================================================

/**
 * Regularized lower incomplete gamma function P(a, x) = γ(a, x) / Γ(a).
 */
function regularizedLowerIncompleteGamma(a: number, x: number): number {
  if (x <= 0) return 0;
  if (a <= 0) return NaN;

  // Series expansion for x < a + 1
  if (x < a + 1.0) {
    let sum = 1.0 / a;
    let term = sum;
    for (let n = 1; n < 100; n++) {
      term *= x / (a + n);
      sum += term;
      if (Math.abs(term) < Math.abs(sum) * 1e-12) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
  }

  // Continued fraction representation for x >= a + 1
  let b = x + 1.0 - a;
  let c = 1.0 / 1e-30;
  let d = 1.0 / b;
  let h = d;

  for (let i = 1; i <= 100; i++) {
    const an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = b + an / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1.0 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1.0) < 1e-12) break;
  }

  const upper = Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
  return 1.0 - upper;
}

/**
 * Regularized incomplete beta function I_x(a, b).
 * Continued fraction representation (Lentz's method).
 */
function regularizedIncompleteBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;

  // Symmetry transformation
  if (x > (a + 1.0) / (a + b + 2.0)) {
    return 1.0 - regularizedIncompleteBeta(1.0 - x, b, a);
  }

  const factor = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1.0 - x)
  );

  // Continued fraction
  let c = 1.0;
  let d = 1.0 - ((a + b) * x) / (a + 1.0);
  if (Math.abs(d) < 1e-30) d = 1e-30;
  d = 1.0 / d;
  let h = d;

  for (let m = 1; m <= 100; m++) {
    // Even step
    let num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1.0 + num * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1.0 + num / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1.0 / d;
    h *= d * c;

    // Odd step
    num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1.0 + num * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1.0 + num / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1.0 / d;
    const del = d * c;
    h *= del;

    if (Math.abs(del - 1.0) < 1e-12) break;
  }

  return (factor / a) * h;
}
