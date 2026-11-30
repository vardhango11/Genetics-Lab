/**
 * src/lib/statistics/formatting.ts
 *
 * Consistent formatting utilities for scientific notation and numeric displays.
 */

/**
 * Format a number into standard scientific notation (e.g. 1.25e-11).
 */
export function formatScientific(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || isNaN(value)) return 'N/A';
  if (value === 0) return '0.00';
  if (Math.abs(value) >= 0.001 && Math.abs(value) < 1000) {
    return value.toFixed(digits);
  }
  return value.toExponential(digits);
}

/**
 * Format a number with localized thousands separators (e.g. 1,000,000).
 */
export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || isNaN(value)) return 'N/A';
  return value.toLocaleString();
}
