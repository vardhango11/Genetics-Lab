/**
 * src/lib/data/parsers.ts
 *
 * Robust, lightweight parser utilities for scientific CSV, JSON and numeric conversions.
 * Properly handles RFC 4180 quotes, scientific notation, NaN and explicit boolean/null values.
 */

/**
 * Parse an RFC 4180-compliant CSV string into an array of object records.
 * Correctly handles:
 * - Comma delimiters inside double quotes
 * - Escaped double quotes ("")
 * - Windows (\r\n) and Unix (\n) line breaks
 * - Leading/trailing whitespace around unquoted fields
 */
export function parseCSV(csvText: string): Record<string, string>[] {
  const cleanText = csvText.replace(/^\uFEFF/, '').trim(); // Remove UTF-8 BOM if present
  if (!cleanText) return [];

  const rows: string[][] = [];
  let currentRow: string[] = [];
  let currentField = '';
  let insideQuotes = false;

  for (let i = 0; i < cleanText.length; i++) {
    const char = cleanText[i];
    const nextChar = cleanText[i + 1];

    if (char === '"') {
      if (insideQuotes && nextChar === '"') {
        // Escaped quote: "" -> "
        currentField += '"';
        i++; // skip next quote
      } else {
        // Toggle quote mode
        insideQuotes = !insideQuotes;
      }
    } else if (char === ',' && !insideQuotes) {
      // End of field
      currentRow.push(currentField.trim());
      currentField = '';
    } else if ((char === '\r' || char === '\n') && !insideQuotes) {
      // End of line
      if (char === '\r' && nextChar === '\n') {
        i++; // skip \n in CRLF
      }
      currentRow.push(currentField.trim());
      currentField = '';
      if (currentRow.length > 0 && currentRow.some(field => field.length > 0)) {
        rows.push(currentRow);
      }
      currentRow = [];
    } else {
      currentField += char;
    }
  }

  // Push last field and row if any
  if (currentField.length > 0 || currentRow.length > 0) {
    currentRow.push(currentField.trim());
    if (currentRow.some(field => field.length > 0)) {
      rows.push(currentRow);
    }
  }

  if (rows.length < 2) return [];

  const headers = rows[0].map(h => h.trim());
  const records: Record<string, string>[] = [];

  for (let r = 1; r < rows.length; r++) {
    const row = rows[r];
    const record: Record<string, string> = {};
    for (let c = 0; c < headers.length; c++) {
      record[headers[c]] = row[c] !== undefined ? row[c] : '';
    }
    records.push(record);
  }

  return records;
}

/**
 * Parse a numeric field.
 * Returns null if the string is empty, null, undefined or not a valid number.
 * Never converts missing values to 0.
 */
export function parseOptionalNumber(val: string | null | undefined): number | null {
  if (val === null || val === undefined) return null;
  const trimmed = val.trim();
  if (trimmed === '' || trimmed.toLowerCase() === 'nan' || trimmed.toLowerCase() === 'null') {
    return null;
  }
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : null;
}

/**
 * Parse a required numeric field with a fallback.
 */
export function parseNumber(val: string | null | undefined, fallback = 0): number {
  const parsed = parseOptionalNumber(val);
  return parsed !== null ? parsed : fallback;
}

/**
 * Parse an explicit integer.
 */
export function parseIntNumber(val: string | null | undefined, fallback = 0): number {
  const num = parseOptionalNumber(val);
  return num !== null ? Math.round(num) : fallback;
}

/**
 * Explicit boolean conversion.
 * Strictly checks 'true', '1', 'yes' (case-insensitive).
 * Does NOT treat arbitrary non-empty strings as true.
 */
export function parseBoolean(val: string | null | undefined): boolean {
  if (!val) return false;
  const lower = val.trim().toLowerCase();
  return lower === 'true' || lower === '1' || lower === 'yes';
}

/**
 * Documented negative log10 p-value transformation.
 * If p <= 0 or p is extremely small (< 1e-300), caps at 300 to prevent Infinity.
 */
export function toNegLog10P(p: number, displayFloor = 1e-300): number {
  if (!Number.isFinite(p) || p <= 0) {
    return -Math.log10(displayFloor);
  }
  const safeP = Math.max(p, displayFloor);
  return -Math.log10(safeP);
}
