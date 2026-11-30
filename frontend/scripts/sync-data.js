#!/usr/bin/env node

/**
 * scripts/sync-data.js
 *
 * Deterministic synchronization mechanism:
 * Authoritative source: /data/
 * Served destination:   /public/data/
 *
 * Guarantees:
 * 1. public/data/ is completely derived from data/.
 * 2. Stale files in public/data/ are automatically pruned.
 * 3. Every mirrored file is cryptographically validated via SHA-256 against data/.
 * 4. Research repositories (/project, /gwas_lab_run/project) are never touched.
 */

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const SOURCE_DIR = path.join(ROOT_DIR, 'data');
const TARGET_DIR = path.join(ROOT_DIR, 'public', 'data');

function sha256(filePath) {
  const fileBuffer = fs.readFileSync(filePath);
  const hashSum = crypto.createHash('sha256');
  hashSum.update(fileBuffer);
  return hashSum.digest('hex');
}

function getAllFiles(dirPath, arrayOfFiles = []) {
  if (!fs.existsSync(dirPath)) return arrayOfFiles;
  const entries = fs.readdirSync(dirPath, { withFileTypes: true });

  for (const entry of entries) {
    const fullPath = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      getAllFiles(fullPath, arrayOfFiles);
    } else if (entry.isFile()) {
      arrayOfFiles.push(fullPath);
    }
  }

  return arrayOfFiles;
}

console.log('[sync-data] Synchronizing authoritative /data/ -> /public/data/ ...');

if (!fs.existsSync(SOURCE_DIR)) {
  console.error(`[sync-data] Error: Authoritative data directory not found at: ${SOURCE_DIR}`);
  process.exit(1);
}

// 1. Gather all files in authoritative source
const sourceFiles = getAllFiles(SOURCE_DIR);
const relativeSourceFiles = new Set(sourceFiles.map(f => path.relative(SOURCE_DIR, f)));

// 2. Remove stale files in public/data/
if (fs.existsSync(TARGET_DIR)) {
  const existingTargetFiles = getAllFiles(TARGET_DIR);
  for (const targetFile of existingTargetFiles) {
    const rel = path.relative(TARGET_DIR, targetFile);
    if (!relativeSourceFiles.has(rel)) {
      console.log(`[sync-data] Removing stale served file: public/data/${rel}`);
      fs.unlinkSync(targetFile);
    }
  }
} else {
  fs.mkdirSync(TARGET_DIR, { recursive: true });
}

// 3. Copy files and verify checksums
let synchronizedCount = 0;
for (const srcFile of sourceFiles) {
  const rel = path.relative(SOURCE_DIR, srcFile);
  const destFile = path.join(TARGET_DIR, rel);

  fs.mkdirSync(path.dirname(destFile), { recursive: true });
  fs.copyFileSync(srcFile, destFile);

  const srcHash = sha256(srcFile);
  const destHash = sha256(destFile);

  if (srcHash !== destHash) {
    console.error(`[sync-data] Verification failed on: ${rel} (checksum mismatch)`);
    process.exit(1);
  }

  synchronizedCount++;
}

console.log(`[sync-data] Successfully synchronized & verified ${synchronizedCount} files.`);

// 4. Verify catalog integrity
const catalogPath = path.join(SOURCE_DIR, 'provenance', 'data_catalog.json');
if (fs.existsSync(catalogPath)) {
  const catalog = JSON.parse(fs.readFileSync(catalogPath, 'utf-8'));
  for (const entry of catalog.files) {
    const filePath = path.join(ROOT_DIR, entry.path);
    if (!fs.existsSync(filePath)) {
      console.error(`[sync-data] Catalog error: registered file missing on disk: ${entry.path}`);
      process.exit(1);
    }
    const currentHash = sha256(filePath);
    if (currentHash !== entry.sha256) {
      console.error(`[sync-data] Catalog error: checksum mismatch for ${entry.path}\nExpected: ${entry.sha256}\nObserved: ${currentHash}`);
      process.exit(1);
    }
  }
  console.log(`[sync-data] Cryptographically verified all ${catalog.files.length} catalog items against disk.`);
}
