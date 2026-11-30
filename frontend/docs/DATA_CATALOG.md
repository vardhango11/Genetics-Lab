# RESEARCH DATA CATALOG & SCIENTIFIC SPECIFICATION
**Genetic Lab — Permanent Research Data Repository**  
*Wordmark:* `GENETIC / LAB`  
*Catalog Version:* 2.0.0  
*Machine-Readable Manifest:* `data/provenance/data_catalog.json`  

---

## 1. Provenance & Hardware Context

The research datasets bundled with **Genetic Lab** represent empirical outputs from accelerated Genome-Wide Association Studies (GWAS) and confidential computing evaluations.

### Evaluated Execution Environment:
- **Host Workstation:** HP Z4 G5 Workstation (Intel Xeon w5-2565X, 18 cores / 36 threads, 62.4 GiB usable DDR5 RAM).
- **GPU Accelerator:** NVIDIA GeForce RTX 2000 Ada Generation (16 GB GDDR6, Compute Capability `sm_89`, 70W Max TDP).
- **Software Stack:** Ubuntu 24.04.3 LTS (Linux Kernel 7.0), NVIDIA Display Driver `580.178.04`, CUDA Toolkit Compiler `nvcc 12.8.93` (driver runtime compatibility 13.0).
- **Execution Mode:** Synchronous 512-SNP chunk streaming (`cudaDeviceSynchronize()`), standard host heap allocation, and AES-128-GCM containerization.

---

## 2. Inventory of Catalogued Research Assets (33 Files)

All 33 registered files are permanently stored in `data/`, mirrored to `public/data/`, and cryptographically tracked via SHA-256 digests in `data/provenance/data_catalog.json`:

### A. Metadata Specifications
1. `data/metadata/dataset_manifest.json` (2,306 B) — Cohort parameters ($N=1,024$, $M=1,221$, seed 42).
2. `data/metadata/preprocessing_manifest.json` (2,689 B) — Quality control filter criteria (Call rate $\ge 98\%$, $\text{MAF} \ge 1\%$, $\sigma^2 > 1.0 \times 10^{-8}$).
3. `data/metadata/four_tier_plan.json` (4,341 B) — Four-tier workload specifications (10MB to 1GB).
4. `data/metadata/default_config.json` (646 B) — Kernel parameters, block dimensions, and convergence tolerances.
5. `data/metadata/figures_manifest.json` (3,603 B) — Verification manifest for laboratory evaluation ($N=2,048$, $M=1,221$).

### B. Benchmark Measurements & Scaling
6. `data/benchmarks/benchmark_results_repeated.csv` (18,549 B) — 32 repeated runs across 4 tiers (Linear & Logistic models, device-wide VRAM).
7. `data/benchmarks/benchmark_results_single_pass.csv` (4,271 B) — Single-pass baseline timings and process-specific memory profiling.
8. `data/benchmarks/scaling_summary_all_tiers.json` (6,589 B) — Multi-tier summary across repeated runs, cohort scaling (Exp A), variant scaling (Exp B), and large-scale workloads.
9. `data/benchmarks/dataset_scaling.csv` (2,572 B) — Comprehensive scaling matrix spanning 9 fixed-cohort tiers (10MB to 50GB).
10. `data/benchmarks/consolidated_runtime.csv` (3,514 B) — 31 individual measured execution passes across 9 tiers.
11. `data/benchmarks/consolidated_throughput.csv` (3,639 B) — Kernel and program-level throughput distributions (variants/sec).
12. `data/benchmarks/consolidated_memory.csv` (3,392 B) — Empirical VRAM allocations with explicit measurement scope annotations.

### C. Genomic Association Statistics
13. `data/genomic/linear_results.csv` (124,290 B) — Complete per-variant Linear GWAS results ($\beta, \text{SE}, t, p$) for $M=1,221$ SNPs ($N=2,048$).
14. `data/genomic/logistic_results.csv` (153,624 B) — Complete per-variant Logistic IRLS results ($\beta, \text{SE}, z, p, \text{OR}$) for $M=1,221$ SNPs ($N=2,048$).
15. `data/genomic/variants.csv` (42,282 B) — Locus mapping table (Chromosome, Base Position, Ref/Alt alleles, Target MAF).
16. `data/genomic/causal_variants.csv` (237 B) — Ground-truth causal variants with planted continuous and binary effect sizes.
17. `data/genomic/variant_qc.csv` (101,823 B) — Empirical variant QC metrics (Call rate, observed MAF, genotype variance).
18. `data/genomic/top_associations_linear.csv` (2,098 B) — Top 20 ranked linear GWAS associations.
19. `data/genomic/top_associations_logistic.csv` (2,411 B) — Top 20 ranked logistic GWAS associations.
20. `data/genomic/statistical_summary.json` (3,958 B) — Genomic inflation factors ($\lambda_{\text{GC}} = 1.037$ linear, $1.081$ logistic) and causal recovery counts.

### D. Numerical Validation & Concordance
21. `data/validation/validation_results.csv` (16,911 B) — 50 baseline validation records comparing GPU vs Statsmodels double-precision reference models.
22. `data/validation/validation_summary.csv` (1,840 B) — Consolidated multi-tier concordance summary across 12 model evaluations (200 checks, 100% pass rate).
23. `data/validation/validation_summary.txt` (108 B) — Laboratory verification certificate.
24. `data/validation/4gb_concordance.csv` (5,182 B) — 30 individual validation checks for the 4GB workload tier.
25. `data/validation/16gb_concordance.csv` (5,160 B) — 30 individual validation checks for the 16GB workload tier.
26. `data/validation/32gb_concordance.csv` (5,178 B) — 30 individual validation checks for the 32GB workload tier.

### E. Cryptographic Confidential Computing
27. `data/encryption/encryption_benchmark.csv` (2,932 B) — Multi-tier AES-128-GCM execution times, throughput (MB/s), and SHA-256 roundtrip checks.
28. `data/encryption/encryption_summary.csv` (567 B) — Aggregated encryption benchmark summary across 4 payload tiers.
29. `data/encryption/encryption_validation_report.json` (366 B) — End-to-end synthetic 10MB pipeline verification report (exact match, tamper rejection, cleanup).

### F. Telemetry & Platform Telemetry
30: `data/telemetry/sustained_workload_telemetry.json` (5,939 B) — 30-minute continuous execution telemetry (15 workloads, aggregate sensor stats: mean temp 50.2°C, peak temp 69.0°C).
31. `data/system/gpu_configuration.txt` (4,210 B) — NVIDIA-SMI system query detailing clocks, PCIe, memory, and driver version.
32. `data/system/software_environment.txt` (1,480 B) — OS, Python runtime, compiler tools, and library dependencies.
33. `data/system/hardware_configuration.txt` (1,890 B) — CPU, motherboard, host memory, and storage controller topology.

---

## 3. Data Synchronization Architecture

To eliminate serving inconsistencies, Genetic Lab implements an automated single-source-of-truth pipeline:
- **Authoritative Source:** `data/`
- **Generated Serving Mirror:** `public/data/`
- **Synchronization Engine:** `scripts/sync-data.js`
- **Build Hooks:** Automatically triggered prior to `npm run dev` and `npm run build` via `predev` and `prebuild` scripts.
