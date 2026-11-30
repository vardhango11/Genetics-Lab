# GENETIC / LAB

**GPU-Accelerated & Privacy-Preserving Genomic Association Studies**  
*Wordmark:* `GENETIC / LAB`  
*Application Version:* 1.0.0  

---

## 1. Overview

**Genetic Lab** is an interactive, browser-based scientific research exploration and numerical validation platform designed for GPU-accelerated Genome-Wide Association Studies (GWAS) and confidential computing workflows.

Built upon empirical laboratory benchmarks executed on modern workstation accelerators (NVIDIA Ada Lovelace architecture), Genetic Lab enables geneticists, bioinformaticians, and computer scientists to interactively explore statistical associations, evaluate computational scaling, inspect GPU hardware telemetry, test numerical concordance against independent CPU baselines, and simulate authenticated genomic data containerization in real time.

---

## 2. Key Features & Page Directory

Genetic Lab provides eleven comprehensive research workspaces:

1. **Research Overview (`/`):** Executive summary of research metrics, interactive execution time comparisons, statistical inflation summaries, and scientific boundaries.
2. **Dataset Statistics (`/datasets` / `/dataset-statistics`):** Interactive distribution plots for 1,221 variants, chromosome maps, Hardy-Weinberg equilibrium analysis, call rates, and causal variant effect recovery ($h^2 = 0.50$).
3. **Genomic Explorer (`/genomics` / `/genomic-explorer`):** High-density interactive Manhattan and Q-Q plots, genomic inflation factors ($\lambda_{\text{GC}} = 1.037$ linear, $1.081$ logistic), 5 causal variant callouts, variant inspection drawers, and dual-model comparison tables.
4. **Performance Analytics (`/performance`):** Runtime scaling across 9 fixed-cohort tiers (10MB to 50GB), 4-tier repeated benchmarks, cohort scaling (Exp A: $N=4,096$ to $16,384$), variant scaling (Exp B: $M=100\text{k}$ to $1\text{M}$), and interactive GWAS runtime calculators.
5. **GPU Telemetry (`/gpu` / `/gpu-analytics`):** Hardware specifications (`sm_89`, RTX 2000 Ada, `nvcc 12.8.93`, driver `580.178.04`), 30-minute continuous telemetry (1,817.15s, 15 workloads), thermal headroom analysis, clock stability (2,505–2,535 MHz), and dual-scope VRAM allocation analysis (`device_wide` vs `process_specific`).
6. **Numerical Validation (`/validation`):** Comprehensive audit comparing GPU CUDA execution against independent double-precision Python Statsmodels baselines across 200 evaluated checks (140 individual records + 60 historical log checks across 6 tiers, 100% pass rate).
7. **Statistics Lab (`/statistics-lab`):** Five interactive statistical tools: Descriptive Statistics, Multiple Testing Calibration (Nominal, Bonferroni, Benjamini-Hochberg FDR), Confidence Intervals, Probability Distributions ($\mathcal{N}, \chi^2_1, t$), and Genomic Memory Sizing.
8. **Interactive Encryption Lab (`/encryption-lab`):** In-browser AES-128-GCM Web Crypto playground, `.gwasenc v1` binary container anatomy inspector, framing overhead calculator ($< 0.002\%$), and verified end-to-end pipeline verification (exact match, tamper rejection).
9. **About the Project (`/about`):** Academic context, research motivation, core challenges in biobank-scale genomics, and computational problem formulation.
10. **System Architecture (`/architecture`):** Four-view architectural blueprints (Gyosa reference, Implemented Phase 1, Proposed Phase 2 TEE, Genetic Lab UI), component inspector, and interactive 8-stage pipeline walkthrough.
11. **Scientific Methodology (`/methodology`):** Mathematical formulations (FWL Theorem OLS, IRLS Newton-Raphson, Cholesky solves), interactive 512-SNP chunk streaming simulator, and tolerance criteria.

---

## 3. Technology Stack

- **Framework:** React 19 (TypeScript 5.8)
- **Bundler & Dev Server:** Vite 8 (Rolldown engine)
- **Styling:** Tailwind CSS 4 with minimalist monochrome aesthetic and full Light/Dark theme switching
- **Visualizations:** Plotly.js (`plotly.js-dist-min`) lazy-loaded on demand
- **Cryptography:** Native browser Web Cryptography API (`SubtleCrypto` AES-128-GCM, CSPRNG nonces)
- **Icons:** Lucide React
- **Architecture:** 100% Client-side SPA — zero external database, zero paid APIs, zero cloud backend dependencies

---

## 4. Prerequisites

- **Node.js:** `v20.0.0` or higher (tested on Node v20–v22)
- **Package Manager:** `npm` (v10 or higher)

---

## 5. Quick Start & Execution

### Installation
Clone the repository and install dependencies using `npm ci`:
```bash
npm ci
```

### Start Development Server
```bash
npm run dev
```
The application will be available at `http://localhost:5173/`.

### Production Build & Preview
To create an optimized production build:
```bash
npm run build
```
To preview the production build locally:
```bash
npm run preview
```
The preview server will start at `http://localhost:4173/`.

### Linting
```bash
npm run lint
```

---

## 6. Project Structure

```text
geneticlabs/
├── data/                  # Single source of truth for permanent research artifacts (33 files)
│   ├── benchmarks/        # Scaling matrices, runtime benchmarks, VRAM telemetry
│   ├── encryption/        # AES-128-GCM benchmark runs & validation reports
│   ├── genomic/           # GWAS association results, variant maps, QC metrics
│   ├── metadata/          # Preprocessing manifests, cohort specs, figure plans
│   ├── provenance/        # Cryptographic catalog (data_catalog.json with SHA-256 digests)
│   ├── system/            # Host and GPU hardware/software environment specs
│   ├── telemetry/         # 30-minute continuous hardware sensor observations
│   └── validation/        # GPU vs Statsmodels concordance records across 6 tiers
├── docs/                  # Release documentation
│   └── DATA_CATALOG.md    # Comprehensive scientific data catalog and inventory
├── public/                # Public assets and static served mirror of data/
│   ├── data/              # Auto-synchronized serving mirror generated from data/
│   └── favicon.svg        # Application icon
├── scripts/               # Automation scripts
│   └── sync-data.js       # Cryptographic synchronization script (data/ -> public/data/)
├── src/                   # Application source code
│   ├── components/        # Reusable scientific UI components and charts
│   ├── hooks/             # Data loading and window state hooks
│   ├── lib/               # Mathematical, statistical, cryptographic, and chart utilities
│   ├── pages/             # 11 operational application route views
│   ├── App.tsx            # Route configuration and lazy-loading boundaries
│   └── main.tsx           # Application entrypoint
├── index.html             # Application HTML template
├── package.json           # Project manifest and scripts
├── package-lock.json      # Locked dependency tree
├── tsconfig.json          # TypeScript project configuration
├── vite.config.ts         # Vite bundler configuration
└── README.md              # Project documentation
```

---

## 7. Research Data & Cryptographic Provenance

All research data bundled with Genetic Lab is permanent and read-only. The application implements an automated single-source-of-truth architecture:
- Authoritative files reside in `data/`.
- Prior to development (`predev`) or building (`prebuild`), `scripts/sync-data.js` validates all 33 catalog entries against `data/provenance/data_catalog.json` using SHA-256 cryptographic hashes and mirrors them to `public/data/`.
- No raw individual genotypes or patient records are bundled; all data consists of aggregated summary statistics, locus maps, timing measurements, and anonymized synthetic validation records.

---

## 8. Scientific Scope & Disclosures

1. **Synthetic Evaluation Cohorts:** All genetic associations, phenotypes, and covariates were generated under controlled simulated binomial sampling for algorithm benchmarking and verification. They do not constitute human clinical diagnoses or medical risk estimates.
2. **Archived Laboratory Telemetry:** Hardware timings, memory footprints, and thermal metrics reflect empirical observations recorded during laboratory execution on an NVIDIA RTX 2000 Ada Generation GPU.
3. **Data Availability Across Tiers:** Complete per-variant association tables are preserved for the baseline 10MB dataset ($M=1,221$). Higher workload tiers preserve execution times, kernel throughputs, peak memory, and sampled validation concordance subsets.
4. **Numerical Concordance Scope:** Numerical concordance represents mathematical equivalence to double-precision Statsmodels baselines within floating-point tolerance ($\le 4.68 \times 10^{-12}$ for Linear OLS; $\approx 1.769 \times 10^{-9}$ for Logistic IRLS), not predictive accuracy.
5. **Confidential Computing Boundary:** AES-128-GCM containerization provides authenticated privacy at rest and tamper-evident network transit. Computation occurs on decrypted memory arrays within the workstation hardware boundary (client Ada Lovelace GPUs lack hardware TEE enclaves; `CC State: OFF`).

---

## 9. Academic Reference

The base research foundation and distributed genomic architecture are detailed in:

> Cláudia V. Brito, Pedro G. Ferreira, and João T. Paulo,  
> **"Exploiting Trusted Execution Environments and Distributed Computation for Genomic Association Tests,"**  
> *IEEE Journal of Biomedical and Health Informatics*, Vol. 30, No. 2, February 2026.  
> DOI: [10.1109/JBHI.2025.3562364](https://doi.org/10.1109/JBHI.2025.3562364)

---

## 10. Development & Testing Resources

Automated test suites (176 tests across 13 suites), test configurations, development milestone logs, and visual verification screenshots are archived separately in the sibling directory:
```
../geneticlabs-extras/
```
The extras directory is optional and is **not** required to install, build, or operate the Genetic Lab release application. Comprehensive restoration instructions are provided in `geneticlabs-extras/README.md`.
