# Privacy-Aware GPU-Based GWAS Research Prototype

## 1. Project Objective

This repository contains the B.Tech final-year research prototype: **GPU-Based Confidential Computing for Privacy-Preserving, Distributed Genome-Wide Association Studies**.

The Phase 1 objective is to develop and evaluate a high-performance, privacy-aware CUDA Genome-Wide Association Study (GWAS) engine capable of:
1. High-throughput per-SNP covariate-adjusted **Linear GWAS** (continuous traits) via Frisch-Waugh-Lovell (FWL) orthogonal projection.
2. Robust per-SNP covariate-adjusted **Logistic GWAS** (case-control binary traits) via Iteratively Reweighted Least Squares (IRLS / Newton-Raphson) with Cholesky linear solves.
3. Authenticated cryptographic confidentiality (**AES-128-GCM**) protecting genomic datasets at rest and in transit.
4. Scalable GPU execution across workload tiers from 10 MB to 1 GB on an **NVIDIA RTX 2000 Ada Generation** GPU (16 GB VRAM, `sm_89`, CUDA Toolkit 13.3).

---

## 2. Current Implementation Status

- **Current Milestone**: Phase 8 — Statistical Quality & Performance Visualization
- **Implemented Components**:
  - Foundational project directory layout.
  - Python virtual environment (`.venv`) with core scientific dependencies (`numpy`, `scipy`, `pandas`, `statsmodels`, `cryptography`, `matplotlib`, `pytest`).
  - CMake-based CUDA build configuration (`cuda/CMakeLists.txt`) targeting `sm_89` with fallback handling for CPU-only development hosts, configuring `linear_gwas`, `logistic_gwas`, `staging_smoke`, and `device_check`.
  - Minimal CUDA environment diagnostic utility (`cuda/device_check.cu`).
  - Centralized experiment configuration (`configs/default.json`).
  - Unified CLI entry point (`run_all.py`) supporting `doctor`, `smoke`, `full`, and `status` subcommands with atomic stage checkpointing and resume.
  - Shell automation scripts (`scripts/setup_env.sh`, `scripts/setup_lab_environment.sh`, `scripts/check_cuda.sh`, `scripts/env_info.sh`, `scripts/lab_validate.sh`).
  - Synthetic genomic dataset generator (`data/gen_dataset.py`) supporting memory-efficient streaming of raw variant-major float32 genotypes, phenotypes, covariates, and planted causal ground truth.
  - Preprocessing and genomic quality control engine (`data/quality_control.py`, `data/preprocess.py`) supporting sample/variant integrity verification, call rate/MAF/MAC/variance filtering, mean-dosage imputation, and GPU binary staging without full genotype matrix replication.
  - Comprehensive statistical specification document (`STATISTICAL_SPECIFICATION.md`) detailing Frisch-Waugh-Lovell (FWL) linear regression, Cholesky-solved logistic Newton-Raphson/IRLS, p-value calculations, separation handling, output schemas, and GPU contracts.
  - Independent CPU reference validation harness (`validation/reference_models.py`, `validation/gpu_concordance.py`) implementing OLS, FWL, GLM Binomial, and Cholesky IRLS solvers for correctness verification.
  - Reusable C++17/CUDA common infrastructure modules (`cuda/common/`): error reporting (`cuda_utils.cuh`), RAII typed device/pinned memory buffers (`device_buffer.cuh`), GPU discovery & context management (`gpu_context.cuh`, `gpu_context.cu`), CUDA event timers (`timing.cuh`), parallel reduction primitives (`reductions.cuh`), native binary readers (`binary_io.hpp`), dynamic memory-aware chunk planner (`chunk_planner.hpp`), and device-compatible special functions (`statistics.cuh`).
  - Native CUDA FWL Linear GWAS solver (`cuda/linear_gwas.cuh`, `cuda/linear_gwas.cu`): GPU nuisance matrix construction ($Z = [\mathbf{1}_N, C]$), cuSOLVER Dn double-precision QR decomposition, phenotype pre-residualization, streaming per-variant genotype projection in registers, FP64 parallel reductions, on-device exact Student's $t$ $p$-value calculation, and native `--metrics-json` output.
  - Native CUDA Logistic GWAS solver (`cuda/logistic_gwas.cuh`, `cuda/logistic_gwas.cu`): Cooperative per-block IRLS Newton-Raphson solver, bounded backtracking step-halving evaluating softplus log-likelihood, final Fisher information recomputation at fitted parameters $\boldsymbol{\theta}_{\text{final}}$, in-memory Cholesky solve with verified shortcut identity $\text{SE} = 1 / L_{P-1, P-1}$, unclipped direct odds ratio calculation, exact asymptotic Wald $z$-test p-value evaluation, and native `--metrics-json` output.
  - Standalone host C++ test runners (`cuda/test_linear_host.cpp`, `cuda/test_logistic_host.cpp`, `cuda/test_common_host.cpp`) verifying statistical distribution precision against SciPy, Cholesky solver numerical equivalence ($< 10^{-14}$), staging mean imputation, and metrics JSON serialization.
  - Comprehensive gated GPU integration test suites (`tests/test_linear_gwas_gpu.py`, `tests/test_logistic_gwas_gpu.py`, `tests/test_benchmark_gpu.py`) cleanly skipping on laptop and actively gating on workstation.
  - Complete AES-128-GCM authenticated encryption engine (`privacy/crypto_engine.py`, `privacy/container_format.py`): Bounded-memory streaming container format (`.gwasenc`), 128-bit key validation, 96-bit CSPRNG nonces per chunk, authenticated associated data (AAD) binding dataset context and chunk sequences, anti-tamper and anti-truncation detection, safe atomic file operations, and CLI (`python -m privacy.crypto_engine`).
  - Comprehensive privacy test suite (`tests/test_crypto_engine.py`) covering all 26 acceptance tests.
  - Privacy-aware end-to-end workflow orchestrator (`privacy/workflow.py`): Encrypted dataset packaging (`package`), integrity and AAD verification (`verify`), isolated permission-restricted temporary staging (0o700 / 0o600), safe native CUDA execution (`execute`), encrypted output storage (`linear_results.csv.gwasenc`, `logistic_results.csv.gwasenc`), authorized result export (`export`), and comprehensive audit logging.
  - Comprehensive workflow test suite (`tests/test_privacy_workflow.py`) covering all 30 acceptance tests.
  - Reproducible GPU benchmarking engine (`benchmarks/benchmark_runner.py`, `benchmarks/metrics.py`, `benchmarks/gpu_monitor.py`, `benchmarks/crypto_benchmark.py`): Manifest validation, dry-run mode, hardware gating, warmups/repetitions, concurrent VRAM and utilization telemetry, dual throughput calculations, correctness gating, opt-in long-running mode, and CSV reporting (`results/benchmark_results.csv`, `results/encryption_benchmark.csv`).
  - Four-tier experimental scaling orchestrator (`experiments/run_four_tiers.py`, `experiments/validate_tiers.py`, `experiments/four_tier_plan.json`): Machine-readable 4-tier configuration (10 MB, 100 MB, 250 MB, 1 GB), automated dataset preparation, disk-space preflight checks, prerequisite correctness gates, isolated run directories (`results/experiments/<run_id>/<tier>/`), interrupted run resume protocol, and scaling summaries.
  - Comprehensive four-tier test suite (`tests/test_four_tier_experiments.py`) covering all 36 test requirements.
  - Formal experiment plan and methodology documentation (`FOUR_TIER_EXPERIMENT_PLAN.md`, `BENCHMARK_METHODOLOGY.md`).
  - Formal lab verification checklist (`LAB_VALIDATION_CHECKLIST.md`) and automated validation pipeline (`scripts/lab_validate.sh`) prepared for the November 21 lab workstation session.
  - Privacy and security model specification (`PRIVACY_SECURITY_MODEL.md`).
  - Comprehensive statistical quality visualization package (`visualizations/`): Publication-grade Manhattan plots with Bonferroni ($-\log_{10}(\alpha / M_{\text{tested}})$) and conventional ($5 \times 10^{-8}$) thresholds, statistical Q–Q plots with pointwise 95% Beta distribution confidence envelopes, Genomic Inflation Factor ($\lambda_{\text{GC}}$) calculation, top $N=20$ associations export, summary reporting (`statistical_summary.json`), exploratory cross-model comparison, and master CLI (`python -m visualizations.generate_plots`) with SHA-256 figure manifest.
  - Comprehensive visualization guide (`GWAS_VISUALIZATION_GUIDE.md`).
  - Research-grade performance visualization and scaling analysis suite (`visualizations/performance_loader.py`, `visualizations/scaling_analysis.py`, `visualizations/performance_plots.py`, `visualizations/performance_cli.py`): Runtime scaling, GPU kernel scaling, throughput comparison (wall vs kernel), VRAM utilization scaling with scope badges, GPU stage breakdown, host CPU AES-128-GCM throughput, container overhead, cumulative 60-min kernel progress, tabular summaries (`performance_summary.csv`, `performance_summary.json`), and cryptographic figure manifest.
  - Comprehensive performance guide (`PERFORMANCE_VISUALIZATION_GUIDE.md`).
  - Safe duplicate directory cleanup: verified and removed accidental duplicate `visualization/` directory via `rmdir`.
  - Full Python test suite passing 100% (339 passed, 44 skipped across project).
  - Validated baseline 10 MB integration dataset (`datasets/synthetic_10mb/`) and preprocessed staging directory (`datasets/synthetic_10mb_preprocessed/`).
- **Pending Implementation / Lab Validation**:
  - Lab workstation CUDA compilation and GPU validation of `linear_gwas` and `logistic_gwas` on NVIDIA RTX 2000 Ada.
  - Encrypted-to-GPU end-to-end execution on live workstation hardware.
  - Workstation scaling benchmarks across 10 MB, 100 MB, 250 MB, 1 GB tiers.
  - Production GPU association figures and scaling plots generated from real hardware runs.

---

## 3. Hardware Targets & Execution Constraints

### 3.1 Personal Development Laptop
- **OS**: Debian GNU/Linux 13 (trixie), x86_64.
- **GPU**: None (No NVIDIA CUDA hardware).
- **Role**: Code authoring, documentation, Python orchestration, mock validation, and unit testing.
- **Constraint**: Cannot execute compiled CUDA binaries. Python tests run without requiring CUDA or an NVIDIA GPU.

### 3.2 Laboratory Workstation
- **OS**: Ubuntu 24.04 LTS, x86_64.
- **GPU**: NVIDIA RTX 2000 Ada Generation (16 GB GDDR6 with ECC, `sm_89`, compute capability 8.9).
- **CUDA Toolchain**: CUDA Toolkit 13.3 (`nvcc`), GCC 13.x.
- **Host RAM**: ~62 GiB DDR5.
- **Role**: Native CUDA kernel compilation, GPU hardware diagnostics, full benchmark execution, and VRAM scaling tests.
- **Constraints**: Shared workstation; user-space execution only (no sudo/root modifications).

---

## 4. Local Setup Instructions

### 4.1 Python Virtual Environment Setup

Ensure Python 3.11 or newer is installed on your Linux system.

```bash
# Clone or navigate to the project root
cd /home/ankit2327/ankitSD/project

# Run the automated environment setup script
./scripts/setup_env.sh

# Or set up manually:
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 4.2 System Inspection & Doctor Mode

Inspect your host environment, Python libraries, CMake, and CUDA availability:

```bash
# Run the system doctor
python run_all.py doctor
```

### 4.3 Foundation Smoke Test

Run the foundation test suite verifying directory structure, configuration integrity, write permissions, and unit tests:

```bash
# Execute foundation smoke test
python run_all.py smoke
```

### 4.4 Master Pipeline Orchestration (`full` and `status`)

The master orchestrator (`run_all.py`) unifies data verification, CUDA execution, numerical concordance, encrypted containers, benchmarking, and figure generation into a single command:

```bash
# 1. Preflight dry run (validates configuration, paths, and prints execution plan)
python run_all.py full --dry-run

# 2. Production execution on workstation GPU (requires --confirm-gpu-run)
python run_all.py full --confirm-gpu-run --with-plots

# 3. Privacy-preserving workflow with authenticated AES-128-GCM containers
export GWAS_AES_KEY_HEX=$(openssl rand -hex 16)
python run_all.py full --confirm-gpu-run --with-privacy --with-plots

# 4. Benchmarking workflow (strictly gated behind passing numerical concordance)
python run_all.py full --confirm-gpu-run --with-benchmarks --with-plots

# 5. Inspect previous and active run states
python run_all.py status

# 6. Detailed inspection of a specific run
python run_all.py status --run-id <run_id>
```

To run unit tests directly with pytest:

```bash
pytest -v tests/
```

### 4.4 Synthetic Genomic Dataset Generation

Generate synthetic GWAS datasets with raw float32 genotypes in variant-major layout, phenotypes, covariates, and planted causal variants:

```bash
# Generate the 10 MB baseline integration dataset (N=2048, M=1221 variants)
python -m data.gen_dataset --size-mb 10 --samples 2048 --seed 42 --output datasets/synthetic_10mb

# Generate a small custom dataset for smoke testing (e.g. M=50, N=100)
python -m data.gen_dataset --variants 50 --samples 100 --seed 42 --output datasets/test_small --overwrite
```

**Output Files in Dataset Directory**:
- `genotypes.bin`: Raw binary IEEE 754 float32 matrix of shape $(M, N)$, variant-major layout ($4 \cdot (m \cdot N + n)$ byte offset), no `.npy` header.
- `samples.csv`: List of unique sample IDs (`sample_id`).
- `variants.csv`: Variant IDs, chromosomes (1–22), base positions, alleles, and target MAFs.
- `covariates.csv`: Sample IDs and non-genetic covariates (continuous and binary).
- `phenotypes.csv`: Sample IDs, continuous quantitative phenotype ($y = \alpha + C\gamma + G_{\text{causal}}\beta + \epsilon$), and binary case-control label ($P(y=1) = \sigma(\alpha + C\gamma + G_{\text{causal}}\beta)$).
- `causal_variants.csv`: Planted causal SNPs, zero-based variant indices, and continuous/binary effect sizes.
- `dataset_manifest.json`: Full machine-readable parameters, dimensions, byte sizes, and simulation assumptions.

### 4.5 Preprocessing, Quality Control and GPU Data Staging

Validate raw dataset integrity, apply variant-level genomic QC filters (call rate, MAF, MAC, variance, invalid dosages), compute sample QC summaries, impute missing dosages with mean values, and stage dense contiguous binary buffers for GPU GWAS consumption:

```bash
# Preprocess the baseline 10 MB dataset
python -m data.preprocess \
    --input datasets/synthetic_10mb \
    --output datasets/synthetic_10mb_preprocessed \
    --min-maf 0.01 \
    --min-call-rate 0.98 \
    --min-variance 1e-8 \
    --chunk-variants 256 \
    --overwrite
```

**Key Preprocessed Staging Outputs**:
- `selected_variant_indices.npy`: 1D `int64` array of retained variant indices, enabling direct streaming slices from `genotypes.bin` without duplicating large matrices on disk.
- `analysis_covariates.bin`: Raw contiguous float32 matrix of shape $(N, K)$ without intercept column.
- `analysis_phenotype_continuous.bin`: Raw contiguous float32 vector of shape $(N,)$.
- `analysis_phenotype_binary.bin`: Raw contiguous float32 vector of shape $(N,)$ with values in $\{0, 1\}$.
- `variant_qc.csv`: Comprehensive per-variant QC metrics (`call_rate`, `alt_af`, `maf`, `mac`, `variance`, `missing_count`, `passed_qc`, `rejection_reasons`).
- `sample_qc.csv`: Per-sample call rates, missing counts, and heterozygous counts.
- `preprocessing_manifest.json`: Provenance metadata linking staged buffers to source dataset and recording filter statistics.

### 4.6 Statistical Methodology & Reference Validation Harness

The statistical models, numerical contracts, and convergence rules are formalized in `STATISTICAL_SPECIFICATION.md`:
- **Linear GWAS**: Frisch-Waugh-Lovell (FWL) orthogonal projection via GPU QR factorization of the covariate matrix $Z = [\mathbf{1}, C]$, streaming dot-product reductions, exact residual variance, and two-sided Student's $t$ $p$-values.
- **Logistic GWAS**: Autonomous per-SNP Iteratively Reweighted Least Squares (IRLS / Newton-Raphson) with numerically stable sigmoid clamping, softplus Bernoulli log-likelihood, and Cholesky linear solves ($\mathcal{I} = L L^T$) in GPU shared memory without explicit matrix inversion. Standard errors are extracted via triangular forward solves ($L\mathbf{u} = \mathbf{e}_P$).
- **Firth Correction Decision**: Conventional MLE with Wald inference serves as the Phase 1 deliverable baseline; Firth correction is formally cataloged as a planned future enhancement.
- **Reference Validation**: Independent CPU solvers (`fit_linear_ols`, `fit_linear_fwl`, `fit_logistic_glm`, `fit_logistic_irls`) verify numerical correctness across 18 deterministic test fixtures (`tests/test_statistical_reference.py`).

### 4.7 Statistical Quality Visualization (Manhattan, Q–Q & Inflation)

Generate publication-ready genomics figures from regression output CSVs:

```bash
# Generate Manhattan plots, Q-Q plots, summaries, and manifest
python -m visualizations.generate_plots \
    --linear-results results/linear_results.csv \
    --logistic-results results/logistic_results.csv \
    --dataset datasets/synthetic_10mb \
    --output-dir results/figures \
    --tier 10mb \
    --format png

# Inspect figure manifest and cryptographic digests
cat results/figures/figures_manifest.json
```

### 4.8 Performance Visualizations & Scaling Analysis

Generate publication-ready scaling curves, throughput comparisons, VRAM telemetry, and cryptographic charts:

```bash
# Generate full performance suite from benchmark results
python -m visualizations.performance_cli \
    --benchmark-csv results/benchmark_results.csv \
    --crypto-csv results/encryption_benchmark.csv \
    --output-dir results/experiments/performance_figures \
    --compute-progress \
    --format png

# Inspect performance summaries and figures manifest
cat results/experiments/performance_figures/performance_figures_manifest.json
```

---

## 5. CUDA Compilation on the Lab Workstation

On the lab workstation (with CUDA Toolkit 13.3 and NVIDIA RTX 2000 Ada):

```bash
# Navigate to the project root
cd /home/ankit2327/ankitSD/project

# Create a build directory
mkdir -p build
cd build

# Configure with CMake (targets sm_89 by default)
cmake ../cuda -DCMAKE_BUILD_TYPE=Release

# Build diagnostic and smoke test targets
cmake --build . --target device_check
cmake --build . --target staging_smoke

# Execute device diagnostic
./bin/device_check

# Execute GPU staging smoke test
./bin/staging_smoke
```

Alternatively, use the provided helper script:

```bash
./scripts/check_cuda.sh
```

---

## 6. Project Directory Layout

```
/home/ankit2327/ankitSD/project/
├── README.md                 # Project overview, setup guide, and execution instructions
├── requirements.txt          # Production scientific and cryptographic dependencies
├── requirements-dev.txt      # Development dependencies (pytest)
├── run_all.py                # Top-level CLI entry point (doctor, smoke, full)
├── configs/
│   └── default.json          # Declarative parameters for datasets, models, and hardware
├── data/                     # Data generator & QC preprocessing routines
├── cuda/
│   ├── CMakeLists.txt        # CMake build configuration for CUDA binaries (sm_89)
│   ├── device_check.cu       # Minimal CUDA device diagnostic utility
│   ├── staging_smoke.cu      # GPU data staging & parallel reduction diagnostic smoke test
│   ├── test_common_host.cpp  # Host C++ unit test runner for binary I/O & chunk planning
│   ├── test_linear_host.cpp  # Host C++ unit test runner for Linear GWAS special functions
│   ├── test_logistic_host.cpp# Host C++ unit test runner for Logistic GWAS Cholesky/Wald
│   ├── common/
│   │   ├── cuda_utils.cuh    # CUDA/cuSOLVER/cuBLAS error-checking and device macros
│   │   ├── device_buffer.cuh # Typed RAII GPU Device & Pinned Host memory buffers
│   │   ├── gpu_context.cuh   # GPU hardware discovery & context management
│   │   ├── gpu_context.cu    # GPU context implementation
│   │   ├── statistics.cuh    # Device-compatible Student's t, Wald p-value, sigmoid, softplus
│   │   ├── timing.cuh        # CUDA event-based H2D, kernel, and D2H timers
│   │   ├── reductions.cuh    # Warp shuffle (__shfl_down_sync) & block reduction primitives
│   │   ├── binary_io.hpp     # Native C++ binary readers with selective index streaming
│   │   └── chunk_planner.hpp # Memory-aware dynamic GPU chunk planning engine
│   ├── linear_gwas.cuh       # Linear GWAS solver interface and configuration
│   ├── linear_gwas.cu        # FWL covariate-adjusted linear GWAS CUDA solver
│   ├── linear_gwas_main.cu   # CLI driver for Linear GWAS (linear_gwas)
│   ├── logistic_gwas.cuh     # Logistic GWAS solver interface and configuration
│   ├── logistic_gwas.cu      # IRLS Newton-Raphson logistic GWAS CUDA solver
│   └── logistic_gwas_main.cu # CLI driver for Logistic GWAS (logistic_gwas)
├── privacy/                  # AES-128-GCM cryptographic engine & workflow orchestrator
│   ├── crypto_engine.py      # Authenticated encryption/decryption streaming engine
│   ├── container_format.py   # Versioned binary .gwasenc container format specification
│   └── workflow.py           # Multi-file dataset packaging, staging, and audit logging
├── validation/               # Independent CPU statistical reference models & validators
│   ├── __init__.py
│   ├── reference_models.py   # OLS, FWL, GLM, and Cholesky IRLS reference implementations
│   └── gpu_concordance.py    # Independent CPU vs GPU numerical concordance validator
├── benchmarks/               # Reproducible GPU benchmarking & telemetry engine
│   ├── benchmark_runner.py   # CLI runner for warmups, repetitions, and dual throughput
│   ├── metrics.py           # Statistical aggregations and CSV reporting
│   ├── gpu_monitor.py        # Concurrent NVML VRAM and compute utilization telemetry
│   └── crypto_benchmark.py   # Cryptographic throughput benchmarking
├── experiments/              # Four-tier experimental scaling suite
│   ├── four_tier_plan.json   # Machine-readable dimensioning (10MB, 100MB, 250MB, 1GB)
│   ├── run_four_tiers.py     # Sequential tier orchestrator with resume and disk preflight
│   └── validate_tiers.py     # Prerequisite gates, manifest, and result validators
├── visualizations/           # GWAS statistical & performance visualization suite
│   ├── __init__.py
│   ├── load_results.py       # CSV loading, schema normalization, and p-value display floor
│   ├── genomic_inflation.py  # SciPy chi2 inverse survival lambda_GC calculator
│   ├── manhattan.py          # Publication-grade Manhattan plot generator (Agg backend)
│   ├── qq_plot.py            # Q-Q plot generator with 95% Beta confidence envelopes
│   ├── summary.py            # Top N=20 associations and statistical summary JSON exporter
│   ├── generate_plots.py     # Master statistical CLI with SHA-256 figure manifest
│   ├── performance_loader.py # Benchmark CSV/JSON loader, validation & tier partitioner
│   ├── scaling_analysis.py   # Parametric/non-parametric stats & 10MB baseline scaling ratios
│   ├── performance_plots.py  # Runtime, kernel, throughput, VRAM, and crypto plot generators
│   └── performance_cli.py    # Master performance CLI with SHA-256 manifest generation
├── tests/
│   ├── test_foundation.py        # Foundational validation test suite
│   ├── test_dataset_generation.py# Synthetic dataset generator test suite
│   ├── test_quality_control.py   # Genomic QC and imputation test suite
│   ├── test_preprocessing.py     # Integrity validation, staging and streaming test suite
│   ├── test_statistical_reference.py # Statistical reference fixtures (19 scenarios)
│   ├── test_cuda_staging_metadata.py # CUDA staging metadata & chunk planning test suite
│   ├── test_linear_gwas_gpu.py   # Gated Linear GWAS GPU integration suite (15 tests)
│   ├── test_logistic_gwas_gpu.py # Gated Logistic GWAS GPU integration suite (22 tests)
│   ├── test_crypto_engine.py     # AES-128-GCM cryptographic engine test suite (26 tests)
│   ├── test_privacy_workflow.py  # Privacy workflow integration test suite (30 tests)
│   ├── test_benchmark_metrics.py # Benchmark metrics & schema test suite (10 tests)
│   ├── test_benchmark_runner.py  # Benchmark runner integration test suite (13 tests)
│   ├── test_benchmark_gpu.py     # Gated GPU benchmarking suite (7 tests)
│   ├── test_four_tier_experiments.py # Four-tier experiment test suite (36 tests)
│   ├── test_visualization_loading.py # Result loading & schema tests (10 tests)
│   ├── test_genomic_inflation.py # Lambda_GC numerical tests (8 tests)
│   ├── test_manhattan.py         # Manhattan plotting tests (6 tests)
│   ├── test_qq_plot.py           # Q-Q plotting tests (5 tests)
│   ├── test_visualization_cli.py # Master visualization CLI tests (7 tests)
│   ├── test_performance_loader.py# Benchmark ingestion & validation tests (9 tests)
│   ├── test_scaling_analysis.py  # Scaling ratios & statistics tests (6 tests)
│   ├── test_performance_plots.py # Performance plotting tests (8 tests)
│   └── test_performance_cli.py   # Master performance CLI tests (5 tests)
├── scripts/
│   ├── setup_env.sh          # Virtual environment bootstrap script
│   ├── check_cuda.sh         # Toolchain inspection and build script
│   ├── env_info.sh           # Host environment summary script
│   └── lab_validate.sh       # Automated lab workstation validation harness script
├── datasets/                 # Local directory for raw, encrypted, and staged data
├── results/                  # Local directory for output CSVs, logs, and figures
├── ARCHITECTURE.md           # System architecture, data contracts & design specifications
├── SOURCE_MAPPING.md         # Upstream source mapping to Gyosa and SOTERIA
├── IMPLEMENTATION_PLAN.md    # 9-Phase, 18-Stage execution plan
├── PROGRESS.md               # Milestone tracking & active status tracker
├── STATISTICAL_SPECIFICATION.md # Mathematical derivations, algorithms & numerical contracts
├── LAB_VALIDATION_CHECKLIST.md  # Comprehensive lab workstation execution protocol
├── PRIVACY_SECURITY_MODEL.md # Threat models, nonce bounds & confidentiality boundaries
├── BENCHMARK_METHODOLOGY.md  # Benchmark timing domains & measurement methodology
├── FOUR_TIER_EXPERIMENT_PLAN.md # 4-tier workload dimensions, gates & storage budget
├── GWAS_VISUALIZATION_GUIDE.md # Visualization guide, plot parameters & statistical interpretation
├── PERFORMANCE_VISUALIZATION_GUIDE.md # Benchmark telemetry, scaling analysis & performance guide
└── RESULTS_SUMMARY.md        # Empirical results tracking template (unpopulated)
```

---

## 7. Explicit Privacy & Security Boundaries

> [!IMPORTANT]
> **Scientific Disclosure & Non-Claims**:
> - This prototype is **privacy-aware GPU-based GWAS using conventional CUDA execution**.
> - Data confidentiality at rest and in transit is guaranteed using **AES-128-GCM** authenticated encryption with unique 96-bit nonces.
> - The prototype **does not** provide hardware-backed confidential execution, Intel SGX enclaves, or cryptographic emulation of a TEE.
> - Commodity GPUs (including NVIDIA RTX 2000 Ada) do not possess hardware memory encryption or remote attestation capabilities (which exist only on server-grade platforms such as NVIDIA H100/H200). Data is decrypted into standard GPU device memory for processing.

---

## 8. Development Roadmap

| Phase | Focus | Status |
| :--- | :--- | :---: |
| **Phase 1: Architecture & Source Mapping** | Upstream audit & architectural design | **COMPLETED** |
| **Phase 2: Environment & Data Foundations** | Toolchain setup, synthetic dataset generator, QC pipeline | **COMPLETED** |
| **Phase 3: Statistical Design** | Formalization of FWL linear and IRLS logistic models | **COMPLETED** |
| **Phase 4: CUDA Linear GWAS** | Common GPU primitives and covariate-adjusted linear GWAS | **CODE COMPLETE (GPU Validation Pending)** |
| **Phase 5: CUDA Logistic GWAS** | Per-SNP IRLS/Newton-Raphson logistic kernel and numerical stability | **CODE COMPLETE (GPU Validation Pending)** |
| **Phase 6: Privacy Workflow** | Standalone AES-128-GCM engine and encrypted staging | **COMPLETED** |
| **Phase 7: Benchmarking Engine** | Workstation scaling suite across 10 MB, 100 MB, 250 MB, 1 GB tiers | **CODE COMPLETE (GPU Execution Pending)** |
| **Phase 8: Visualization** | Manhattan plots, Q-Q plots, and scaling curves | **COMPLETED (Real GPU Figures Pending Workstation Execution)** |
| **Phase 9: End-to-End Integration** | Master runner (`run_all.py`), error recovery, and final audit | **ALL 18 STAGES COMPLETED (Host) / GPU Execution Pending Lab Workstation** |
