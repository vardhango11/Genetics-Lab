# System Architecture: Privacy-Aware GPU-Based GWAS Using Conventional CUDA Execution

## 1. Executive Summary & Project Purpose

### 1.1 Project Title
**GPU-Based Confidential Computing for Privacy-Preserving, Distributed Genome-Wide Association Studies**

### 1.2 Target Deliverable
A privacy-aware, high-performance CUDA Genome-Wide Association Studies (GWAS) research prototype developed for the B.Tech Final-Year Phase 1 Review.

### 1.3 Core Scientific & Engineering Motivation
Genome-Wide Association Studies (GWAS) analyze millions of single-nucleotide polymorphisms (SNPs) across tens or hundreds of thousands of individuals to identify genetic variants statistically associated with phenotypic traits and disease risk. Modern genomics presents two acute computational challenges:
1. **Computational Scale**: Testing millions of variants with rigorous statistical models (especially iterative generalized linear models for binary disease endpoints) demands massive parallel computing throughput.
2. **Confidentiality & Privacy**: Genomic sequences and medical phenotypes represent highly identifying, legally protected personal data. Secure, distributed analysis across non-trusted environments requires cryptographically protected data-at-rest and in-transit, alongside robust computational isolation during statistical analysis.

Upstream research prototypes such as **Gyosa** and **SOTERIA** demonstrated the viability of privacy-preserving genomics using Intel SGX CPU secure enclaves and Spark-distributed aggregations. However, Intel SGX enclaves suffer from severe CPU memory limitations (Enclave Page Cache paging bottlenecks) and lack the massive throughput required for large-scale association testing. Conversely, modern GPUs (such as the NVIDIA RTX 2000 Ada Generation with 16 GB VRAM) provide thousands of parallel cores and high memory bandwidth, but lack native hardware enclave guarantees in commodity tiers.

This architecture bridges that gap for the Phase 1 deliverable by establishing:
- A mathematically rigorous, GPU-accelerated per-SNP association engine for both **Linear GWAS** (continuous traits) and **Logistic GWAS** (case-control binary traits) with full covariate adjustment.
- An authenticated encryption layer (**AES-128-GCM**) ensuring cryptographic confidentiality at rest and in transit.
- A decoupled, GPU memory-aware streaming execution model supporting workload tiers from 10 MB to 1 GB without out-of-memory (OOM) failures.
- A transparent experimental protocol describing this prototype as privacy-aware GPU-based GWAS using conventional CUDA execution, strictly avoiding unsupported claims of hardware-backed confidential execution or cryptographic emulation of a TEE.

---

## 2. High-Level Architecture & End-to-End Control/Data Flow

### 2.1 System Architecture Overview

The system is decoupled into two primary operational domains:
1. **Host Orchestration & Cryptographic Plane (Python 3.11+)**: Oversees dataset synthesis, quality control (QC), authenticated encryption/decryption, job configuration, CUDA binary invocation, statistical validation, and result summarization.
2. **GPU Statistical Acceleration Engine (C++17 / CUDA Toolkit 13.3)**: High-performance compiled binaries executing per-SNP parallelized linear and logistic regression models directly on the NVIDIA GPU.

```mermaid
flowchart TD
    subgraph Host_Orchestration [Host Orchestration & Cryptographic Plane (Python)]
        DSG[Dataset Generator<br/>gen_dataset.py] -->|Synthetic Genotypes,<br/>Phenotypes, Covariates| RAW_DATA[(Raw Unencrypted Data<br/>datasets/synthetic/)]
        RAW_DATA --> CRYPT_ENC[AES-128-GCM Encryptor<br/>privacy/crypto_engine.py]
        CRYPT_ENC -->|Ciphertext + Nonce + Tag| ENC_DATA[(Encrypted Dataset<br/>datasets/encrypted/)]
        
        ENC_DATA --> CRYPT_DEC[AES-128-GCM Decryptor<br/>privacy/crypto_engine.py]
        CRYPT_DEC --> PRE_QC[Preprocessing & QC Filter<br/>data/preprocess.py]
        PRE_QC -->|Filtered Binary Matrix + JSON| STAGED[(Staged Binary Interchange<br/>datasets/staged/)]
        
        EXP_CFG[Experiment Config<br/>configs/*.json] --> COORD[Execution Coordinator<br/>benchmarks/orchestrator.py]
    end

    subgraph CUDA_Engine [GPU Statistical Acceleration Engine (C++/CUDA sm_89)]
        COORD -->|CLI Arguments & File Paths| BIN_INVOKE{Executable Dispatcher}
        STAGED -->|Memory-Mapped / Read| BIN_INVOKE
        
        BIN_INVOKE -->|Mode: Linear| LIN_BIN[cuda/linear_gwas]
        BIN_INVOKE -->|Mode: Logistic| LOG_BIN[cuda/logistic_gwas]
        
        subgraph GPU_Linear_Pipeline [Linear GWAS Execution]
            LIN_BIN --> GPU_ALLOC_L[GPU Memory Manager & VRAM Chunking]
            GPU_ALLOC_L --> QR_COV[Covariate Projection / QR Residualization]
            QR_COV --> KERNEL_LIN[Per-SNP OLS Kernel<br/>grid: variants, block: threads]
            KERNEL_LIN --> STAT_LIN[SE, t-stat, p-value Reduction]
        end
        
        subgraph GPU_Logistic_Pipeline [Logistic GWAS Execution]
            LOG_BIN --> GPU_ALLOC_LG[GPU Memory Manager & VRAM Chunking]
            GPU_ALLOC_LG --> KERNEL_LOG[Per-SNP IRLS / Newton-Raphson Kernel<br/>Iterative Gradient & Hessian]
            KERNEL_LOG --> CONV_CHECK{Convergence Check<br/>tol < eps or iter >= 25}
            CONV_CHECK -->|Iterate| KERNEL_LOG
            CONV_CHECK -->|Done| STAT_LOG[Wald SE, z-stat, Wald p-value, OR]
        end
        
        STAT_LIN --> DUMP_RES[Binary/CSV Result Exporter]
        STAT_LOG --> DUMP_RES
    end

    subgraph Post_Processing [Validation & Visualization Plane (Python)]
        DUMP_RES --> RES_OUT[(GWAS Results<br/>results/*.csv)]
        RES_OUT --> VAL_ENG[Independent Validator<br/>validation/validator.py<br/>statsmodels / SciPy]
        RES_OUT --> BENCH_LOG[Benchmark Engine<br/>benchmarks/timing.py]
        RES_OUT --> VIZ_ENG[Visualization Generator<br/>visualizations/generate_plots.py & performance_cli.py]
        
        VAL_ENG --> METRICS_OUT[(Validation Metrics<br/>results/metrics.json)]
        BENCH_LOG --> BENCH_OUT[(Benchmark Summaries<br/>results/benchmarks.csv)]
        VIZ_ENG --> PLOTS_OUT[(Manhattan & QQ Plots<br/>results/figures/)]
    end
```

---

## 3. Dual-Environment & Hardware Constraints

The project spans two physical computing environments with distinct roles and constraints:

### 3.1 Personal Laptop Environment
- **Operating System**: Debian GNU/Linux 13 (Trixie).
- **GPU**: None (No NVIDIA CUDA hardware).
- **CPU / Memory**: Standard multi-core laptop CPU, 16 GiB Host RAM.
- **Assigned Responsibilities**:
  - Implementation of Python orchestration scripts, test runners, and configuration definitions.
  - Development and syntax-checking of C++/CUDA source files (compilation dry-runs using host compiler or mock stubs).
  - Small-scale functional testing of the dataset generator and AES-GCM encryption modules.
  - Execution of statistical reference validation code (`statsmodels`, `scipy`) on tiny synthetic mock data.
  - Documentation and architectural modeling.
- **Constraints**: Cannot execute compiled CUDA binaries. Must not simulate GPU results using CPU fallbacks in a way that confounds benchmarking.

### 3.2 Lab Workstation Environment
- **Operating System**: Ubuntu 24.04 LTS (x86_64).
- **GPU Hardware**: NVIDIA RTX 2000 Ada Generation.
  - **Architecture**: Ada Lovelace (Compute Capability `sm_89`).
  - **VRAM**: 16 GB GDDR6 with ECC.
  - **Memory Bus / Bandwidth**: 128-bit / ~224 GB/s.
  - **CUDA Cores**: 4,352 cores; 136 Fourth-Generation Tensor Cores.
- **Host System**:
  - **CPU**: High-performance multi-threaded x86_64 host processor.
  - **System RAM**: ~62 GiB DDR5.
  - **Software Environment**: CUDA Toolkit 13.3 (`nvcc`), GCC 13.x C++17, Python 3.11+.
  - **Storage**: Shared workstation filesystem with limited user disk quotas.
- **Constraints & Rules**:
  - No `sudo` / root modifications to global system libraries.
  - No interference with concurrent lab workloads.
  - Storage footprint must remain bounded: synthetic datasets must be generated, staged, processed, and cleaned up without unbounded disk growth.
  - VRAM allocation must be strictly bounded to prevent out-of-memory (OOM) faults when scaling to 1 GB workload matrices.

---

## 4. Execution Boundary & Architectural Principles

### 4.1 Strict Separation of Concerns
1. **The Python/Host Domain is an Orchestrator, Not a Solver**:
   Python is responsible for file I/O, dataset synthesis, QC masking, AES-GCM encryption/decryption, process launching, and generating figures. Python **never** performs the actual GWAS statistical regressions during benchmark runs.
2. **The C++/CUDA Engine is the Sole GWAS Computational Engine**:
   All linear OLS solutions, residualizations, matrix-vector products, logistic iterations (Newton-Raphson / IRLS), covariance inversions, standard errors, and p-value evaluations execute exclusively within compiled CUDA kernels on the NVIDIA GPU.
3. **Validation CPU Code is for Verification Only**:
   CPU implementations using Python (`statsmodels.regression.linear_model.OLS` and `statsmodels.discrete.discrete_model.Logit`) are executed strictly on small sample subsets (e.g., 500 samples $\times$ 100 SNPs) to assert numerical concordance ($\beta, SE, p$). They are not an alternate GWAS processing backend.
4. **No PyTorch Dependency**:
   PyTorch or libtorch will not be introduced. PyTorch introduces multi-gigabyte library overhead, opaque memory caching, and hidden CPU/GPU synchronization barriers that obscure bare-metal CUDA memory profiling and B.Tech research evaluation. All CUDA kernels are native C++ / CUDA runtime (`cudaMalloc`, `cudaMemcpy`, custom grid-stride loops, warp reductions).

---

## 5. Module Architecture & Directory Layout

The repository is structured into modular components:

```
/home/ankit2327/ankitSD/project/
├── ARCHITECTURE.md                 # System architecture, data contracts & design specifications
├── SOURCE_MAPPING.md               # Upstream source mapping to Gyosa and SOTERIA
├── IMPLEMENTATION_PLAN.md          # 9-Phase, 18-Stage execution plan
├── PROGRESS.md                     # Milestone tracking, active stage status & decisions
├── RESULTS_SUMMARY.md              # Empirical results template (unpopulated)
├── configs/                        # JSON configurations for datasets, benchmarks & models
├── data/                           # Dataset generator & preprocessing / QC routines
├── cuda/                           # Native C++/CUDA source files
│   ├── common/                     # CUDA memory helpers, error macros, reductions, statistics
│   ├── linear_gwas.cu              # Covariate-adjusted linear GWAS solver
│   ├── linear_gwas.cuh             # Linear GWAS solver interface
│   ├── linear_gwas_main.cu         # Production CLI driver for linear GWAS
│   └── logistic_gwas.cu            # Covariate-adjusted logistic GWAS engine
├── privacy/                        # AES-128-GCM authenticated encryption engine
├── validation/                     # CPU-based numerical reference checks (statsmodels)
├── benchmarks/                     # End-to-end timing, VRAM profiling & benchmark runner
├── visualizations/                 # Manhattan plots, Q-Q plots & performance scaling charts
├── tests/                          # Unit and integration test suites
├── datasets/                       # Local synthetic datasets (raw, encrypted, staged)
├── results/                        # Output CSV records, metrics & generated figures
└── run_all.py                      # Top-level pipeline orchestrator
```

### 5.1 Module Descriptions & Contracts

| Module Directory | Primary Responsibility | Primary Inputs | Primary Outputs | Key Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| `configs/` | Declarative experiment definitions (workload dimensions, MAF thresholds, convergence criteria). | Human/CLI specifications. | Parsed JSON configuration objects. | Python `json`, `jsonschema`. |
| `data/` | Synthetic genotype/phenotype generation with planted signals; basic QC filtering. | Seed, $N, M, K$, causal variants, heritability $h^2$. | Uncompressed/staged binary matrices and variant manifests. | Python `numpy`. |
| `privacy/` | AES-128-GCM authenticated encryption and decryption of dataset binaries. | Raw staged `.bin` files, cryptographic key. | Authenticated `.gwasenc` containers (header + ciphertext chunks + nonces + tags). | `cryptography` (Python). |
| `cuda/common/` | Reusable CUDA headers (CUDA error handling, memory managers, warp primitives, math constants). | C++ source includes. | Shared compiled device helper code. | CUDA Toolkit 13.3 (`cuda_runtime.h`). |
| `cuda/linear_gwas.cu` | Standalone CUDA executable for covariate-adjusted linear GWAS. | Staged binary files (`genotypes.bin`, `pheno.bin`, `cov.bin`). | Per-SNP association results (`results_linear.csv` or `.bin`). | CUDA Toolkit 13.3, `cublas` (optional) / native kernels. |
| `cuda/logistic_gwas.cu` | Standalone CUDA executable for covariate-adjusted logistic GWAS. | Staged binary files (`genotypes.bin`, `pheno_bin.bin`, `cov.bin`). | Per-SNP logistic results (`results_logistic.csv` or `.bin`). | CUDA Toolkit 13.3, native kernels. |
| `validation/` | Verification of CUDA results against `statsmodels` OLS and Logit models on subsets. | Staged binary data, CUDA CSV results. | Accuracy report (`metrics.json`), error residuals. | `numpy`, `scipy`, `statsmodels`. |
| `benchmarks/` | Workload execution harness, wall-clock timing, GPU VRAM profiling. | Workload tier definitions, executable binaries. | Benchmark logs, timing CSVs (`benchmarks.csv`). | Python `subprocess`, `time`, `pynvml` / `nvidia-smi`. |
| `visualizations/` | Publication-ready visual artifacts (Manhattan, Q-Q, scaling curves). | Association result CSVs, benchmark logs. | High-resolution PNG/SVG figures (`results/figures/`). | `matplotlib`. |
| `tests/` | Unit testing of crypto round-trips, binary data contracts, and CUDA invocation. | Test configurations and small synthetic inputs. | Test assertions and exit status codes. | `pytest`. |
| `run_all.py` | Unified application master CLI (`doctor`, `smoke`, `full`, `status`) with stage checkpointing and resume. | Dataset paths, configuration JSON, execution flags. | Execution runs (`results/runs/<run_id>/`), state logs, artifact manifests. | Python `subprocess`, `argparse`, `json`. |

### 5.2 Master Orchestration & Checkpoint Architecture

The unified CLI entry point (`run_all.py`) coordinates execution across 13 distinct stages:
1. `ENVIRONMENT_CHECK`: Toolchain, host Python, GPU detection.
2. `DATASET_VERIFICATION`: Manifest, dimensions, and binary file integrity.
3. `PREPROCESSING_QC`: Covariates, phenotypes, and retained variant indices.
4. `CUDA_TOOLCHAIN`: NVCC and sm_89 compiler targets.
5. `CUDA_DIAGNOSTICS`: Diagnostics (`device_check`, `staging_smoke`).
6. `LINEAR_GWAS`: Native CUDA FWL linear scan.
7. `LOGISTIC_GWAS`: Native CUDA IRLS Newton-Raphson logistic scan.
8. `NUMERICAL_CONCORDANCE`: Mandatory correctness gate vs. `statsmodels` CPU reference.
9. `PRIVACY_WORKFLOW`: Authenticated encrypted package workflow via `privacy.workflow`.
10. `BENCHMARKS`: Warmup and repetition measurements with VRAM telemetry.
11. `STATISTICAL_PLOTS`: Manhattan and Q-Q plots with Beta confidence envelopes.
12. `PERFORMANCE_PLOTS`: Scaling charts and speedup comparisons.
13. `FINAL_SUMMARY`: Machine-readable `artifacts_manifest.json` and summaries.

State persistence is maintained per run in `results/runs/<run_id>/run_state.json` with atomic writes (`.tmp` committed via `os.replace`). Stage resumption (`--resume`) verifies disk artifact integrity prior to reusing completed stages. Independent numerical concordance gates downstream benchmarking and publication figure generation.

---

## 6. Data Contract & Binary Interchange Specification

To eliminate the multi-gigabyte memory overhead and runtime complexity of framework bindings, Python and CUDA communicate via a high-performance, compact, zero-overhead **flat binary interchange format** accompanied by a lightweight JSON schema manifest.

### 6.1 Genotype Matrix Layout & Memory Alignment

- **Logical Matrix Dimensions**:
  - $M$: Number of genetic variants (SNPs), $m \in \{0, \dots, M-1\}$.
  - $N$: Number of biological samples (individuals), $n \in \{0, \dots, N-1\}$.
  - $K$: Number of non-genetic covariates (e.g., age, sex, principal components $PC_1 \dots PC_K$), excluding the intercept.
- **Physical Layout**: **SNP-Major (Variant-Major)** Order.
  - In SNP-major layout, all $N$ sample values for variant $m$ are stored contiguously in memory:
    $$\text{Offset}(m, n) = m \times N + n$$
  - *Engineering Justification*: GWAS regressions are performed independently per variant across all $N$ individuals. Storing the sample vector $\mathbf{g}_m \in \mathbb{R}^N$ contiguously ensures that when a CUDA block loads genotype values for variant $m$, GPU memory requests are perfectly coalesced across consecutive threads within warps, maximizing effective memory bandwidth on the RTX 2000 Ada (128-bit memory bus).
- **Numeric Precision**:
  - Genotype dosages: `float32` (IEEE 754 single-precision float, 4 bytes per dosage: values in $[0.0, 2.0]$ representing minor allele dosage).
  - Phenotypes: `float32` (continuous values for Linear; $0.0$ or $1.0$ for Logistic).
  - Covariates: `float32` matrix of shape $N \times K$ stored in Column-Major or Row-Major order (with an implicit or explicit column of $1.0$ for intercept).
- **Logical Workload Sizing**:
  - 10 MB Tier: $N = 2,500$ samples, $M = 1,000$ SNPs $\rightarrow 2,500 \times 1,000 \times 4 \text{ bytes} = 10,000,000 \text{ B} \approx 9.54 \text{ MiB}$.
  - 100 MB Tier: $N = 10,000$ samples, $M = 2,500$ SNPs $\rightarrow 10,000 \times 2,500 \times 4 \text{ bytes} = 100,000,000 \text{ B} \approx 95.37 \text{ MiB}$.
  - 250 MB Tier: $N = 25,000$ samples, $M = 2,500$ SNPs $\rightarrow 25,000 \times 2,500 \times 4 \text{ bytes} = 250,000,000 \text{ B} \approx 238.42 \text{ MiB}$.
  - 1 GB Tier: $N = 50,000$ samples, $M = 5,000$ SNPs $\rightarrow 50,000 \times 5,000 \times 4 \text{ bytes} = 1,000,000,000 \text{ B} \approx 953.67 \text{ MiB}$.

### 6.2 Missing Values & Invalid Variant Representation
- **Missing Genotypes**: Encoded as IEEE 754 `NaN` (or $-9.0$). During Phase 1 preprocessing, variants with missingness above the threshold are filtered; variants with minor missingness are mean-imputed during the QC stage, producing a dense matrix for GPU computation.
- **Constant / Zero-Variance Variants**: Variants where Minor Allele Frequency ($MAF = 0$) or $\text{Var}(\mathbf{g}_m) < 10^{-7}$ are flagged. The CUDA kernel evaluates the variance directly or receives a pre-QC mask, assigning an explicit non-zero error status code (`STATUS_CONSTANT_GENOTYPE`) and emitting `NaN` for coefficients rather than producing divide-by-zero errors.

### 6.3 Manifest Descriptor (`dataset_manifest.json`)
Accompanying every staged binary dataset is a metadata file:
```json
{
  "dataset_id": "synthetic_w100mb",
  "num_samples": 10000,
  "num_variants": 2500,
  "num_covariates": 3,
  "files": {
    "genotypes_bin": "genotypes.bin",
    "phenotypes_continuous_bin": "pheno_cont.bin",
    "phenotypes_binary_bin": "pheno_bin.bin",
    "covariates_bin": "covariates.bin",
    "variants_tsv": "variants.tsv"
  },
  "data_types": {
    "genotypes": "float32",
    "phenotypes": "float32",
    "covariates": "float32"
  },
  "layout": "SNP_MAJOR",
  "aes_gcm_encrypted": false
}
```

---

## 7. Statistical Models & GPU Computational Algorithms

### 7.1 Covariate-Adjusted Linear GWAS Model

#### 7.1.1 Formulation
For each variant $m \in \{1, \dots, M\}$ across $N$ individuals:
$$\mathbf{y} = \alpha \mathbf{1} + \mathbf{X}_c \boldsymbol{\gamma} + \mathbf{g}_m \beta_m + \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_N)$$
Where:
- $\mathbf{y} \in \mathbb{R}^N$: Continuous phenotype vector.
- $\mathbf{1} \in \mathbb{R}^N$: Intercept vector of ones.
- $\mathbf{X}_c \in \mathbb{R}^{N \times K}$: Matrix of $K$ non-genetic covariates.
- $\mathbf{g}_m \in \mathbb{R}^N$: Genotype dosage vector for variant $m$.
- $\alpha \in \mathbb{R}$: Intercept coefficient.
- $\boldsymbol{\gamma} \in \mathbb{R}^K$: Vector of covariate coefficients.
- $\beta_m \in \mathbb{R}$: Additive SNP effect size.
- $\boldsymbol{\epsilon} \in \mathbb{R}^N$: Residual error vector.

#### 7.1.2 Numerical Approach: Frisch-Waugh-Lovell (FWL) Residualization
Explicitly computing $([\mathbf{1}, \mathbf{X}_c, \mathbf{g}_m]^T [\mathbf{1}, \mathbf{X}_c, \mathbf{g}_m])^{-1}$ for every one of the $M$ variants requires $M$ inversions of a $(K+2) \times (K+2)$ matrix, which is computationally redundant and numerically vulnerable.

Instead, we exploit the **Frisch-Waugh-Lovell (FWL) Theorem**:
1. Construct the combined covariate matrix $\mathbf{Z} = [\mathbf{1}, \mathbf{X}_c] \in \mathbb{R}^{N \times (K+1)}$.
2. Compute the QR decomposition of $\mathbf{Z}$:
   $$\mathbf{Z} = \mathbf{Q} \mathbf{R}$$
   Where $\mathbf{Q} \in \mathbb{R}^{N \times (K+1)}$ has orthonormal columns ($\mathbf{Q}^T \mathbf{Q} = \mathbf{I}_{K+1}$) and $\mathbf{R} \in \mathbb{R}^{(K+1) \times (K+1)}$ is upper triangular.
3. The orthogonal projection matrix annihilating the covariate subspace is:
   $$\mathbf{P}_{\mathbf{Z}}^\perp = \mathbf{I}_N - \mathbf{Z}(\mathbf{Z}^T \mathbf{Z})^{-1}\mathbf{Z}^T = \mathbf{I}_N - \mathbf{Q}\mathbf{Q}^T$$
4. **One-Time Precomputation**:
   Compute the residualized phenotype vector once:
   $$\tilde{\mathbf{y}} = \mathbf{P}_{\mathbf{Z}}^\perp \mathbf{y} = \mathbf{y} - \mathbf{Q}(\mathbf{Q}^T \mathbf{y})$$
5. **Per-SNP GPU Streaming Kernel**:
   For each variant $\mathbf{g}_m$ loaded onto the GPU:
   - Compute residualized genotype:
     $$\tilde{\mathbf{g}}_m = \mathbf{P}_{\mathbf{Z}}^\perp \mathbf{g}_m = \mathbf{g}_m - \mathbf{Q}(\mathbf{Q}^T \mathbf{g}_m)$$
   - Compute dot products via parallel reduction across $N$ samples:
     $$S_{gg} = \tilde{\mathbf{g}}_m^T \tilde{\mathbf{g}}_m = \sum_{n=1}^N \tilde{g}_{m,n}^2$$
     $$S_{gy} = \tilde{\mathbf{g}}_m^T \tilde{\mathbf{y}} = \sum_{n=1}^N \tilde{g}_{m,n} \tilde{y}_n$$
   - Check numerical validity: if $S_{gg} < 10^{-7}$, variant is constant $\rightarrow$ emit `STATUS_CONSTANT_GENOTYPE`.
   - Effect size estimate:
     $$\hat{\beta}_m = \frac{S_{gy}}{S_{gg}}$$
   - Residual sum of squares:
     $$RSS_m = \sum_{n=1}^N (\tilde{y}_n - \tilde{g}_{m,n} \hat{\beta}_m)^2 = \tilde{\mathbf{y}}^T \tilde{\mathbf{y}} - \frac{S_{gy}^2}{S_{gg}}$$
   - Degrees of freedom: $df = N - (K + 1) - 1 = N - K - 2$.
   - Unbiased residual variance:
     $$\hat{\sigma}_m^2 = \frac{RSS_m}{df}$$
   - Standard error:
     $$SE(\hat{\beta}_m) = \sqrt{\frac{\hat{\sigma}_m^2}{S_{gg}}}$$
   - Test statistic (Student's $t$ / Wald $z$ for large $N$):
     $$t_m = \frac{\hat{\beta}_m}{SE(\hat{\beta}_m)}$$
   - Two-sided p-value:
     $$p_m = 2 \left(1 - \Phi(|t_m|)\right) \quad \text{or} \quad 2 \cdot I_{x}(df/2, 1/2) \text{ (regularized incomplete beta)}$$

---

### 7.2 Covariate-Adjusted Logistic GWAS Model

#### 7.2.1 Formulation
For binary case-control phenotype $y_n \in \{0, 1\}$:
$$P(y_n = 1 \mid \mathbf{x}_n, g_{m,n}) = \pi_{m,n} = \sigma\left(\alpha + \mathbf{x}_{c,n}^T \boldsymbol{\gamma} + g_{m,n} \beta_m\right) = \frac{1}{1 + e^{-(\alpha + \mathbf{x}_{c,n}^T \boldsymbol{\gamma} + g_{m,n} \beta_m)}}$$
Let $\boldsymbol{\theta}_m = [\alpha, \boldsymbol{\gamma}^T, \beta_m]^T \in \mathbb{R}^{K+2}$ be the parameter vector, and design row vector $\mathbf{u}_{m,n} = [1, \mathbf{x}_{c,n}^T, g_{m,n}] \in \mathbb{R}^{K+2}$.

#### 7.2.2 GPU Numerical Optimization: Iteratively Reweighted Least Squares (IRLS)
To fit $\boldsymbol{\theta}_m$ per-SNP on the GPU, we implement an Iteratively Reweighted Least Squares (Newton-Raphson) kernel:
1. **Log-Likelihood**:
   $$\ell(\boldsymbol{\theta}_m) = \sum_{n=1}^N \left[ y_n \ln \pi_{m,n} + (1 - y_n) \ln(1 - \pi_{m,n}) \right]$$
2. **Gradient Vector** $\mathbf{s}(\boldsymbol{\theta}_m) \in \mathbb{R}^{K+2}$:
   $$\mathbf{s}(\boldsymbol{\theta}_m) = \sum_{n=1}^N (y_n - \pi_{m,n}) \mathbf{u}_{m,n}^T$$
3. **Hessian / Fisher Information Matrix** $\mathcal{I}(\boldsymbol{\theta}_m) \in \mathbb{R}^{(K+2) \times (K+2)}$:
   $$\mathcal{I}(\boldsymbol{\theta}_m) = \sum_{n=1}^N w_{m,n} \mathbf{u}_{m,n}^T \mathbf{u}_{m,n}, \quad w_{m,n} = \pi_{m,n}(1 - \pi_{m,n})$$
4. **Parameter Update**:
   $$\boldsymbol{\theta}_m^{(t+1)} = \boldsymbol{\theta}_m^{(t)} + \Delta \boldsymbol{\theta}_m^{(t)}, \quad \text{where } \mathcal{I}(\boldsymbol{\theta}_m^{(t)}) \Delta \boldsymbol{\theta}_m^{(t)} = \mathbf{s}(\boldsymbol{\theta}_m^{(t)})$$
   *Implementation Note*: For small $K$ (e.g. $K = 3 \implies \text{dim} = 5$), the symmetric positive-definite $(K+2) \times (K+2)$ Fisher linear system is solved directly using Cholesky decomposition ($\mathbf{L} \mathbf{L}^T$) and forward/back-substitution inside GPU thread registers / shared memory, rather than explicitly calculating the matrix inverse.
5. **Numerical Safeguards**:
   - Sigmoid evaluation clamped to prevent floating-point underflow/overflow: $\eta = \mathbf{u}_{m,n} \boldsymbol{\theta}_m \in [-30.0, 30.0]$. (Note: probability clipping is not a complete solution to logistic regression separation; explicit failure and convergence detection are required).
   - Working weights floored: $w_{m,n} = \max(\pi_{m,n}(1 - \pi_{m,n}), 10^{-7})$.
   - Complete Separation / Quasi-Complete Separation detection: Explicit detection via monitoring parameter divergence ($|\hat{\beta}_m| > 15.0$), degenerate Fisher information matrices, or near-zero gradients accompanied by non-decreasing loss; on detection, the kernel terminates immediately with `STATUS_SEPARATION`.
6. **Convergence Criteria**:
   $$\|\boldsymbol{\theta}_m^{(t+1)} - \boldsymbol{\theta}_m^{(t)}\|_\infty < \epsilon_{\text{tol}} \quad (\text{default } 10^{-5}) \quad \text{within } T_{\text{max}} = 25 \text{ iterations}$$
   If $t = T_{\text{max}}$ without meeting tolerance, mark `STATUS_NON_CONVERGENCE`.
7. **Statistical Inference**:
   - Effect size: $\hat{\beta}_m = \theta_{m, K+2}$.
   - Covariance matrix: Derived via Cholesky solve $\mathcal{I}(\hat{\boldsymbol{\theta}}_m) \mathbf{V} = \mathbf{I}$, obtaining standard error from the diagonal without raw explicit inversion.
   - Standard Error: $SE(\hat{\beta}_m) = \sqrt{\left[\text{Cov}(\hat{\boldsymbol{\theta}}_m)\right]_{K+2, K+2}}$.
   - Wald $z$-statistic: $z_m = \hat{\beta}_m / SE(\hat{\beta}_m)$.
   - Wald two-sided p-value: $p_m = 2\left(1 - \Phi(|z_m|)\right)$.
   - Odds Ratio: $OR_m = \exp(\hat{\beta}_m)$.

#### 7.2.3 Source-Fidelity Limitation: Firth-Corrected Logistic Regression
- *Upstream Reference*: Gyosa's supplementary research material describes an approximate Firth correction methodology to handle small counts and complete separation in SGX. However, its complete source-level implementation has not yet been verified in the inspected Scala codebase (`performNewtonRaphsonInEnclave`).
- *Phase 1 Architectural Decision*: Ordinary maximum-likelihood estimation (MLE) via Newton-Raphson is the Phase 1 baseline. Firth penalized likelihood adds substantial tensor derivatives into the Fisher information calculation. **In Stage 06, this decision was formally resolved: the Phase 1 deliverable implements conventional Maximum Likelihood Estimation (MLE) with Wald inference; Firth correction is formally cataloged as a documented planned future enhancement.** Results must not be described as Firth-corrected.

---

## 8. Statistical Result Schema Contract

Both Linear and Logistic CUDA binaries output results in a strict, consistent format, either emitted as an aligned CSV or written to a dense binary record stream.

### 8.1 Common Per-SNP Result Schema

| Field Name | Type | Description | Mandatory / Optional |
| :--- | :--- | :--- | :--- |
| `variant_id` | String / int64 | Unique identifier for the genetic variant (e.g. `rs12345` or index). | Mandatory |
| `chromosome` | uint8 / string | Chromosome identifier (1–22, X, Y). | Mandatory |
| `position` | uint32 | Base-pair coordinate on the chromosome. | Mandatory |
| `sample_count` | uint32 | Number of valid, non-missing samples evaluated ($N$). | Mandatory |
| `effect_beta` | float32 | Estimated regression slope ($\hat{\beta}_m$). `NaN` if status $\neq 0$. | Mandatory |
| `standard_error` | float32 | Standard error of the effect estimate ($SE(\hat{\beta}_m)$). `NaN` if status $\neq 0$. | Mandatory |
| `statistic` | float32 | Test statistic ($t_m$ for linear, $z_m$ for logistic). `NaN` if status $\neq 0$. | Mandatory |
| `p_value` | float64 | Two-sided association p-value. `NaN` if status $\neq 0$. | Mandatory |
| `status` | int32 | Status / error code ($0 = \text{SUCCESS}$; non-zero indicates specific failure). | Mandatory |

### 8.2 Logistic-Specific Additional Fields

| Field Name | Type | Description | Mandatory / Optional |
| :--- | :--- | :--- | :--- |
| `odds_ratio` | float32 | Exponentiated effect estimate ($\exp(\hat{\beta}_m)$). `NaN` if status $\neq 0$. | Mandatory (Logistic) |
| `converged` | bool / uint8 | Convergence flag ($1 = \text{converged}, 0 = \text{failed}$). | Mandatory (Logistic) |
| `iterations` | uint16 | Number of Newton-Raphson/IRLS iterations executed. | Mandatory (Logistic) |

### 8.3 Status Codes

```c
enum GWASStatusCode {
    GWAS_STATUS_SUCCESS               = 0,
    GWAS_STATUS_CONSTANT_GENOTYPE     = 1,  // Zero variance / MAF == 0
    GWAS_STATUS_LOW_MAF               = 2,  // Below user-configured MAF threshold
    GWAS_STATUS_HIGH_MISSINGNESS      = 3,  // Above missingness threshold
    GWAS_STATUS_SEPARATION            = 4,  // Perfect separation detected in logistic model
    GWAS_STATUS_NON_CONVERGENCE       = 5,  // Exceeded max iterations without convergence
    GWAS_STATUS_SINGULAR_HESSIAN      = 6,  // Fisher matrix not invertible
    GWAS_STATUS_NUMERICAL_OVERFLOW    = 7   // Floating-point exception / NaN encountered
};
```

*Critical Rule*: When `status != 0`, `effect_beta`, `standard_error`, `statistic`, and `p_value` **must be set to `NaN` (or empty)**. Under no circumstances may a failed variant be assigned a default p-value of $1.0$ or $0.0$, which distorts downstream genomic inflation ($\lambda_{\text{GC}}$) calculations and Q-Q plots.

---

## 9. Cryptographic & Confidentiality Architecture

### 9.1 SOTERIA / Gyosa Alignment & Security Boundary

Upstream SOTERIA employed `ParquetEncryption` with AES-GCM and `SoteriaKmsClient`, while Gyosa executed inside Intel SGX enclaves. To emulate this confidential computing workflow on commodity GPU hardware without an SGX/TEE harness, we establish an explicit cryptographic plane:

1. **Cryptographic Algorithm**: **AES-128-GCM** (Galois/Counter Mode).
   - *Cipher*: Advanced Encryption Standard with 128-bit key length (aligns with Gyosa's evaluation).
   - *Mode*: Authenticated Encryption with Associated Data (AEAD).
   - *Nonce / IV*: 96-bit cryptographically secure pseudorandom IV (`os.urandom(12)`), strictly generated uniquely per file.
   - *Authentication Tag*: 128-bit (16 bytes) tag guaranteeing ciphertext integrity and tamper detection.
2. **Key Management**:
   - 128-bit master keys are derived from high-entropy environment variables (`GWAS_MASTER_KEY`) or generated per benchmark run via PBKDF2 / HKDF.
   - **No secret keys are ever hardcoded into source code or committed to repositories.**
3. **Encrypted File Container Layout**:
   ```
   [ 12 Bytes: Nonce/IV ] [ 16 Bytes: Auth Tag ] [ Variable: AES-GCM Ciphertext Payload ]
   ```
4. **Security & Confidentiality Boundary (Explicit Non-Claims)**:
   > [!IMPORTANT]
   > **Hardware Confidentiality Non-Claims**:
   > - The NVIDIA RTX 2000 Ada Generation GPU is **not** a hardware-protected Trusted Execution Environment (TEE).
   > - It does **not** provide hardware memory encryption (like AMD SEV-SNP or Intel TDX).
   > - It does **not** support NVIDIA Confidential Computing (which requires Hopper H100/H200 or Blackwell architectures with secure attestation).
   > - It does **not** run within Intel SGX enclaves.
   > 
   > This prototype is characterized as **privacy-aware GPU-based GWAS using conventional CUDA execution**: data is protected at rest and in transit via AES-128-GCM authenticated encryption, and is decrypted into host/device buffers for computation. We do not claim hardware-backed confidential execution, cryptographic emulation of a TEE, leakage-proof side-channel resistance, or hardware-rooted remote attestation.

---

## 10. Workstation VRAM Budgeting, Chunking & Failure Recovery

### 10.1 GPU Memory Budget on NVIDIA RTX 2000 Ada (16 GB VRAM)

| Workload Tier | Genotype Size | Samples ($N$) | Variants ($M$) | Resident VRAM Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **10 MB** | ~9.5 MiB | 2,500 | 1,000 | Single-shot resident buffer (< 50 MB total allocation). |
| **100 MB** | ~95.4 MiB | 10,000 | 2,500 | Single-shot resident buffer (< 250 MB total allocation). |
| **250 MB** | ~238.4 MiB | 25,000 | 2,500 | Single-shot resident buffer (< 600 MB total allocation). |
| **1 GB** | ~953.7 MiB | 50,000 | 5,000 | Streaming or resident buffer; chunk sizes and memory consumption must be empirically measured and adjusted during benchmarking. |

### 10.2 Chunked Variant Streaming
Even though the 1 GB dataset fits within the 16 GB physical VRAM of the workstation, real-world biobank-scale GWAS involves millions of variants ($M > 10^6$). The CUDA execution engine designs a **variant-chunking interface**:
- The $M$ variants are partitioned into chunks of size $B_{\text{snp}}$ (e.g., $B_{\text{snp}} = 1,000$ to $5,000$).
- Host allocates pinned memory (`cudaHostAlloc`) for asynchronous host-to-device transfers (`cudaMemcpyAsync`) overlapping with kernel computation.
- Each chunk executes OLS/IRLS and writes results directly to an appendable result buffer.
- This bounds the theoretical memory footprint to $O(N \cdot B_{\text{snp}} + N \cdot K)$. Exact chunk sizes and GPU peak memory utilization must be measured empirically and tuned on the lab workstation rather than relying on unverified a priori limits.

### 10.3 Failure Recovery & Incremental Writes
- Output results are flushed to disk periodically (after every completed chunk).
- A lightweight checkpoint log tracks completed variant indices. If execution aborts, the orchestrator can resume from the last completed chunk without recomputing from index zero.

---

## 11. Architectural Decisions Summary

### 11.1 Confirmed Decisions (Phase 1 Baseline)
1. **Execution Model**: Python strictly acts as orchestrator and verification plane; native C++/CUDA binaries perform 100% of GPU GWAS regressions.
2. **GPU Covariate Projection**: Covariate adjustment, including the required numerical projection and decomposition (e.g., QR factorization of $[\mathbf{1}, \mathbf{X}_c]$ and residualization), must execute on the NVIDIA GPU in the production GWAS pipeline. Host-side computations may only support configuration, I/O, and limited independent validation.
3. **Numerically Stable Solvers**: Use stable numerical linear-system solvers such as Cholesky or QR rather than explicitly calculating matrix inverses.
4. **Interchange Format**: Zero-dependency raw binary (`.bin`) with SNP-major `float32` ordering paired with JSON metadata descriptors.
5. **Linear Regression Algorithm**: Frisch-Waugh-Lovell (FWL) orthogonal projection via GPU covariate QR decomposition, streaming per-SNP residualized dot-product reductions.
6. **Logistic Regression Algorithm**: Iteratively Reweighted Least Squares (IRLS / Newton-Raphson) per SNP on GPU with explicit convergence tolerances, Cholesky linear solves, and iteration ceilings ($T_{\text{max}} = 25$). Explicit failure and convergence detection are required (probability clipping alone is insufficient).
7. **Cryptographic Suite**: AES-128-GCM authenticated encryption with 96-bit unique nonces, 128-bit authentication tags, and tamper detection.
8. **Hardware Transparency**: Explicit disclosure that the prototype is privacy-aware GPU-based GWAS using conventional CUDA execution, not hardware-backed confidential execution or cryptographic emulation of a TEE.

### 11.2 Provisional Decisions (To be finalized in Stage 06)
1. **Logistic Firth Penalized Likelihood**: Ordinary logistic MLE is currently the baseline. While Gyosa's supplementary research material describes approximate Firth correction, its complete source implementation in the inspected Scala code has not been verified. Whether to implement Firth correction on GPU will be mathematically specified and decided in Stage 06.
2. **Accumulator Precision**: Genotype dosages are `float32`. Whether reduction accumulators for $S_{gg}$ and $S_{gy}$ should use `float64` registers within the CUDA kernel to guard against catastrophic cancellation in massive sample sizes ($N \ge 50,000$).
