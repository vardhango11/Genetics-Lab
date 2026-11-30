# GENETIC / LAB

**GPU-Accelerated & Privacy-Preserving Genome-Wide Association Studies (GWAS)**

Genetic Lab is an end-to-end research platform combining a **CUDA-accelerated, AES-128-GCM privacy-aware GWAS backend** with an **interactive browser-based exploration and ML inference frontend**.

Built upon empirical benchmarks executed on an **NVIDIA RTX 2000 Ada Generation** GPU (`sm_89`), the platform supports covariate-adjusted **Linear GWAS** (Frisch-Waugh-Lovell orthogonal projection) and **Logistic GWAS** (IRLS / Newton-Raphson with Cholesky linear solves), numerical concordance verification against double-precision `statsmodels` baselines, authenticated `.gwasenc` containerization, and real-time client-side model inference.

---

## Repository Structure

```text
geneticlabs/
├── frontend/                   # React 19 + TypeScript + Vite 8 interactive web platform
│   ├── data/                   # Authoritative research artifacts (33 SHA-256 verified files)
│   ├── docs/                   # Data catalog documentation
│   ├── public/                 # Static assets & synced data mirror
│   ├── scripts/                # Cryptographic data sync script (sync-data.js)
│   ├── src/                    # Application source, components, charts, and 12 pages
│   └── package.json
├── backend/                    # CUDA C++17 & Python GWAS engine, benchmarks, and results
│   ├── benchmarks/             # GPU & encryption benchmarking harnesses
│   ├── configs/                # Experiment & statistical configuration (default.json)
│   ├── cuda/                   # Native CUDA kernels (linear_gwas, logistic_gwas) & CMake
│   ├── data/                   # Synthetic cohort generator & QC preprocessing pipeline
│   ├── experiments/            # 4-tier scaling orchestrator (10 MB – 1 GB)
│   ├── model/                  # Python Linear (FWL) & Logistic (IRLS) model builders
│   ├── privacy/                # AES-128-GCM streaming container format (.gwasenc) & workflow
│   ├── results/                # Empirical benchmark CSVs, metrics, and generated figures
│   ├── scripts/                # Environment & lab validation shell scripts
│   ├── tests/                  # Automated unit & integration test suites
│   ├── validation/             # Independent NumPy/SciPy/statsmodels reference solvers
│   ├── visualizations/         # Manhattan, Q-Q, and performance scaling plotters
│   └── run_all.py              # Unified pipeline CLI (doctor, smoke, full, status)
└── .gitignore
```

---

## Key Features

### Frontend (`frontend/`)
- **100% Client-Side SPA**: Zero external database or cloud backend required; powered by React 19, TypeScript, Tailwind CSS 4, Plotly.js, and the native Web Cryptography API (`SubtleCrypto`).
- **12 Interactive Workspaces**:
  - **Overview (`/`)**: Executive research summary, runtime comparisons, and genomic inflation highlights.
  - **Dataset Statistics (`/datasets`)**: Variant distributions, chromosome maps, MAF/QC metrics, and causal variant recovery ($h^2 = 0.50$).
  - **Genomic Explorer (`/genomics`)**: Interactive Manhattan & Q-Q plots ($\lambda_{\text{GC}} = 1.037$ linear, $1.081$ logistic) and variant inspection.
  - **Performance (`/performance`)**: Scaling across 9 workload tiers (`10 MB` to `50 GB`, up to `6,103,516` variants) and interactive runtime calculators.
  - **GPU Analytics (`/gpu`)**: 30-minute continuous RTX 2000 Ada sensor telemetry, thermal headroom, clock stability, and VRAM allocation analysis.
  - **Validation (`/validation`)**: Numerical concordance audit against `statsmodels` across 200 checks (100% pass rate).
  - **Statistics Lab (`/statistics-lab`)**: Descriptive stats, Bonferroni/FDR multiple testing, confidence intervals, probability distributions, and memory sizing.
  - **Encryption Lab (`/encryption-lab`)**: In-browser AES-128-GCM containerization, `.gwasenc v1` anatomy inspector, and tamper-rejection verification.
  - **Inference Lab (`/inference`)**: Live client-side Linear Regressor (FWL) and Logistic Classifier (IRLS) inference with Positive/Negative input-output examples, ROC-AUC, confusion matrices, $R^2$/RMSE/MAE, and real dataset variant lookups.
  - **About, Architecture & Methodology (`/about`, `/architecture`, `/methodology`)**: Academic background, system blueprints, and mathematical derivations.

### Backend (`backend/`)
- **Native CUDA Kernels (`cuda/`)**:
  - `linear_gwas`: GPU nuisance matrix QR factorization (`cuSOLVER`), phenotype pre-residualization, streaming per-SNP projection, and on-device Student's $t$ $p$-values.
  - `logistic_gwas`: Cooperative per-block IRLS Newton-Raphson with backtracking step-halving, in-memory Cholesky solves ($\mathcal{I} = L L^T$), and exact Wald $z$-test $p$-values.
- **Privacy Engine (`privacy/`)**: Streaming AES-128-GCM encryption with 96-bit CSPRNG nonces, AAD chunk binding, and anti-truncation protection.
- **Model Builders (`model/`)**: Python CLI (`python -m model.generate_models`) to fit and serialize Linear & Logistic GWAS models (`.csv`, `.npz`, `.json`) from synthetic or preprocessed datasets.
- **Validation & Visualization (`validation/`, `visualizations/`)**: Reference CPU solvers and publication-grade Manhattan, Q-Q, and scaling plots.

---

## Quick Start

### 1. Frontend

**Prerequisites:** Node.js `v20+` and `npm` `v10+`

```bash
cd frontend
npm ci
npm run dev
```

The app will be available at `http://localhost:5173/`.

Other useful commands:
```bash
npm run lint      # Run oxlint
npm run build     # Type-check (tsc -b) and build production bundle
npm run preview   # Preview production build at http://localhost:4173/
```

### 2. Backend

**Prerequisites:** Python `3.11+` (and CUDA Toolkit + CMake if compiling GPU kernels)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Run tests and pipeline checks:
```bash
python run_all.py doctor         # Inspect environment and dependencies
python run_all.py smoke          # Run foundation smoke checks
pytest -v tests/                 # Run automated test suite
```

Generate Linear & Logistic models from a dataset:
```bash
python -m model.generate_models \
  --dataset-dir datasets/synthetic_10mb \
  --output-dir model/artifacts \
  --model both
```

---

## Documentation

Detailed technical documentation is included in `backend/`:
- [backend/README.md](backend/README.md) — Full backend guide and CLI reference
- [backend/ARCHITECTURE.md](backend/ARCHITECTURE.md) — System architecture and CUDA memory model
- [backend/STATISTICAL_SPECIFICATION.md](backend/STATISTICAL_SPECIFICATION.md) — Mathematical formulations and numerical contracts
- [backend/PRIVACY_SECURITY_MODEL.md](backend/PRIVACY_SECURITY_MODEL.md) — AES-128-GCM threat model and container specification
- [backend/RESULTS_SUMMARY.md](backend/RESULTS_SUMMARY.md) — Empirical benchmark and concordance summary

---

## Academic Reference

The distributed genomic association architecture builds upon:

> Cláudia V. Brito, Pedro G. Ferreira, and João T. Paulo,  
> **"Exploiting Trusted Execution Environments and Distributed Computation for Genomic Association Tests,"**  
> *IEEE Journal of Biomedical and Health Informatics*, Vol. 30, No. 2, February 2026.  
> DOI: [10.1109/JBHI.2025.3562364](https://doi.org/10.1109/JBHI.2025.3562364)


---

## Group:
- 123cs0011 Ankit Kumar
- 123cs0058 G. V. Sai Srivardhan
- 123cs0065 S. Harish
- 123ec0015 B. Naga Praveen
