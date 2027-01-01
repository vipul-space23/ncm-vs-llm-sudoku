# NCM vs Normal LLM — Sudoku Benchmark Lab

A local benchmark harness comparing **Next-Concept Modeling (NCM)** (`HazyResearch/ncm`) running on a local **RTX 3050 (CUDA, BF16)** against a standard **autoregressive LLM baseline** via the **Groq API** (`qwen/qwen3.8-27b`) on 9×9 Sudoku puzzles.

## Live Demo Screenshots — NCM Coarse-to-Fine Improvement

### Before: Early RVQ Stage (Coarse Draft)

![NCM vs Groq Sudoku Lab — Early RVQ Stage coarse draft](assets/demo-result.jpg)

### After: Final RVQ Stage (Refined Solution)

![NCM vs Groq Sudoku Lab — Final RVQ Stage SOLVED vs Groq INVALID](assets/demo-final.jpg)

> Same real `hard` Sudoku puzzle (`puzzles.pickle[0]`): moving the RVQ slider from **early stage (coarse draft)** to **final stage** shows **NCM (Local RTX 3050)** refining the whole board in parallel until it reaches **`SOLVED`** with **Givens: Intact** (`13517.4 ms` cold run, ~`377 ms` once warmed up), while **Groq (`qwen/qwen3.8-27b`)** returned **`INVALID`** in **`3868.5 ms`** with **Givens: Modified**.

### Coarse-to-Fine Parallel Refinement Animation

![NCM coarse-to-fine parallel refinement animation (from HazyResearch/ncm)](assets/coarse_to_fine.gif)

*Animation from upstream [HazyResearch/ncm](https://github.com/HazyResearch/ncm) illustrating how NCM refines outputs level-by-level in parallel instead of left-to-right token by token.*

---

## 1. What Is NCM (Next-Concept Modeling)?

**Next-Concept Modeling (NCM)** is a two-stage framework for **fast, parallel coarse-to-fine generation** (Stanford Hazy Research, [arXiv:2610.14162](https://arxiv.org/abs/2610.14162)).

Instead of generating a sequence strictly one token at a time from left to right (like GPT/Llama/Qwen), NCM represents an entire sequence as a **multiscale hierarchy of discrete codes** and generates that hierarchy from **coarse to fine**. Every position *within* a level is predicted **in parallel**, so generation only takes **one forward evaluation per hierarchy level** instead of one per output token.

### How NCM Works Internally

This benchmark uses the released `sudoku/hard` checkpoint pair:

| Component | Architecture | Parameters (this repo) | Role |
| :--- | :--- | :--- | :--- |
| **Stage 1: Frozen Codec** (`tokenizer.pt`) | Multiscale Residual VQ-VAE (`VQVAE`) | **14.90M** (14.87M non-embedding) | Compresses/decodes discrete sequences across a hierarchy of RVQ levels. |
| **Stage 2: Concept Generator** (`generator.pt`) | Next-Concept Transformer (`NextConceptTransformer`) | **25.46M** (25.32M non-embedding) | Predicts each finer RVQ code level in parallel conditioned on the puzzle prefix and coarser levels. |

Total model size: **~40.36M parameters**—small enough to run comfortably in BF16 on a laptop **NVIDIA GeForce RTX 3050**.

### Architecture Diagram: How NCM Works

```mermaid
flowchart TD
    A["Input Puzzle\n91 tokens: [11, row0, 10, ..., 10, row8, 11]"] --> B["Stage 2: Next-Concept Transformer\n(25.46M params, generator.pt)"]

    subgraph C2F["Coarse-to-Fine Parallel Generation (1 forward pass per level)"]
        direction TB
        L1["RVQ Level 1\nPredict coarse global structure in parallel"]
        L2["RVQ Level 2\nRefine digits & constraints in parallel"]
        LD["..."]
        L11["RVQ Level 11\nFinest discrete code level in parallel"]
        L1 --> L2 --> LD --> L11
    end

    B --> L1
    L11 --> C["Stage 1: Frozen VQ-VAE Decoder\n(14.90M params, tokenizer.pt)"]
    C --> D["Decoded 9x9 Sudoku Output\n81 digits with '|' row separators"]
    D --> E["Strict Validator (src/board_utils.py)\nCheck rules + givens preserved"]
```

### NCM vs Standard Autoregressive LLM (Dataflow)

```mermaid
flowchart LR
    subgraph LLM["Standard Autoregressive LLM (Left-to-Right)"]
        direction LR
        T1["d1"] --> T2["d2"] --> T3["d3"] --> TD["..."] --> T81["d81"]
    end

    subgraph NCM["NCM (Coarse-to-Fine, Parallel per Level)"]
        direction LR
        G1["Level 1\nAll positions\nin parallel"] --> G2["Level 2\nRefine whole\nboard"] --> GD["..."] --> G11["Level 11\nFinal 9x9\nboard"]
    end
```

### Coarse-to-Fine Refinement on Sudoku

In this app, `NCMSudokuRunner` runs with `trajectory=True` so you can scrub through every hierarchy stage in the UI:

```text
Puzzle Prefix (91 tokens)
   │
   ▼
RVQ Level 1  (coarsest global board structure — predicted in parallel)
   │
   ▼
RVQ Level 2  (refined digits & constraints — predicted in parallel)
   │
  ...
   │
   ▼
RVQ Level 11 (final decoded 9×9 board: 81 digits with '|' row separators)
```

- **Why this matters for Sudoku:** A Sudoku board is a **global constraint satisfaction problem** where row 1 depends on row 9 and box 1 depends on box 9. Generating coarse-to-fine lets the model draft and refine the *whole board* together across **11 parallel stages**, instead of committing permanently to digit #1 before even thinking about digit #81.
- **Exact Input Token Format:** Unlike raw text LLMs, the released Sudoku checkpoints in `data/sudoku/*/puzzles.pickle` expect **91 integer token IDs**:
  ```text
  [11, r0c0..r0c8, 10, r1c0..r1c8, 10, ..., 10, r8c0..r8c8, 11]
  ```
  - `0` = blank cell
  - `1..9` = given digits
  - `10` = row separator (`|`)
  - `11` = BOS/EOS boundary token

- **Soft Decisions:** By default in `vendor/ncm`, Sudoku evaluation enables **soft decisions** (`soft_decisions: true`), allowing smooth refinement across levels before discrete decoding.

---

## 2. Problems With Current (Autoregressive) LLMs

Even massive general-purpose LLMs (tens or hundreds of billions of parameters) hit fundamental structural bottlenecks on constraint-heavy tasks like Sudoku:

1. **Sequential Left-to-Right Bottleneck:** Standard LLMs generate **one token at a time**. Generating an 81-cell board requires 81+ sequential forward passes (and hundreds more with chain-of-thought reasoning).
2. **No Global Revision or Backtracking:** Once an autoregressive model writes a wrong digit in row 2, that mistake is locked into the context. It cannot revise earlier cells when a conflict appears in row 7—so a single early error cascades into an invalid board.
3. **Weak 2D Spatial Constraint Modeling:** Flattening a 9×9 grid into a 1D string obscures column alignments and 3×3 box relationships across token positions.
4. **Given-Cell Drift (Instruction Violation):** Without an explicit copy/mask mechanism, LLMs regularly hallucinate over original clues and return `givensPreserved: false`.
5. **High Latency, Cost & Rate Limits:** Remote API models add network latency, token costs, and throttling (`HTTP 429 Too Many Requests`). Increasing `reasoning_effort` helps accuracy slightly but drives up latency, token consumption, and truncation risk.
6. **Huge Compute Footprint:** A ~27B general LLM requires orders of magnitude more memory and compute than a task-specialized ~40M-parameter NCM that runs locally on a laptop GPU.

---

## 3. NCM vs Normal Autoregressive LLM

| Dimension | NCM (`HazyResearch/ncm`) | Normal LLM (e.g., Groq `qwen/qwen3.8-27b`) |
| :--- | :--- | :--- |
| **Generation Paradigm** | **Coarse-to-fine, parallel within each level** | **Autoregressive, left-to-right token by token** |
| **Forward Passes** | **1 per RVQ level** (11 stages for `sudoku-hard`) | **1 per output token** (81+ tokens, plus reasoning tokens) |
| **Model Size** | **~40.4M params** (14.90M VQVAE + 25.46M Transformer) | **~27B params** (orders of magnitude larger) |
| **Specialization** | Trained specifically on Sudoku constraint structure (`easy` / `medium` / `hard`) | General-purpose text model; zero-shot prompting |
| **Global Reasoning** | Sees and refines the **entire 9×9 board** at every stage | Commits to early digits before generating later rows; no backtracking |
| **Failure Mode** | Can fail on **out-of-distribution** puzzles (e.g., fake 17-clue placeholder boards) | Often breaks Sudoku rules and **overwrites given clues** (`Givens: Modified`); can hit HTTP `429` rate limits |
| **Hardware** | Runs **locally** on RTX 3050 (CUDA, BF16) | Runs remotely via **Groq API** |
| **Observed Result (Real `hard` puzzle `puzzles.pickle[0]`)** | **`solved: true`, `validRules: true`, `givensPreserved: true`** (11 stages, `error: null`) | **`solved: false`, `validRules: false`, `givensPreserved: false`** (parsed 81 digits, `error: null`) |

### Why Normal LLMs Struggle on Hard Sudoku

When you ask a general LLM like `qwen/qwen3.8-27b` to output 81 digits directly:
1. **No Backtracking:** Standard decoding writes token by token. One wrong choice in row 2 cascades into unsolvable conflicts by row 7.
2. **Weak Spatial Mapping:** A flat 81-character string hides 2D column and 3×3 box constraints inside token positions.
3. **Given-Cell Drift:** Without an explicit copy/mask constraint, the model frequently modifies original clues (`givensPreserved: false`).
4. **API Rate Limits & Thinking Overhead:** Low `reasoning_effort` limits self-correction, while high reasoning budgets can truncate or trigger Groq `429 Too Many Requests` limits.

### Why NCM Isn't Magic Either (Important!)

- **Distribution Match Matters:** The `sudoku/hard` checkpoint is trained on the HazyResearch `data/sudoku/hard` distribution (~25–30 clues). Feeding an arbitrary sparse 17-clue placeholder board can still produce an invalid board.
- **Windows PyTorch Note:** PyTorch's default `inductor` backend requires Triton (Linux-first). This repo explicitly disables Dynamo/Inductor (`TORCHDYNAMO_DISABLE=1`, `TORCH_COMPILE_DISABLE=1`) before importing `torch`.

---

## 4. Project Structure

```text
ncm-sudoku-bench/
├── backend/
│   ├── app.py                  # FastAPI server (/api/health, /api/random-puzzle, /api/solve)
│   └── schemas.py              # Pydantic request/response models
├── frontend/
│   └── src/
│       ├── App.tsx             # Main UI (Input Board, Generate Random Sudoku, side-by-side panels)
│       ├── lib/api.ts          # Frontend API client
│       └── components/         # SudokuGrid, ModelPanel, RefinementBar
├── src/
│   ├── board_utils.py          # Grid parsing and strict Sudoku rule/givens validation
│   └── runners/
│       └── ncm_runner.py       # Adapter for vendor/ncm (91-token encoding, trajectory extraction)
├── artifacts/sudoku/           # easy / medium / hard checkpoints (generator.pt, tokenizer.pt)
├── data/sudoku/                # easy / medium / hard puzzles.pickle & solutions.pickle
└── vendor/ncm/                 # Upstream HazyResearch/ncm repo
```

---

## 5. Environment Configuration (`.env`)

Create `D:\NCM\ncm-sudoku-bench\.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b
NCM_GEN_CONFIG=D:\NCM\ncm-sudoku-bench\vendor\ncm\configs\generation\sudoku-hard.yaml
```

---

## 6. How to Run (Windows PowerShell)

### Terminal 1 — Backend (FastAPI + NCM + Groq)

```powershell
cd D:\NCM\ncm-sudoku-bench
$env:TORCHDYNAMO_DISABLE = "1"
$env:TORCH_COMPILE_DISABLE = "1"
$env:PYTHONPATH = "D:\NCM\ncm-sudoku-bench"
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Frontend (Vite + React)

```powershell
cd D:\NCM\ncm-sudoku-bench\frontend
npm run dev
```

Open **`http://localhost:5173`** in your browser. Click **Generate Random Sudoku** to load a real puzzle from `data/sudoku/hard/puzzles.pickle`, then click **Compare NCM vs Groq**.

---

## 7. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns Groq key status, active model, GPU/CUDA info, and discovered NCM checkpoints. |
| `GET` | `/api/random-puzzle?difficulty=hard` | Returns a real random Sudoku from `data/sudoku/{easy\|medium\|hard}/puzzles.pickle`. |
| `POST` | `/api/solve` | Runs selected models (`["ncm", "grok"]`) on a 9×9 `puzzle` grid and returns validation results, latency, and NCM refinement stages. |

---

## 8. Key Implementation Details & Fixes

- **91-token prompt encoding** in `src/runners/ncm_runner.py` matching `vendor/ncm`'s `[11, row0, 10, ..., 10, row8, 11]` format.
- **Dynamo/Inductor disabled before `import torch`** for Windows CUDA compatibility.
- **Safe `pad`/`eos` guards & CLI arg defaults** (`resize_matmul=False`, `cuda_graphs=False`) for `vendor/ncm`'s `Generator`.
- **Groq 429 retry with backoff** (up to 3 attempts, respecting `Retry-After` up to 10s) and `<think>...</think>` stripping for reasoning models.
- **Clear separation of errors vs. misses:** Parsed 81-digit boards that violate Sudoku rules return `solved: false, validRules: false, error: null` rather than pretending the runner crashed.

---

## 9. References

- **Paper:** [Next-Concept Modeling (arXiv:2610.14162)](https://arxiv.org/abs/2610.14162)
- **Code:** [HazyResearch/ncm](https://github.com/HazyResearch/ncm)
- **Checkpoints & Datasets:** [Hugging Face — hazyresearch/ncm](https://huggingface.co/collections/hazyresearch/ncm)
- **Blog Posts:** [Hazy Research](https://hazyresearch.stanford.edu/blog/2026-10-12-ncm) · [Scaling Intelligence](https://scalingintelligence.stanford.edu/blogs/ncm/)
