# LLM Inference Sprint 2026

My solution to the Kaggle competition **LLM Inference Sprint 2026**. A support chatbot runs on
**Qwen2.5-1.5B-Instruct**, served with Hugging Face `generate()` one request at a time. The goal is to serve it as
fast as possible on **2× T4 GPUs** without making its answers worse.

## The task

The fixed workload is 300 chat requests that share a ~1.4k-token system prompt, sent with 32 in flight.

**Score** = output tokens/s ÷ 30.0 (the baseline's throughput). It only counts if both conditions hold:

| Condition | Limit |
|---|---|
| p99 time-to-first-token (TTFT) | ≤ 1.5 s |
| Accuracy on 200 test math questions | ≥ baseline accuracy − 0.04 |

If either condition fails, the score is 0. The grades are Pass at 5×, Good at 10× and **Excellent at 20×** (600 tok/s).

## Repository layout

| Path | What it is |
|---|---|
| `llm-inference-sprint-2026-starter.ipynb` | The organizers' starter notebook: baseline server, benchmark harness, submission builder |
| `llm-inference-sprint-2026-solution.ipynb` | My solution: the optimization ladder, the submission and the scaling memo |
| `data/` | Competition data: `workload.jsonl` (300 requests), `test.csv` (200 questions), `dev.csv` (50 labelled questions) |
| `results/` | Output of the v1 run: `results.csv`, `submission.csv`, server logs for every experiment, `bench.py`, `baseline_server.py` |

## How to run

1. On Kaggle, open the solution notebook and set **Accelerator → GPU T4 ×2** and **Internet → On**.
2. Attach the dataset `natnaelyohanes/llm-inference-sprint-2026-data` (or the competition data).
3. Click **Save Version → Save & Run All**. The run takes about 4 hours. It writes `submission.csv` and prints a
   `SUBMISSION METRICS tok_s=… ttft_p99_s=…` line.

The notebook installs `vllm==0.34.0`. The version is pinned because newer releases may drop support for the T4
(compute capability 7.5). `bench.py` is the shared measuring stick and is never edited.

## How the notebook works

Each step of the **optimization ladder** changes one thing. The notebook launches the server, warms it up,
measures it with `bench.run_workload` (300 requests, 32 in flight), checks quality, and keeps the change only if
the numbers say it helped.

| Step | What is tested |
|---|---|
| 1 | Baseline: HF `generate()`, one request at a time |
| 2.1 | vLLM: continuous batching, PagedAttention |
| 2.2 | Prefix caching off, to show its value |
| 2.3 | Token budget per step, async scheduling, stream interval, attention backend |
| 2.4 | Weight quantization (AWQ int4, GPTQ int4/int8) and KV-cache quantization (fp8, int8) |
| 2.5 | Speculative decoding (ngram, 0.5B draft model) at 32 and 1 in flight |
| 2.6 | Two GPUs: tensor parallel, data parallel, two replicas behind a router; budget re-check |
| 2.6b | CPU-side overhead flags re-tested on the 2-GPU layout |
| 2.7 | Final config: repeated runs, per-request-kind breakdown, throughput-vs-latency sweep |

The checks a config must pass to be adopted:

- **Latency:** p99 TTFT ≤ 1.2 s. This keeps a margin under the 1.5 s limit, because the hosts re-run the notebook.
- **Quality:** DEV accuracy ≥ baseline − 0.04.
- **Quantization:** quantized configs also need DEV accuracy ≥ baseline − 0.02, and must give the same answer as
  the fp16 server on ≥ 97% of the 200 test questions.
- **Speed:** a change must beat the current best by more than 2% tok/s to count as a win (run-to-run noise).

The notebook ends with an **incident drill** (diagnosing a TTFT regression) and a **memo** on serving a 70B model
at 100× the traffic, sized from the measurements in the same run.

## Results

### v1: submitted, 12.4×

These are first-run numbers from `results/results.csv`. Run 2 is the same server measured again once warm.

| Config | tok/s | tok/s (run 2) | p99 TTFT (s) | DEV acc |
|---|---|---|---|---|
| Baseline (HF, 1 at a time) | 27.2 | – | 0.46 | 0.48 |
| vLLM default | 369.7 | 443.8 | 2.24 | 0.48 |
| Prefix cache off | 114.3 | 113.8 | 16.38 | 0.48 |
| GPTQ int4 | 429.9 | 537.9 | 2.29 | 0.52 |
| GPTQ int8 | 409.1 | 510.0 | 2.39 | 0.56 |
| Spec decoding, ngram | 212.3 | 233.4 | 1.88 | 0.48 |
| 2 GPUs (dp2) + ngram | 374.1 | 385.2 | 1.30 | 0.48 |
| **Submitted:** dp2, 2 API servers + ngram | **373.4** | – | **1.29** | – |

### What held v1 back

1. **A selection bug.** No config passed the TTFT check on its first, cold run. Among failing configs, `adopt()`
   kept the one with the lowest TTFT, and that was ngram speculation at roughly half the throughput. Every 2-GPU
   config was then measured with ngram on, so plain 2-GPU serving was never tried.
2. **Cold measurements.** Every config's warm second run was ~20% faster, with about half the p99 TTFT. The
   harness's 2-request warm-up runs one request at a time, so it doesn't compile the batched kernel shapes. On
   2 GPUs it caches the system prompt on only one engine.

### v2: this notebook, not yet measured

- **Warm-up.** Each server gets 96 requests before measurement: the shared system prompt with DEV questions as the
  user message. No workload request is sent, so none of the measured prompts is cached in advance.
- **Selection.** Configs are ranked by tok/s, and one that fails quality is never adopted.
- **Experiments.** An int8 KV-cache step and a step that re-tests overhead flags on 2 GPUs.
- **One mode.** The ladder/submit split is removed.

Replaying the new selection logic on the v1 measurements ends at **2 GPUs without speculation**. Scaling the
measured 1→2 GPU gain onto plain vLLM's warm 444 tok/s gives **~740 tok/s (~25×)**. That is an estimate, not a
measurement; the real number comes from the next Run All.

## What I learned

- **Prefix caching is the biggest single lever** for this workload. Without it, each request recomputes the
  1.4k-token system prompt: 114 vs 444 tok/s, and p99 TTFT goes from ~1 s to 16 s.
- **On a T4, decode time is spent on attention over the long context, not on reading the weights.** One request at
  a time decodes at ~17 ms per token. With 32 requests at ~1.6k tokens of context each, a decode step takes ~76 ms.
  The T4 has no FlashAttention, and vLLM's Triton attention kernel has no shared-prefix (cascade) mode.
- **Speculative decoding helps one user and hurts a full batch.** At 1 in flight, ngram speculation helps slightly.
  At 32 in flight, it cuts throughput roughly in half.
- **For a 1.5B model, use data parallelism, not tensor parallelism.** Tensor parallelism pays 56 all-reduces per
  step over PCIe; two independent replicas pay nothing and also halve the TTFT burst on each GPU.
- **Measure warm, and check what the selection logic picks.** The biggest loss in v1 came from the rule that chose
  configs, not from the serving engine.
