# LLM Inference Sprint 2026: High-Throughput Serving of Qwen2.5-1.5B on 2× T4

A solution to the Kaggle competition **LLM Inference Sprint 2026**. The task was to make a naive LLM chat server as fast
as possible on two NVIDIA T4 GPUs, while keeping latency and answer quality within fixed limits.

**Result: 24.25× the baseline.** That is 727.4 output tokens/s at a p99 time-to-first-token of 1.095 s, with accuracy
at the baseline's level.

| | Baseline | This solution |
|---|---|---|
| Serving stack | Hugging Face `generate()`, one request at a time | vLLM 0.34 (V1 engine), two data-parallel engines |
| Weights | fp16 | GPTQ-Int8 |
| Attention kernel | – | vLLM Triton attention, launch tuned for the T4 |
| Output throughput (300 requests, 32 in flight) | 30.0 tok/s (reference) | **727.4 tok/s** |
| p99 time-to-first-token | – | **1.095 s** (limit 1.5 s) |
| Score | 1.0× | **24.25×** |

---

## Contents

1. [Problem statement](#1-problem-statement)
2. [Solution overview](#2-solution-overview)
3. [Methodology](#3-methodology)
4. [Results](#4-results)
5. [Key findings](#5-key-findings)
6. [Engineering decisions](#6-engineering-decisions)
7. [Rules compliance](#7-rules-compliance)
8. [Reproducing the results](#8-reproducing-the-results)
9. [Repository layout](#9-repository-layout)
10. [Limitations and future work](#10-limitations-and-future-work)

---

## 1. Problem statement

A support chatbot serves **Qwen2.5-1.5B-Instruct** from a deliberately naive server. The server calls Hugging Face
`generate()` for one request at a time and recomputes a shared **1,436-token system prompt** for every user. It runs
in a Kaggle notebook with **two NVIDIA T4 GPUs** (16 GB each, Turing, compute capability 7.5, no NVLink).

**Workload.** 300 chat requests, all sharing the system prompt, sent with 32 in flight.
- User turns range from a few tokens to about 560.
- Replies average about 79 tokens.
- The organizers' harness (`bench.py`) measures throughput and latency, and must not be modified.

**Scoring.** Score = output tokens/s ÷ 30.0. A score is valid only if both of these hold:

| Constraint | Limit |
|---|---|
| p99 time-to-first-token (TTFT) | ≤ 1.5 s |
| Accuracy on 100 hidden test questions per leaderboard split (greedy decoding) | ≥ baseline − 0.04 |

The hosts re-run the top notebooks. If a re-run's throughput is more than 15% below the submitted value, the re-run's
numbers are used instead.

**Why it is hard.** A modern serving engine with default settings already gives about 12×, but its p99 TTFT is 2.28 s,
over the limit. Going past 20× takes three things:
- knowing where the time goes on a T4 (prefill vs. decode, attention kernel, CPU, scheduling);
- acting on that within the hardware's constraints: FlashAttention and FlashInfer do not support Turing, and FP8 is not
  available;
- respecting a 1.5 s latency limit that throughput gains can easily break.

## 2. Solution overview

The final server command:

```bash
VLLM_PREFILL_BLOCK_M=32 VLLM_T4_2D_TILE=64 VLLM_T4_2D_WARPS=8 VLLM_T4_2D_STAGES=2 \
vllm serve Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8 --dtype half \
    --served-model-name Qwen/Qwen2.5-1.5B-Instruct --data-parallel-size 2
```

It combines five components:

| # | Component | Effect |
|---|---|---|
| 1 | **vLLM V1 engine.** Continuous batching, paged KV cache, prefix caching and chunked prefill. | Computes the shared system prompt once and batches up to 32 requests per step: **12.5×** on its own. |
| 2 | **Data parallelism.** One full model replica per T4, behind vLLM's built-in load balancer. | No inter-GPU communication. Each engine handles half the batch and half of each arrival burst, which is what brings p99 TTFT under the limit. |
| 3 | **GPTQ-Int8 weights** (Qwen's official quantization of the same weights). | Halves the weight bytes read per decode step, with no measurable loss of accuracy. |
| 4 | **Patched Triton attention launch.** An anchored source patch to vLLM, driven by environment variables. | The prefill/mixed path processes 5 query tokens per program instead of 2. Its tile, warp count and pipeline depth are tuned on the T4 itself. |
| 5 | **A warm-up that never touches the benchmark.** The shared system prompt with DEV questions as user turns. | Both engines start the measurement with the system prompt cached and kernels compiled. No benchmark prompt is pre-cached. |

## 3. Methodology

The notebook is built as an **optimization ladder**. Each rung changes exactly one thing and then:
1. starts a fresh server;
2. measures it with the unmodified harness (300 requests, 32 in flight);
3. checks quality on the DEV set;
4. records the result;
5. keeps the change only if the measurements justify it.

| Rung | What is tested |
|---|---|
| 1a | First-principles predictions: weight and KV bytes, KV capacity, decode and prefill limits, compute vs. memory bound |
| 1 | Baseline: HF `generate()`, one request at a time |
| 2.1 | vLLM defaults: continuous batching, PagedAttention, prefix caching, chunked prefill |
| 2.2 | Prefix caching disabled, to measure what it is worth |
| 2.3 | Per-step token budget, async scheduling, stream interval, alternative attention backend |
| 2.4 | Weight quantization (AWQ int4, GPTQ int4 and int8) and KV-cache quantization (fp8, int8) |
| 2.5 | Speculative decoding (n-gram and a 0.5B draft model), at 32 and at 1 in flight |
| 2.6 | Two GPUs: tensor parallel vs. data parallel vs. independent replicas behind a router |
| 2.6b–c | CPU-side flags on two GPUs; shortest-prefill-first scheduling |
| 2.6d | Larger prefill tile in vLLM's Triton attention (`BLOCK_M` 32 / 64) |
| 2.6e | Attention launch tuned on the T4 (decode path, then mixed prefill+decode path) |
| 2.7 | Final setup: three repeated runs, per-request-kind breakdown, throughput–latency curve at concurrency 1/4/16/32/64 with the knee marked |
| 3 | Submission, with a TTFT safety margin and fallback candidates |
| 4–5 | Incident drill (diagnosing a p99 TTFT regression) and a scaling memo (a 70B model at 100× the traffic) |

**Adoption gates.** A rung replaces the current best only if it passes all three:

- **Throughput:** more than 2% higher tok/s than the current best, which is the run-to-run noise floor.
- **Latency:** p99 TTFT ≤ 1.2 s during the ladder. This leaves a margin under the 1.5 s limit for the hosts' re-run.
- **Quality:** DEV accuracy ≥ baseline − 0.04. Changes that alter numerics, such as quantization, must meet a stricter
  floor of baseline − 0.02, because each hidden split has only 100 questions.

## 4. Results

### Optimization ladder (final run)

All numbers are first-pass measurements by `bench.run_workload` on Kaggle 2× T4. Speedup = tok/s ÷ 30.

| Configuration | tok/s | Speedup | p99 TTFT (s) | TPOT p50 (ms) | DEV acc |
|---|---|---|---|---|---|
| Baseline (HF, one at a time) | 28.6 | 1.0× | 0.44 | 30.3 | 0.48 |
| vLLM default, 1 GPU, fp16 | 374.7 | 12.5× | 2.28 ✗ | 75.5 | 0.48 |
| + GPTQ-Int8 weights | 412.4 | 13.7× | 2.44 ✗ | 70.5 | 0.56 |
| int8, tensor parallel (tp2) | 667.1 | 22.2× | 1.48 | 43.1 | 0.50 |
| int8, data parallel (dp2) | 706.6 | 23.6× | 1.28 | 39.2 | 0.52 |
| + prefill tile `BLOCK_M=32` | 720.7 | 24.0× | 1.06 | 38.4 | 0.52 |
| + tuned mixed-path attention launch | 726.6 | 24.2× | 1.03 | 37.1 | 0.48 |
| **Submission (fresh server)** | **727.4** | **24.25×** | **1.095** | 38.4 | – |

**Throughput–latency curve (final configuration):**

| Concurrency | tok/s | TTFT p99 (s) | TPOT p50 (ms) |
|---|---|---|---|
| 1 | 81.0 | 0.84 | 10.6 |
| 4 | 291.3 | 0.21 | 12.4 |
| 16 | 685.6 | 0.31 | 20.5 |
| 32 | 843.5 | 0.68 | 33.2 |
| 64 | 920.6 | 1.12 | 60.2 |

The knee is at about 32 in flight. Going to 64 adds only 9% throughput, while TPOT nearly doubles and TTFT rises
steeply. (These are warm, repeated-pass numbers, which is why the c = 32 row is higher than the first-pass score.)

### Submission history

| Version | Score | Change |
|---|---|---|
| v1 | 12.4× | First full ladder. A selection bug adopted n-gram speculative decoding. |
| v2 | 0 | Two GPUs without speculation reached 19.6×, but p99 TTFT was 1.502 s, 0.002 s over the limit. |
| v4 | 23.1× | GPTQ-Int8, data parallelism, prefill tile patch, submission safety net. |
| **v5** | **24.25×** | Attention launch tuned on the T4. **Final configuration.** |
| v6 | 22.6× | Removed CPU work from the decode loop; nothing helped. That session's T4s were ~5% slower. |
| v7 | 24.19× | Re-tuned the attention launch with GPU-only timing. Same final configuration as v5. |
| v7b | 23.97× | Cascade (shared-prefix) attention: exact, but 44% slower. Same final configuration as v5. |
| v8 | 23.5× | v5's configuration with the tuned launch reused instead of re-measured. Within session noise. |

**The final notebook is the v5 notebook** (the 24.25× run, with its outputs), plus a rules-compliance fix (Section 7)
and the full write-up: rules compliance, the tensor-parallel vs. replicas comparison, and a log of every attempt from
v1 to v8. Across Kaggle sessions this configuration measured 22.6–24.25×.

## 5. Key findings

1. **Prefix caching is the single largest lever.** Without it, every request recomputes the 1,436-token system prompt:
   throughput falls to 109 tok/s and p99 TTFT rises to 17.6 s, against 351 tok/s and 2.4 s with it (same session).

2. **On a T4, p99 TTFT is set by prefilling the users' own turns.**
   - First passes are consistently slower than repeated passes, with about twice the p99 TTFT. Warm-up did not change
     this, so the gap is not cold kernels.
   - vLLM's Triton prefill path costs about 0.5 ms per token against the 1.4k-token cached prefix.
   - Qwen has 6 query heads per KV head, so the stock kernel packs only 2 query tokens per program and re-reads the
     cached context for each pair.
   - Raising this to 5 tokens per program cut p99 TTFT from 1.28 s to 1.06 s and added 2% throughput.

3. **Data parallelism beats tensor parallelism for a model that fits on one GPU.**
   - dp2 reached 706.6 tok/s against tp2's 667.1, with a lower p99 TTFT (1.28 vs. 1.48 s).
   - Tensor parallelism pays 56 all-reduces per decode step over PCIe.
   - With fp16 weights, tp2 narrowly won (588 vs. 566 tok/s). Int8 halves the bytes TP saves, while the communication
     cost stays the same.

4. **Int8 preserves quality; int4 does not.** On 300 GSM8K training questions (used in v4–v7):
   - GPTQ-Int8 matched fp16 (0.677).
   - AWQ-int4 lost 3.0 points and GPTQ-int4 lost 6.7.
   - The 50 DEV questions alone could not distinguish them.

5. **Speculative decoding hurts at high concurrency.** At 32 in flight, n-gram speculation ran at about 200 tok/s
   against 350 without it, because a full batch has no spare compute to verify drafts. At concurrency 1 it helps
   slightly (55 vs. 51 tok/s).

6. **A microbenchmark must time what the server runs, the way the server runs it.** A decode launch the first tuner
   timed as 1.7× faster changed end-to-end throughput by 0%. Two errors stacked:
   - The tuner timed host-side Python along with the kernel.
   - Later, GPU-only timing still measured the stock configuration first, while GPU clocks were ramping up.

   With CUDA-graph replay and a proper warm-up, the best decode launch is the stock one (1.00×).

7. **The CPU is not the bottleneck.** Four CPU-side changes all landed within ±2%, which is noise: disabling stats
   logging, async scheduling, a larger stream interval, and a single API server. Two other changes were clearly worse:
   - Full CUDA graphs for mixed steps were 22% slower, because vLLM pads mixed batches and runs prefill steps beyond
     the capture size without graphs.
   - Removing Qwen's default repetition penalty was 5% slower and changed 45% of the answers.

8. **Session-to-session variance (~5%) is as large as a single optimization.** Every configuration that ran unchanged
   in both v5 and v6 was 4–6% slower in v6. That alone explains 24.25× vs. 22.6×. Only gains well above 5% are reliably
   visible in a single submission.

9. **Plausible scheduling ideas can lose.**
   - Shortest-prefill-first scheduling raised p99 TTFT on every GPU layout.
   - A larger prefill tile (`BLOCK_M=64`) at default launch parameters was 3.5× slower.

10. **Decode attention is about half of a decode step.**
    - vLLM's stock decode attention takes 1.3 ms per layer for 32 sequences. Over 28 layers that is about 36 ms of a
      78 ms step.
    - Weight reads at full bandwidth account for only about 12%.
    - The rest is prefill chunks in mixed steps, sampling over a 152k-token vocabulary, normalization and rotary
      embeddings, and launch gaps.

11. **Exact cascade attention did not pay off as a wrapper.** Each decode step re-reads the shared system prompt once
    per running request, which is 85–90% of every request's context.
    - Reading the prefix once per step and merging with an exact log-sum-exp was verified on the T4 (relative error
      1.4e-4, inside CUDA graphs).
    - The extra GPU operations per layer cost more than the reads they saved: −44% end to end.
    - To pay off on this hardware, the technique has to live inside the attention kernel.

## 6. Engineering decisions

| Decision | Rationale |
|---|---|
| **Data parallel over tensor parallel** | Measured higher throughput and lower TTFT. No inter-GPU traffic over PCIe, and each engine absorbs only half of every arrival burst. |
| **GPTQ-Int8 over int4** | int4 was 3–4% faster but lost 3–7 accuracy points. A 4-point drop on a 100-question split scores zero, so quality was not traded for speed. |
| **Accuracy, not answer agreement, as the quality signal** | At ~50% accuracy, two equally accurate models disagree often. Int8 agreed with fp16 on only ~84% of test answers yet scored the same. |
| **Patch the engine behind switches** | The attention patch is anchored and idempotent, and skipped if vLLM's source does not match. Every setting is an environment variable, so each rung runs stock vLLM unless it opts in. |
| **Tune on the target hardware and verify numerics there** | `tune_attn.py` calls vLLM's own attention function with this workload's shapes on the T4. Any launch whose output differs from the stock kernel (relative error > 2e-2) is discarded. |
| **Warm up without touching the benchmark** | Warm-up uses the system prompt with DEV questions. The harness's option to pre-cache all 300 benchmark prompts was deliberately not used. |
| **Throughput ranks, TTFT gates** | A change must beat the current best by more than 2%. Ranking failing configurations by lowest TTFT is what adopted speculative decoding at half the throughput in v1. |
| **Submission safety net** | Each candidate runs on a fresh server and is accepted only at p99 TTFT ≤ 1.35 s. Otherwise the fastest attempt under 1.5 s is kept, with a known-good configuration as the last resort. v2 scored zero by missing the limit by 0.002 s on a single attempt. |
| **`QUICK` mode** | Rungs that lost in earlier full runs are skipped, and their measured numbers are tabled in the notebook. Run All takes about 2–2.5 h instead of about 5 h. |
| **Submit the best-measured notebook, not the newest** | v6–v8 produced no gain beyond session noise, so the final submission is the v5 notebook, with every later experiment recorded in its attempt log. |
| **Correctness tests that can fail** | Cascade attention was checked against a CPU reference of the kernel's split-KV arithmetic. Deliberately broken merges gave 12% and 77% error, against 0.01% for the real implementation. |

## 7. Rules compliance

- **Models.** Only `Qwen/Qwen2.5-1.5B-Instruct` and Qwen's own AWQ/GPTQ quantizations of the same weights are served.
  A 0.5B model appears only as a speculative-decoding draft (rung 2.5), where every token is verified by the 1.5B
  model. No fine-tuning, no other models, no external APIs.
- **Hardware and internet.** Kaggle GPU T4 ×2. Internet is used only to install `vllm==0.34.0` and to download the
  allowed weights.
  - The GSM8K accuracy check used in v4–v7 downloads a dataset, so it is disabled in the final notebook
    (`USE_GSM8K = False`).
  - Quantized configurations are instead gated on DEV accuracy ≥ baseline − 0.02.
- **Harness, workload, sampling, prompts.** `bench.py` and `baseline_server.py` are byte-for-byte the starter's. Every
  measurement goes through `bench.run_workload`, and every test answer through `bench.run_answers` at temperature 0
  with the starter's prompt.
- **No hardcoding.** `tok_s`, `ttft_p99_s` and all answers in `submission.csv` are produced by the run itself.
- **One change at a time, every attempt recorded.** Each rung changes one thing. All attempts, including failures and
  rungs skipped in `QUICK` mode, are tabled in the notebook.

## 8. Reproducing the results

1. On Kaggle, open `llm-inference-sprint.ipynb` and set **Accelerator → GPU T4 ×2** and **Internet → On**.
2. Attach the competition data (`workload.jsonl`, `test.csv`, `dev.csv`).
3. Run **Save Version → Save & Run All** (about 2–2.5 h). The notebook writes `submission.csv` and prints a
   `SUBMITTED: … tok_s=… ttft_p99_s=…` line.

Notes:
- `vllm==0.34.0` is pinned because newer releases may drop T4 support, and because the attention patch is anchored to
  that version's source.
- Set `QUICK = False` in the configuration cell to run every rung of the ladder (about 5 h).
- Expect about ±5% variation between Kaggle sessions (finding 8).

## 9. Repository layout

| Path | Description |
|---|---|
| `llm-inference-sprint.ipynb` | The solution notebook (the 24.25× run, with outputs): predictions, optimization ladder, TP vs. replicas, attention tuner, throughput–latency curve, submission, incident drill and scaling memo |
| `llm-inference-sprint-2026-starter.ipynb` | The organizers' starter notebook (not tracked) |
| `data/` | Competition data (not tracked) |

## 10. Limitations and future work

The measurements point to one dominant cost: decode attention, about half of every decode step, most of it spent
re-reading the shared system prompt. In order of expected value:

1. **A fused cascade-attention kernel.** The exact shared-prefix math from finding 11, implemented inside the Triton
   attention kernel, so that the prefix is read once per step with no extra launches.
2. **Profile the remaining ~40% of the decode step.** Use vLLM's torch profiler to separate prefill chunks, sampling
   and launch gaps before optimizing any of them.
3. **An alternative engine with Turing-specific kernels**, such as LMDeploy TurboMind. First confirm that it emits the
   `stream_options.include_usage` chunk the harness counts tokens from.

Any future result should be read against the ~5% session-to-session variation measured on Kaggle.
