# LLM Inference Sprint 2026: 24.2× faster serving on 2× T4

My solution to the Kaggle competition **LLM Inference Sprint 2026**. The task was to serve Qwen2.5-1.5B-Instruct
on two T4 GPUs as fast as possible without making its answers worse. The final configuration produces
**727.4 output tokens/s (24.2× the baseline)** with a p99 time-to-first-token of **1.095 s**, at the same accuracy
as the baseline.

| | Baseline | This solution |
|---|---|---|
| Server | Hugging Face `generate()`, one request at a time | vLLM 0.34, two data-parallel engines |
| Weights | fp16 | GPTQ-Int8 (same accuracy, measured) |
| Output tokens/s (300 requests, 32 in flight) | 30.0 (reference) | **727.4** |
| p99 time-to-first-token | – | **1.095 s** (limit 1.5 s) |
| Score | 1.0× | **24.2×** |

## 1. Problem statement

A support chatbot runs on **Qwen2.5-1.5B-Instruct** behind a deliberately naive server: Hugging Face
`generate()`, one request at a time, recomputing a shared **1,436-token system prompt** for every user. The
hardware is a Kaggle notebook with **two NVIDIA T4s** (16 GB each, compute capability 7.5).

**Workload.** 300 chat requests that all share the system prompt, sent with 32 in flight. User turns run from a few
tokens up to ~560, and replies average ~79 tokens. Throughput and latency are measured by the organizers' harness
(`bench.py`), which may not be modified.

**Score** = output tokens/s ÷ 30.0. It counts only if both conditions hold:

| Condition | Limit |
|---|---|
| p99 time-to-first-token (TTFT) | ≤ 1.5 s |
| Accuracy on 100 hidden test questions per leaderboard split (greedy, last number must match) | ≥ baseline − 0.04 |

Grades are Pass at 5×, Good at 10× and Excellent at 20×. The hosts re-run top notebooks, and a re-run that comes
in more than 15% below the submitted throughput replaces the submitted numbers.

**What makes it hard.** A modern engine with default settings already gives a big speedup, but its p99 TTFT
fails the limit (2.28 s here). Getting past 20× requires knowing where the time goes on a T4: prefill vs.
decode, the attention kernel, the CPU, and how requests are scheduled.

## 2. Solution

The final server:

```bash
VLLM_PREFILL_BLOCK_M=32 VLLM_T4_2D_TILE=64 VLLM_T4_2D_WARPS=8 VLLM_T4_2D_STAGES=2 \
vllm serve Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8 --dtype half \
    --served-model-name Qwen/Qwen2.5-1.5B-Instruct --data-parallel-size 2
```

It combines five things:

1. **vLLM V1 engine.** Continuous batching and a paged KV cache, with **prefix caching** (the shared system
   prompt is computed once and reused) and chunked prefill.
2. **Data parallelism.** One full model copy per T4, with vLLM balancing requests across the two engines (and
   two API-server processes).
3. **GPTQ-Int8 weights.** Half the weight bytes per decode step. Quality was checked on 300 GSM8K questions,
   where int8 matched fp16 exactly (0.677 vs 0.677).
4. **A patched attention kernel.** vLLM's Triton attention is the only usable backend on a T4. The notebook
   patches its launch so the prefill path processes 5 query tokens per program instead of 2, with a tile size,
   warp count and pipeline depth chosen by a tuner that runs on the T4 itself. All of it is switched on by
   environment variables; unset, the kernel is stock vLLM.
5. **A measured warm-up** before the benchmark starts: the shared system prompt with DEV questions as user turns,
   never the benchmark's own requests.

## 3. Approach

The notebook is an **optimization ladder**. Each rung changes one thing, launches a fresh server, measures it
with the unmodified harness (300 requests, 32 in flight), checks quality, records the result, and keeps the
change only if the numbers say so.

| Rung | What is tested |
|---|---|
| 1 | Baseline: HF `generate()`, one request at a time |
| 2.1 | vLLM default: continuous batching, PagedAttention, prefix caching, chunked prefill |
| 2.2 | Prefix caching off, to measure its value |
| 2.3 | Token budget per step, async scheduling, stream interval, attention backend |
| 2.4 | Weight quantization (AWQ int4, GPTQ int4/int8) and KV-cache quantization (fp8, int8) |
| 2.5 | Speculative decoding (n-gram, 0.5B draft model) at 32 and 1 in flight |
| 2.6 | Two GPUs: tensor parallel vs. data parallel vs. two replicas behind a router |
| 2.6b–c | CPU-side flags on two GPUs; shortest-prefill-first scheduling |
| 2.6d | Prefill tile patch to vLLM's Triton attention (`BLOCK_M` 32 / 64) |
| 2.6e | Attention launch tuned on the T4 (decode path, then mixed prefill+decode path) |
| 2.7 | Final setup: repeated runs, per-request-kind breakdown, throughput-vs-latency sweep |
| 3 | Submission, with a TTFT safety margin and fallback candidates |
| 4–5 | Incident drill (diagnosing a TTFT regression) and a memo on serving a 70B model at 100× the traffic |

**Gates a rung must pass to be adopted:**

- **Speed:** more than 2% higher tok/s than the current best (run-to-run noise is ~2–5%).
- **Latency:** p99 TTFT ≤ 1.2 s during the ladder, a margin under the 1.5 s limit for the hosts' re-run.
- **Quality:** DEV accuracy ≥ baseline − 0.04. Any change that alters numerics (quantization, kernel changes
  that freeze choices, sampling) must also hold **GSM8K accuracy within 1.5 points of fp16** on 300 *train*
  questions. Those are public, labelled, the same kind of question as the test set, and disjoint from it.

## 4. Results (v5 run)

First-pass numbers, measured by `bench.run_workload` on Kaggle 2× T4. Speedup is tok/s ÷ 30.

| Config | tok/s | Speedup | p99 TTFT (s) | GSM8K-train acc |
|---|---|---|---|---|
| Baseline (HF, 1 at a time) | 28.6 | 1.0× | 0.44 | – |
| vLLM default, 1 GPU, fp16 | 374.7 | 12.5× | 2.28 ✗ | 0.677 |
| + GPTQ-Int8 | 412.4 | 13.7× | 2.44 ✗ | 0.677 |
| int8, tensor parallel (tp2) | 667.1 | 22.2× | 1.48 | 0.680 |
| int8, data parallel (dp2) | 706.6 | 23.6× | 1.28 | 0.690 |
| + prefill tile `BLOCK_M=32` | 720.7 | 24.0× | 1.06 | 0.687 |
| + tuned decode launch | 720.3 | 24.0× | 1.07 | 0.677 |
| + tuned mixed launch | 726.6 | 24.2× | 1.03 | 0.673 |
| **Submitted (fresh server)** | **727.4** | **24.2×** | **1.095** | – |

Submission history:

| Version | Score | What changed |
|---|---|---|
| v1 | 12.4× | First full ladder. A selection bug picked n-gram speculative decoding. |
| v2 | 0 | 2 GPUs without speculation reached 19.6×, but p99 TTFT was 1.502 s, 0.002 s over the limit. |
| v4 | 23.1× | GPTQ-Int8, data parallel, prefill tile patch, submission safety net. |
| v5 | **24.2×** | Attention launch tuned on the T4. |

## 5. Key findings

1. **Prefix caching is the single biggest lever.** Without it, every request recomputes the 1,436-token system
   prompt: 109 tok/s and a p99 TTFT of 17.6 s, versus 351 tok/s and 2.4 s with it (same session).
2. **On a T4, the p99 TTFT is set by prefill of the users' own turns.** Every first pass is slower and has about
   twice the p99 TTFT of a repeat pass, where those turns are already cached. Warm-up didn't change the first
   pass, so the gap isn't cold kernels. vLLM's Triton prefill path on this GPU costs ~0.5 ms per token against
   the 1.4k-token cached prefix. With Qwen's 6 query heads per KV head, the stock kernel packs only 2 query tokens
   per program and re-reads the cached context for each pair. Raising that to 5 tokens per program cut p99 TTFT
   from 1.28 s to 1.06 s and added 2% throughput.
3. **Two GPUs: data parallel beats tensor parallel** for a 1.5B model. dp2 reached 706.6 tok/s against tp2's
   667.1, and lower TTFT (1.28 vs 1.48 s). Tensor parallelism pays 56 all-reduces per step over PCIe for a model
   that fits on one card.
4. **Int8 holds quality and int4 does not.** On 300 GSM8K questions, GPTQ-Int8 matched fp16 exactly (0.677),
   while AWQ-int4 lost 3.0 points and GPTQ-int4 lost 6.7. The 50 DEV questions alone could not tell them apart.
5. **Speculative decoding hurts at 32 in flight.** n-gram speculation ran at ~200 tok/s versus ~350 without it
   on one GPU. At concurrency 1 it helps slightly (55 vs 51 tok/s). A full batch has no spare compute to verify
   drafts with.
6. **The attention kernel is no longer the bottleneck.** A decode launch the tuner timed 1.7× faster in isolation
   changed full-workload throughput by 0%. The tuner's per-call times turned out to be mostly host-side Python:
   1.84 ms per call × 28 layers is more than the whole 33 ms decode step. The evidence now points at the
   CPU. Kaggle gives the notebook a few shared vCPUs, and repeat passes (almost all pure decode steps, replayed as
   one CUDA graph) run ~10% faster than first passes.
7. **Scheduling tricks that sound right can lose.** Shortest-prefill-first scheduling (via a router setting
   vLLM's request priority) raised p99 TTFT on every layout. A larger prefill tile (`BLOCK_M=64`) at default
   launch parameters was 3.5× slower.

## 6. Engineering decisions

- **Data parallel over tensor parallel.** Measured faster and lower-latency. Each engine also takes only half of
  each burst of arrivals.
- **GPTQ-Int8, not int4.** int4 was ~3–4% faster than int8 on one GPU (v4 run), but failed the GSM8K gate by 3–7
  points. A 4-point drop on a 100-question split scores 0, so the quality gate was not negotiable.
- **Quality judged on accuracy, not answer agreement.** At ~50% accuracy, two equally accurate models disagree on
  many answers (int8 agreed with fp16 on only ~84% of test answers yet scored the same). GSM8K-train accuracy is a
  larger, labelled check than the 50 DEV questions.
- **Patch the engine, behind a switch.** The prefill tile change and the launch tuning are applied to the
  installed vLLM with an anchored, idempotent source patch. Every knob is an environment variable, so each rung
  runs stock vLLM unless it opts in, and the patch is skipped safely if the source does not match.
- **Tune on the real hardware, and verify numerics there.** `tune_attn.py` calls vLLM's own attention function
  with this workload's shapes on the T4, times each launch configuration, and discards any whose output differs
  from the stock kernel (relative error > 2e-2).
- **Warm up without touching the benchmark.** The warm-up uses the shared system prompt with DEV questions as user
  turns. It never sends the benchmark's requests, so none of the measured prompts is cached in advance. (The
  harness exposes a `warmup` argument that could pre-cache all 300 prompts; I didn't use it.)
- **One change at a time, with a noise bar.** A change must beat the current best by more than 2% to be adopted.
  Rankings are by throughput. TTFT is handled as a gate, not a tiebreaker (v1 ranked failing configs by lowest
  TTFT, and that rule is what adopted speculative decoding at half the throughput).
- **A submission safety net.** Each candidate is measured on a fresh server and accepted only at p99 TTFT
  ≤ 1.35 s. Otherwise the fastest attempt under 1.5 s is kept, with a known-good configuration as the last
  resort. (v2 scored 0 by missing the limit by 0.002 s on a single attempt.)
- **`QUICK` mode.** Rungs that lost in earlier full runs are skipped (their numbers are recorded above), so
  Run All takes ~2 h instead of ~5 h.

## 7. How to run

1. On Kaggle, open `llm-inference-sprint-2026-solution.ipynb` and set **Accelerator → GPU T4 ×2** and
   **Internet → On**.
2. Attach the dataset `natnaelyohanes/llm-inference-sprint-2026-data` (or the competition data).
3. Click **Save Version → Save & Run All**. It writes `submission.csv` and prints a
   `SUBMITTED: … tok_s=… ttft_p99_s=…` line.

The notebook installs `vllm==0.34.0`. The version is pinned because newer releases may drop T4 support, and
because the kernel patch is anchored to that version's source. `bench.py` is the organizers' harness and is never
edited. Set `QUICK = False` in the configuration cell to run every rung of the ladder.

## 8. Repository layout

| Path | What it is |
|---|---|
| `llm-inference-sprint-2026-solution.ipynb` | The solution: ladder, tuner, submission, incident drill and 70B memo |
| `llm-inference-sprint-2026-starter.ipynb` | The organizers' starter notebook (baseline server, harness, submission builder) |
| `data/` (not tracked) | Competition data: `workload.jsonl`, `test.csv`, `dev.csv` |

## 9. Next steps

The evidence in finding 6 says the remaining cost is CPU work in the serving loop, not GPU kernels. The next
version tests that directly, one change at a time:

- Full CUDA graphs for mixed prefill+decode steps. The Triton backend supports this; vLLM's default mode replays
  graphs only for pure decode steps.
- Turning off per-step stats logging, and async scheduling.
- Fewer streaming events and fewer API-server processes.

Each will be adopted only if the full benchmark shows the gain.
