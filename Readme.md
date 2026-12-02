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
| `results (1)/` | Output of the v2 run, same layout |
| `results (2)/` | Output of the v4 run (23.1×, submitted), plus the notebook that produced it |

## How to run

1. On Kaggle, open the solution notebook and set **Accelerator → GPU T4 ×2** and **Internet → On**.
2. Attach the dataset `natnaelyohanes/llm-inference-sprint-2026-data` (or the competition data).
3. Click **Save Version → Save & Run All**. The run takes about 1.5–2 hours with `QUICK = True` (the default), or about 5 hours with every rung. It writes `submission.csv` and prints a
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
| 2.6c | Shortest-prefill-first scheduling (router-set priority) on tp2, dp2 and 2 replicas; budget re-check |
| 2.6d | Prefill-tile patch to vLLM's Triton attention (`BLOCK_M` 32 / 64 on the prefill path) |
| 2.6e | Attention kernel launch tuned on the T4 by `tune_attn.py` (decode split-KV path, then the mixed path) |
| 2.7 | Final config: repeated runs, per-request-kind breakdown, throughput-vs-latency sweep |

The checks a config must pass to be adopted:

- **Latency:** p99 TTFT ≤ 1.2 s. This keeps a margin under the 1.5 s limit, because the hosts re-run the notebook.
- **Quality:** DEV accuracy ≥ baseline − 0.04.
- **Quantization:** quantized configs also need DEV accuracy ≥ baseline − 0.02, and GSM8K-train accuracy within
  1.5 points of the fp16 server (300 questions).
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
2. **A tight TTFT tail.** Every config's second pass was ~20% faster, with about half the p99 TTFT. v2 showed why
   (see below).

### v2: scored 0 (588.8 tok/s, p99 TTFT 1.502 s)

These are first-run numbers from `results (1)/results.csv`.

| Config | tok/s | tok/s (run 2) | p99 TTFT (s) | DEV acc |
|---|---|---|---|---|
| vLLM default (1 GPU) | 350.8 | 419.8 | 2.44 | 0.48 |
| GPTQ int4 | 406.1 | 500.7 | 2.47 | 0.52 (test agreement 0.52) |
| GPTQ int8 | 387.1 | 479.7 | 2.54 | 0.52 (test agreement 0.83) |
| INT8 KV cache | 348.5 | 415.0 | 2.44 | 0.42 |
| 2 GPUs, tensor parallel (tp2) | 588.0 | 695.1 | 1.33 | 0.48 |
| 2 GPUs, data parallel (dp2) | 565.8 | 607.0 | 1.32 | 0.46 |
| tp2 + budget / overhead flags | 584–590 | ~690 | 1.47–1.50 | 0.48 |
| **Submitted:** tp2 | **588.8** | – | **1.502** | – |

- **The fix worked.** Without speculation, two GPUs reached **19.6×**.
- **The TTFT tail missed by 0.002 s**, and the submission cell made one attempt with no fallback.
- **Quantization was rejected.** Every quantized config agreed with the fp16 answers on at most 83% of the test
  questions, far below the 97% bar.
- **The warm-up did not change first-run TTFT** (2.24 → 2.44 s on one GPU), so the tail is not kernel warm-up. It
  is the prefill of the workload's own user turns. On a T4, vLLM's only usable attention kernel (Triton;
  FlashAttention and FlashInfer reject sm75) costs ~0.5 ms per prefilled token against the 1.4k-token cached
  prefix. The 32 requests that arrive at t=0 carry ~3.6k uncached tokens. Under first-come-first-served, about half
  of them wait for nearly all of that.

### v3 + v4: submitted, 23.1× (692.4 tok/s, p99 TTFT 1.093 s)

These are first-run numbers from `results (2)/results.csv`. The notebook that produced them is saved as
`results (2)/solution_v4_submitted_23x.ipynb`.

| Config | tok/s | p99 TTFT (s) | GSM8K-train acc (fp16 = 0.677) |
|---|---|---|---|
| vLLM default (1 GPU, fp16) | 360.3 | 2.28 | 0.677 |
| AWQ int4 / GPTQ int4 | 409.1 / 416.0 | 2.43 / 2.47 | 0.647 / 0.610 (rejected) |
| GPTQ int8 | 398.7 | 2.49 | 0.680 (adopted) |
| int8, tp2 / dp2 | 644.9 / 679.2 | 1.50 / 1.47 | 0.683 / 0.690 |
| Shortest-prefill-first (tp2 / dp2 / replicas2) | 647.6 / 673.0 / 674.5 | 1.53 / 1.68 / 1.62 | – |
| int8, dp2, prefill `BLOCK_M=32` | 697.1 | 1.23 | 0.693 |
| int8, dp2, prefill `BLOCK_M=64` | 199.3 | 7.38 | – |
| **Submitted:** int8, dp2, `BLOCK_M=32` | **692.4** | **1.093** | – |

- **GPTQ-int8 held quality and made every config faster.** Measured on GSM8K, its accuracy matched fp16, while
  both int4 models lost 3–7 points.
- **The prefill-tile patch gained +2.6% tok/s and −0.23 s of TTFT.** `BLOCK_M=64` at Triton's default launch
  parameters was 3.5× slower.
- **Shortest-prefill-first did not help.** p99 TTFT went up on every layout.

### v5: this notebook, not yet measured

- **Where the time goes.** In the v4 sweep, each extra sequence adds ~2 ms to a decode step per GPU. That cost
  tracks attention work per GPU (sequences × KV heads), in every layout. One sequence's KV per step is ~46 MB,
  ~0.15 ms of T4 bandwidth, so decode attention runs ~10× below the hardware.
- **Why.** vLLM 0.34 hand-tunes this kernel's launch (tile, `num_warps`, `num_stages`, split-KV segments) only
  for AMD RDNA GPUs. On NVIDIA every launch uses Triton's defaults.
- **What v5 does.** It extends the kernel patch so every launch knob of both paths can be set by environment
  variable. Then `tune_attn.py` times 81 decode and 54 mixed configurations of vLLM's own kernel on the T4, with
  this workload's shapes, and rejects any whose output differs from the stock kernel. Rung **2.6e** applies the
  winners, each kept only if the full benchmark agrees.
- **How it was checked here.** The tuner harness ran against a PyTorch reference with an injected bug, which its
  correctness check caught. The patched vLLM wrapper ran with its two kernels stubbed, and every launch parameter,
  grid and scratch-buffer view came out as intended. The real speed-up only shows on the T4.
- **`QUICK`.** Now also skips the int4 models, shortest-prefill-first and `BLOCK_M=64`. Run All takes
  ~1.5–2 h.

### Earlier changes (v3, v4)

- **2.6d, a prefill-tile patch to vLLM.** With 6 query heads per KV head, the stock Triton kernel puts only 2
  query tokens in each program on the prefill/mixed path, so each program re-reads the ~1.5k-token cached
  context. The notebook patches the installed vLLM to use `BLOCK_M=32` or `64` (5 or 10 tokens per program) on
  that path only, switched on per rung with `VLLM_PREFILL_BLOCK_M`. Pure decode is untouched. This targets the
  ~18% throughput gap between first and warm passes, and the TTFT tail. Before shipping, the patch was applied to
  the real v0.34.0 source and compiled, and the kernel's block-to-sequence mapping was simulated on 3,000 random
  mixed batches with exact coverage.
- **Quantization judged on accuracy, not agreement.** 300 GSM8K *train* questions (public, disjoint from the test
  set). A quantized config must stay within 1.5 points of fp16, with DEV ≥ baseline − 0.02.
- **`QUICK = True`.** Skips rungs that lost in both earlier full runs. Run All takes ~2–2.5 h.
- **2.6c, shortest-prefill-first scheduling.** The router in front of vLLM sets each request's `priority` from its
  uncached prompt size, and vLLM runs `--scheduling-policy priority`. The ~25 short requests in a burst get their
  first token in the first step, and only the few long context requests (200–530 tokens) wait. It is the same
  work in a different order, so tok/s should stay at ~590 while p99 TTFT drops.
- **Submission safety net.** Each candidate is measured on a fresh server and accepted only at p99 TTFT ≤ 1.35 s,
  leaving margin for the hosts' re-run. Otherwise the fastest attempt under 1.5 s is kept. The last-resort
  candidate is the v1 configuration (373 tok/s), which passed at 1.27–1.29 s in two sessions.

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
