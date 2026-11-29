# SWA hierarchy execution optimizations

## Compiled local attention

`model/local_attention.py` compiles FlexAttention and the RoPE rotation with `dynamic=True`; one graph serves every sequence length. Coarse lengths drift with the sampled emission policy, so static graphs (one per shape) eventually exhaust dynamo's recompile limit, which `fullgraph=True` turns into an aborting error. Dynamic compilation also donates the backward's saved buffers, so callers must not use `retain_graph=True`; training calls `backward()` once per update.

Measured on the mixer alone (ALiBi, window 128, width 64, two heads, batch 8, forward and backward, lengths 1,024–8,192 in one pass): the first pass cost 36.4 s of one-time compilation, then every length ran in **3.9–4.9 ms** at **0.30 GiB** peak. The eager FlexAttention reference path is not a realistic no-compile alternative: 72–213 ms per call and 29.8 GiB at 8,192. Sixteen hierarchy lengths plus six separately constructed mixers compiled three attention graphs in total. Records: `runs/profile-swa-varying-shapes/`. Tests raise dynamo's compile budget for their many in-process models ([conftest](../tests/conftest.py)); a training process keeps the default.

## Full-stage replay

`AttentionBackboneGraphs` replays whole captured fine and coarse stages, including each captured shape's block masks and graph pool. The cache is **bounded and non-evicting**: a shape admitted at its second occurrence keeps its graph for the run, and once the cache is full any further shape runs on the ordinary compiled path. Coarse replay holds two shapes by default; `--coarse-graph-cache 0` keeps only fine-stage replay and `--no-cuda-graph-backbone` disables both. `clear()` synchronizes before releasing pools.

Eviction was the likely source of a real failure and was removed. `make_graphed_callables` retains reference cycles on this torch build, so a graph deleted from the cache stays alive until a cyclic collection; destroying it then frees a private graph pool that queued kernels may still reference. PG19 hierarchy runs died with `CUDA error: an illegal memory access` after 500–32,000 updates with a two-shape evicting cache, while a GC-disabled run survived longer but leaked 22.7 GiB of pools until OOM; the causal chain is supported by those experiments but was not proven kernel-by-kernel. The bounded non-evicting cache removes graph destruction during training and is bounded in *count*, not bytes: admitted shapes keep their pools even after the policy drifts away from them, so coarse replay can effectively stop after the first few hundred steps. `--coarse-graph-cache 0` (fixed-shape fine replay only) avoids coarse pools altogether; the tradeoff is that uncached shapes run the ordinary compiled path.

| Workload | Replay off | Replay on | Reserved, off → on |
|---|---:|---:|---:|
| WikiText 2,048; baseline `[2]`, B32 | 15.5 ms | **7.2 ms** | 0.55 → 0.69 GiB |
| WikiText 2,048; hierarchy `[1,1]`, B32, G8 | 56.5 ms | **29.8 ms** | 2.88 → 3.55 GiB |
| PG19 32,768; baseline `[2]` (profiled), B8 | 21.6 ms | **10.1 ms** | 1.85 → 2.31 GiB |
| PG19 32,768; hierarchy `[1,1]`, B8, microbatch 4, G8 | 135.1 ms | **48.6 ms** | 4.51 → 5.22 GiB |

Profiles come from [profile_attention_replay.py](../experiments/profile_attention_replay.py) and live under `runs/profile-swa-replay/`. They were taken with fixed masks and the earlier evicting cache, so absolute timings may move slightly; the replay speedup holds for cached shapes.

## Inference throughput

`experiments/profile_attention_inference.py` measures forward-only prefill and autoregressive generation for a baseline and a hierarchy checkpoint, using the deterministic 0.5 gate threshold for the hierarchy. Measured on PG19 (31 GiB RTX 5090, bf16, compiled readout):

| Measurement | Baseline `[4]` | Hierarchy `[2,2]` |
|---|---:|---:|
| Prefill, batch 8 × 32,768 bytes | 6.1 ms (**43.1 MB/s**) | 9.6 ms (**27.3 MB/s**) |
| Decode, ~1 KB prefix, 128-byte buckets | 6.2 ms/byte (**~161 B/s**) | 9.9 ms/byte (**~101 B/s**) |

Generation recomputes the whole prefix for every byte (no KV cache), so throughput falls with prefix length; the prefill figure is the realistic batch path. Decoding without bucketing triggers multi-second recompilations whenever a new length or stride reaches the compiled readout/FlexAttention paths — observed for both models (baseline 7.5 s at one bucket transition; hierarchy 2.3–2.6 s in a short unbucketed loop). Bucketing to 128-byte lengths amortizes those, but production decoding needs per-bucket mask caching and an incremental decode cache; the figures above are therefore recompute-prefix lower bounds on steady-state decode speed, and the apparent >1000× gap from naive decoding is compile churn rather than model compute. Records: `runs/profile-inference/`.

## Microbatching

`--microbatch-size` splits windows into forward/backward chunks that keep all trajectories together and take one optimizer step per batch. Each chunk's loss is weighted by its fraction of the batch, and accumulated gradients are cloned before the next chunk because replay buffers can overwrite returned gradient views. Partial batches and validation use eager stages. [backward_microbatch](../experiments/microbatch.py) · [test](../tests/test_microbatch.py)

## PG19 batch and emission profiling

Measured with `profile-attention-pg19.sh` at 32,768 bytes, batch 8, eight routes, replay on, doubled depths, random tokens and fixed masks: baseline `[4]` full batch 16.7 ms (0.92 GiB allocated / 3.31 reserved); hierarchy `[2,2]` full batch with sampled masks 55.8 ms (6.45 / 11.75); hierarchy at 100 % emission 117.2 ms (9.65 / 22.65, 7.9 GiB free) and microbatch 4 at 100 % emission 118.6 ms (5.23 / 11.42). Full batch fits both sampled and worst-case emission, and microbatching is not faster at this size. A sampled microbatch-4 measurement of 130.8 ms exceeded its own full-emission counterpart and is treated as an outlier. Masks are fixed per measurement; training resamples boundaries, so coarse graph shapes vary and can pay capture costs beyond these numbers. Records: `runs/profile-attention-pg19/`.

## Learning-rate groups

`--gate-lr-multiplier` (default 0.1) trains emission-gate parameters at a fraction of the model rate. `--tokenizer-lr-multiplier M` instead slows the whole tokenizer group (fine embedding, fine stage, gate, pooling with its normalization, and fusion) to `M` times the coarse stage and readout rate; it includes the gate, so the gate multiplier must be 1. Both apply under constant and cosine schedules and are recorded in `config.json` and the training log.

WikiText attention presets default to constant LR 1e-3; the PG19 queue trains two epochs with cosine decay from 1e-3. Presets default to sign-aware efficiency modulation at temperature 8. The one-epoch WikiText comparisons below were run at temperature 4 (undertrained; indicative only): gate 0.1× PPL 4.91, emission 52 %; tokenizer 0.25× PPL 6.08, emission 41 % (still descending at epoch end); uniform 1e-3 PPL 5.78, emission 32 % (converged). Records: `runs/wikitext-swa-*`.
