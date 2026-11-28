# Hierarchy training optimizations

## Work shared across trajectories

- **Byte backbone and gate.** Run the fine GDN once per input window and project its gate logits once. Broadcast these across trajectories and draw independent boundaries. Coarse GDN states and byte losses depend on the sampled route. [Model](../model/hierarchy.py)
- **Interval pooling.** Compute mean-pooled intervals by subtracting prefix sums at their endpoints. For channel-wise attention, project the shared byte states before expanding across routes, then use segmented maxima and sums for each interval’s softmax. Both methods process completed intervals in batches. [Pooling](../model/pooling.py)
- **Alignment and routing credit.** Cumulative boundary counts index the latest forecast at each byte. For leave-one-out REINFORCE, center the byte costs across routes before accumulating future costs. Linearity gives the same advantages and avoids subtracting nearly equal long sums. Undiscounted credit uses a reverse cumulative sum. Discounted credit combines spans of doubling length. [Routing and alignment](../model/hierarchy.py)

## GDN hierarchy compilation and replay

| Region | Standard training behavior | Control |
|---|---|---|
| Byte readout and loss | Compile the projection and cross-entropy together. Shift byte targets so the large logits tensor stays contiguous. | `--no-compile` selects eager execution. |
| Byte GDN | Replay forward and backward at the full training batch shape. | `--no-cuda-graph-backbone` disables byte replay and turns off coarse replay by default. |
| Coarse GDN | Pack each window–trajectory pair as a sequence. Right-pad the longest sequence to a multiple of 256 tokens. Replay recurring padded shapes at each coarse scale. | `--coarse-graph-cache N` sets the maximum shapes per scale. Default 2 with byte replay. Use 1 to reduce VRAM or 0 for eager coarse layers. |

Gate sampling and pooling run on each batch. Only the GDN operations are captured for replay. Each coarse scale tracks its last 32 shapes and admits a recurring shape when space is available. A full cache can replace a shape absent from that history. Each capture has a private GPU memory pool and reads the current optimizer-updated weights. Validation and partial training batches use the ordinary backbones. [Graph implementation](../experiments/backbone_graph.py) · [Training loop](../experiments/experiment.py)

## Measured effect of coarse replay

RTX 5090, BF16, trained WikiText cosine-loss hierarchy with two fine and two coarse layers, width 64, two heads, channel-wise interval attention and concatenated readout. Each step used eight 8,192-byte windows and eight trajectories per window. Both configurations used byte-backbone replay, compiled readout and standard AdamW. Timings cover forward, backward and optimizer update across 36 matched pairs after warmup.

| Measurement | Eager coarse GDN | Replayed coarse GDN |
|---|---:|---:|
| Median step | 129.0 ms | 40.0 ms |
| Mean step | 120.7 ms | 38.3 ms |
| Peak reserved VRAM | 4.60 GiB | 6.17 GiB |

Coarse replay gave a **3.2× median step speedup** for this workload. The two recurring padded lengths, 2,048 and 2,304, took 0.21 s and 0.31 s to capture. A separate deterministic comparison matched boundaries, logits, losses and all 84 parameter gradients exactly across three updates. The regression test checks gradient flow and optimizer updates as replay alternates between shapes. [Replay test](../tests/test_backbone_graph.py)

A separate 32-pair comparison with replay measured 40.4 ms median for standard AdamW and 40.3 ms for fused AdamW. The paired timings showed no consistent additional saving, so training uses standard AdamW.

## Depthwise convolution training

On full training batches, the six-block baseline uses whole-model compilation. The U-Net compiles the byte readout and loss, samples and pools eagerly, and replays the convolution stages. Each intermediate stage rounds its time dimension up to a multiple of 256 for replay, then discards the padding before passing states onward. Fixed byte-resolution stages use their actual shape. All stages share the cache admission policy above. Partial batches and validation bypass training graph replay and whole-model compilation.

At 8 × 8,192 bytes on the RTX 5090, whole-baseline compilation reduced median step time from 41.7 ms eager to 17.6 ms. Across 50 alternating matched U-Net pairs, adding stage replay to readout compilation reduced median time from 61.1 to 38.4 ms. Separate-process runs were effectively tied at 42.7 and 43.0 ms, with peak reserved memory rising from 2.88 to 4.36 GiB under replay. For convolution training, use `--no-compile` to disable compilation and `--coarse-graph-cache 0` to disable stage replay.

## PG19 hybrid full-batch execution

The PG19 preset runs eight 32,768-byte windows together and eight trajectories per routed window. Training discards short book tails and the incomplete final batch. It has 41,909 updates per epoch. Full validation covers all bytes within their original books.

Hybrid stage replay captures the byte stem, byte-resolution GDN stages, and final decoder. Coarse GDN now runs eagerly by default (`--coarse-graph-cache 0`). Its computation and upstream readout RMSNorm still round lengths up to a multiple of 256, then remove padding before further pooling or byte alignment. This prevents the norm from repeatedly compiling kernels for raw sampled lengths. Capture failures propagate. The readout and cross-entropy remain compiled. Sampling and interval packing remain eager.

Mean pooling scans a contiguous time axis. RTX 5090 forward/backward measurements at width 64 fell from 23.04 to 2.86 ms for eight shared fine sequences of 32,768 bytes with eight output routes, and from 6.33 to 2.73 ms for eight independently routed sequences of length 8,192. Output differences were at most 3.05e-5 and gradient differences at most 9.66e-6 in the comparison.

The canonical multigate loss computes the discounted prediction advantage once and reuses it across gates. Separate token-count advantages retain their original calculation. New training runs perform one learned-model validation pass. The initial pass and three routing-control evaluations require explicit `--routing-diagnostics`.

Full-batch independent replay measurements on the RTX 5090 at 25% gate initialization gave 48.2 ms for [4], 135.7 ms for [0,4], and 123.1 ms for [0,2,2], excluding capture warmup. Peak reserved memory was 7.10, 22.74, and 23.00 GiB respectively. All three graph caches resident together exceeded the 31.36 GiB device capacity. The PG19 launcher therefore runs the models sequentially in separate processes with the same seed and shuffled data order.

A matched warmed comparison with fresh weights and stable 25% gate probabilities measured 4 86.0 ms, 0-4 153.9 ms, 0-2-2 151.5 ms before stage replay and the contiguous scan. Earlier 1.7-second full-batch measurements included shape-dependent setup and should not be treated as stable kernel throughput.

A subsequent check with the final code, fresh seed-1234 models, distinct PG19 batches, and AdamW updates at 3e-4 measured roughly 138 ms for [0,4] and 126 ms for [0,2,2] after warmup. Twelve updates per hierarchy fit, including changing sampled coarse lengths. Peak reserved memory reached 22.75 and 27.40 GiB.

### Coarse replay OOM and revised default

The twelve-update check did not cover sustained changes in coarse lengths. The [0,2] run reproduced an OOM at update 51 with the exact batch of eight 32,768-byte windows and eight trajectories. Its coarse graph pool grew from 5.86 to 11.55 to 16.72 GiB as captures changed, despite a two-entry cache. Separate `make_graphed_callables` calls used different capture streams within one shared pool: freed blocks could not be reused across those streams, and retaining another capture kept the pool alive. An eager cache miss then overlapped those retained buffers; the final failed allocation was the 1 GiB BF16 byte-logit tensor. This affects optional changing-shape hybrid replay, not model depth or the fixed-shape byte stages. The older standalone coarse cache uses separate pools per capture.

Disabling only coarse replay completed 70 updates at 17.56 GiB peak reserved VRAM. It preserves batch size, trajectory count, objective, padding, byte-stage replay and compiled readout. A matched timing comparison at initialization (AdamW updates 4–12 after three warmup updates, same seed and batches) measured 102.44 ms median with coarse replay and 101.31 ms without it; means were 102.33 and 102.20 ms. There was no meaningful speed benefit for coarse replay in this [0,2] workload. Hybrid defaults and both PG19 launchers therefore disable coarse replay. Explicitly enabling it retains the shared-pool limitation described above. Measurements: `runs/profile-pg19-fullbatch/oom-diagnosis.json`.

### PG19 high-emission activation memory

The subsequent two-epoch `[0,2]` prediction-only run (coarse replay disabled) stopped after the step-1,640 log at 62.93% emissions, up from 24.88% initially. The failed allocation was again the 1 GiB byte-logit tensor. This time private pools were 2.72 GiB, rather than the earlier growing coarse graph cache. The failure also reported 5.00 GiB reserved but unused, so allocator fragmentation may have contributed.

A fresh-process diagnostic loaded the step-1,500 weights and used the batch scheduled for step 1,641, keeping B8 × T32,768 × G8. It is not an exact failure replay: optimizer/RNG states and step-1,640 weights were not saved. Average emission was 56.39%, but the longest route had 24,036 tokens; all 64 routes were padded to 24,064, about 30% more positions than the actual token total. Each coarse GDN block increased live allocations by about 6.5 GiB. Pooling/normalization left 3.04 GiB allocated, the two GDN blocks raised this to 16.44 GiB, and the byte merge/decoder/norm raised it to 21.21 GiB before the head. Two diagnostic updates completed, reaching 29.18 GiB reserved. Post-update live allocations returned to 1.44 GiB with fixed byte replay buffers; this did not show growing cross-step activation retention.

A controlled 100%-emission stress test retained the same batch, model and trajectory count. The current implementation failed on the second forward after fixed byte-stage capture. Temporarily releasing forward locals saved 1.89 GiB before the head, but then failed during backward. Checkpointing the entire coarse stage also failed during backward. Checkpointing each upstream GDN block separately completed both updates, including AdamW, at 20.48 GiB peak tensor allocations and 24.13 GiB peak reserved memory. These were temporary diagnostic variants, not deployed training changes. Per-block checkpointing still needs numerical-equivalence and timing validation before adoption. Records are under `runs/profile-pg19-memory/`.

### Checkpointing versus explicit window microbatches

At the saved PG19 step-1,500 checkpoint, a matched B8/T32,768/G8 batch emitted 56.39% of bytes. Sixteen warmed forward/backward/AdamW updates used identical replayed boundaries in each separate-process comparison. Full-batch execution measured 213.19 ms and 28.76 GiB peak reserved. Per-GDN-block nonreentrant checkpointing measured 247.45 ms (+16%) and 20.58 GiB. Two microbatches of four windows measured 187.92 ms and 14.49 GiB. The microbatches retain eight trajectories per window and perform one AdamW update per eight-window batch; their padded coarse lengths were 18,432 and 24,064, versus 24,064 for the entire batch, explaining part of the speed benefit.

At 100% emission, full-batch execution failed in the memory diagnostic. Per-block checkpointing measured 280.40 ms and 24.13 GiB. Two four-window microbatches measured 238.91 ms and 17.60 GiB. This is a fixed-batch throughput comparison, not a whole-run ETA. Loss differences versus the full-batch reference were below 8e-6, with relative gradient L2 differences 0.126% for checkpointing and 0.232% for microbatching in BF16. Raw timings and memory measurements are in `runs/profile-pg19-memory-speed/`.

The new explicit `--microbatch-size` implementation preserves replay at the requested window count. It replaces the old route-microbatch path, which bypassed replay. GPU testing also exposed gradient-buffer aliasing when reusing graphs across accumulation: a later forward could overwrite previously returned gradients. After each nonfinal microbatch, the new helper clones non-None parameter gradients into independent storage. Its two-microbatch gradients and AdamW updates matched an eager two-microbatch reference exactly, including leaving unused gradients as None. Existing one-forward-per-update full-batch runs are unaffected by this accumulation issue. Whole-stage checkpointing and automatic OOM fallback are not enabled; per-block checkpointing remains a tested diagnostic alternative rather than a training default.


### Trajectory-group execution audit

The PG19 hybrid already flattens windows and trajectories into one batch for coarse GDN and the final decoder. Embedding, byte stem, first gate, pooling projections and mean prefix scan are shared before route expansion. There is no per-trajectory Python loop. On the saved step-1,500 model and batch scheduled for 1,641 (B8/T32,768/G8, 56.39% emission), a fresh full-step measurement was 213.53 ms. Forward/backward GPU kernel attribution was approximately 106 ms for coarse GDN, 33 ms for mean pooling, 22 ms for interval attention, 19 ms for the decoder and 7 ms for readout/loss. Prediction advantage and policy loss together took about 0.33 ms.

The mean-pooling endpoint lookup uses general advanced indexing into a shared prefix tensor. Its backward indexing kernel alone took about 27 ms. A diagnostic replacement using an expanded route view followed by `gather` reduced mean-pooling time to 7.58 ms and the full step to 188.72 ms (11.6% faster), retaining the full eight-window/eight-route batch. Warmup was five steps, followed by eight timed forward/backward/AdamW steps with fixed sampled boundaries and zero learning rate to hold weights constant. Forward outputs matched exactly; gradient maximum absolute differences were 2.36e-5 for shared input states and 2.86e-6 for route-specific states. The replacement uses a separate gradient buffer per route before reducing routes; peak reserved memory on this batch was 28.78 versus 28.76 GiB. This is a diagnostic prototype, not a production change. Records: `runs/profile-pg19-group-review/`.

Remaining opportunities: the batch-wide coarse maximum causes about 30% excess coarse positions on this batch; packed execution must be measured because upstream variable lengths disable fused QKV short convolution. Interval attention materializes route-expanded FP32 weights and products (512 MiB each here), making a fused interval reducer worthwhile to investigate. The hybrid merge can distribute its existing linear map across scales, projecting the fine contribution once and each coarse contribution before byte alignment; this avoids a 1 GiB FP32 concatenation and approximately 57% of merge MACs, although the merge projection itself accounts for only about 3.6 ms. The same duplication exists in convolutional skip fusion. These findings affect execution cost, not the routing objective.


### Implemented group optimizations

Mean pooling now uses the expanded route view plus `gather` described above. Channel-wise interval attention uses a fused CUDA reduction and custom backward for FP16/BF16/FP32 widths up to 128; CPU, FP64 and larger widths retain the native implementation. The fused forward computes stable per-channel softmax directly over each completed interval. Backward finds each byte's interval and sums route contributions into its input gradient, avoiding route-expanded FP32 attention intermediates and endpoint atomics. Five focused GPU tests cover shared/independent routes, multiple windows, long/repeated/empty intervals and no completions. An owner-map alternative was measured and discarded: 1.79 ms versus 1.77 ms for the simpler binary-search backward, while adding an 8 MiB map.

Hybrid coarse GDN now packs valid prefixes and uses upstream `cu_seqlens` to reset both recurrence and short convolutions. The total count is aligned to routes×256 using one separate dummy sequence; the alignment is capped by the original dense token count for short inputs. On the measured batch, this processes 1,196,032 tokens (1,182,655 real) instead of 1,540,096. Packing the exact count measured 85.77 ms for coarse forward/backward; aligned packing 88.37 ms, versus 106.65 ms padded. Alignment limits normalization kernel setup as sampled lengths vary. Byte stages retain replay, and readout/loss remain compiled. `--no-pack-coarse` selects the old padded execution. Explicit coarse replay also selects padding by default; explicitly combining it with packing is rejected.

Matched full-step measurements on RTX 5090, step-1,500 checkpoint, batch 1,641, B8/T32,768/G8, 56.39% emissions, same fixed actions and weights:

| Implementation | Median step | Peak allocated | Peak reserved |
|---|---:|---:|---:|
| Before these changes (previous audit) | 213.53 ms | 22.30 GiB | 28.76 GiB |
| Gather fix | 188.18 ms | 22.36 GiB | 28.76 GiB |
| Gather + aligned packing | 168.19 ms | 19.44 GiB | 26.35 GiB |
| Gather + fused attention | 168.31 ms | 21.35 GiB | 27.89 GiB |
| Gather + aligned packing + fused attention | 148.01 ms | 18.43 GiB | 25.25 GiB |

Each new row uses five warmups and twelve full forward/backward/AdamW timings; LR 0 holds checkpoint weights fixed. The combination reduces step time 30.7% from the earlier implementation. Against gather-only, its byte-loss difference was 8.7e-6 and relative parameter-gradient L2 difference 0.178% in BF16. Packed-stage boundary/gradient checks and mean-pooling interval/gradient checks also passed. Results: `runs/profile-pg19-group-optimized/`. These are profiles, not training runs; first-use kernel setup is excluded from steady timings.

For enhanced attention pooling, let Z=V(X). The learned-query SDPA identity is `diag(SDPA(W_a, Z, Z, scale=1, dropout_p=0))`, using PyTorch's projection-weight convention. Standard SDPA returns a width×width matrix; our pool needs its diagonal. A scalar-head reformulation is also exact, but needs interval packing/masking. The fused interval implementation computes only the required outputs and preserves the existing method. The SDPA equivalence was checked in float64 on CPU; no SDPA speed claim is made. See [PyTorch's SDPA definition](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html).

Three additional independently sampled masks on the same windows changed raw coarse counts while staying in the same aligned shapes. Their first steps took 147.8–148.4 ms, with repeated steps 148.0–149.0 ms; changing the count vectors did not trigger new setup in this check. This does not measure first use of a new aligned shape.


The 100%-emission check retained B8/T32,768/G8 and used AdamW at 3e-4. The first full update completed; the second failed allocating the 1 GiB byte logits after byte replay was active. Final error reported 30.40 GiB process use and 29.45 GiB PyTorch allocation (including 2.72 GiB private pools). This configuration is therefore still not safe for a run whose gates approach full emission. No automatic microbatching, checkpointing or trajectory reduction was introduced. Packing now bypasses itself when every route already fills its slots, preserving upstream dense fused kernels; that exact-output branch passed its test, but did not eliminate the dense OOM. Record: `dense-stress.json` in the same profiling directory.

## Tokenizer learning-rate group

`--tokenizer-lr-multiplier M` splits the optimizer by role rather than by parameter type. The fine tokenizer — fine embedding, first stage, emission gate, interval pooling with its normalization, and the scale fusion — trains at `M` times the base rate; the coarse stage and readout keep the base rate. It replaces the gate-only group: the tokenizer group contains the gate, so `--gate-lr-multiplier` must be 1, and the option is rejected otherwise. The multiplier applies under both constant and cosine schedules, is stored in `config.json`, and is logged as `tokenizer_lr`; the default remains the gate-only group, so existing runs are unchanged. `make_optimizer` assigns every parameter to exactly one group and `tokenizer_parameters` defines the group. [Optimizer](../experiments/experiment.py) · [Test](../tests/test_optimizer.py)

Motivation: the emission gate is only one component of the tokenization policy. Giving the whole fine encoder and fusion a slower-varying rate than the coarse model that consumes its tokens tests whether that split, not just gate rate, governs boundary adaptation.

Measured on WikiText-103, one epoch, constant 1e-3, seed 1234, sign-mass T=4, p₀=0.5, γ=0.99, `[1,1]` at 2,048-byte windows: a 0.25× tokenizer group gave validation PPL **6.083** and emission **0.407**, versus PPL **4.907** and emission **0.520** when only the gate was slowed (0.1×) and the fine stage stayed at the base rate. Step time was 59.7 versus 58.2 ms. The comparison changes two rates at once (fine stage 1× → 0.25×, gate 0.1× → 0.25× of the base), so it attributes the result to slowing the whole tokenizer, not to the gate alone. Single seed. Records: `runs/wikitext-swa-64-w128-film-sign-mass-t4-decay099-lr1e-3-tokenizer025-1epoch/`.

## Local-attention prototype execution

ALiBi is fused into compiled FlexAttention scores. The attention hierarchy shares fine encoding across trajectories and batches all coarse trajectories into one stage call. Coarse sequences are right-padded to multiples of 128 to stay on FlexAttention's 128-token block grid; causal masking prevents the suffix from changing valid states, and gather/readout uses only completed real patches. Sampling/pooling stay outside whole-model compilation; the existing byte objective can be compiled independently. Full-stage replay is available through `AttentionBackboneGraphs`; captured graphs fix the shapes they replay. Primitive benchmark timings do not establish full training-step speed, and end-to-end timing remains to be measured.

Compiled attention uses dynamic shapes for every sequence length. Coarse lengths drift with the sampled emission policy, and static graphs cost one dynamo cache entry per length; under `fullgraph=True` the ninth distinct shape aborts the run with `FailOnRecompileLimitHit`. With `dynamic=True`, one graph serves all lengths: a hierarchy loop over 16 distinct lengths plus six separately constructed mixers compiled three `flex_attention` graphs in total, and a new 1k–8k length costs an ordinary call rather than a compilation. Dynamic compilation also donates the backward's saved buffers, so callers must not use `retain_graph=True`; training calls `backward()` once per update and is unaffected.

Measured on the SWA mixer alone (ALiBi, window 128, width 64, two heads, batch 8, forward and backward, one pass over lengths 1,024–8,192): the first pass cost 36.4 s of one-time compilation, after which every length ran in 3.9–4.9 ms and peak reservation was 0.30 GiB. The eager `flex_attention` reference path is not a realistic no-compile alternative: 72–213 ms per call and 29.8 GiB at 8,192. Break-even against it is a few hundred calls. Dynamo's compiled cache is process-global, and the test suite builds several models per process, so [conftest](../tests/conftest.py) raises the limit for tests only; a training process uses one model and keeps the default. Records: `runs/profile-swa-varying-shapes/`.
