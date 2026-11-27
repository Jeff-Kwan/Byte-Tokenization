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
