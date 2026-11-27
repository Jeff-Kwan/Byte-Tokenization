# Hierarchy training optimizations

## Work shared across trajectories

- **Byte backbone and gate.** Run the fine GDN once per input window and project its gate logits once. Broadcast these across trajectories and draw independent boundaries. Coarse GDN states and byte losses depend on the sampled route. [Model](../model/hierarchy.py)
- **Interval pooling.** Compute mean-pooled intervals by subtracting prefix sums at their endpoints. For channel-wise attention, project the shared byte states before expanding across routes, then use segmented maxima and sums for each interval’s softmax. Both methods process completed intervals in batches. [Pooling](../model/pooling.py)
- **Alignment and routing credit.** Cumulative boundary counts index the latest forecast at each byte. For leave-one-out REINFORCE, center the byte costs across routes before accumulating future costs. Linearity gives the same advantages and avoids subtracting nearly equal long sums. Undiscounted credit uses a reverse cumulative sum. Discounted credit combines spans of doubling length. [Routing and alignment](../model/hierarchy.py)

## Compiled and replayed work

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
