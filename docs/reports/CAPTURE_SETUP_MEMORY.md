# Capture setup memory and NTP graph reuse

> Historical implementation: variable-shape replay allocation, shared providers
> and cost calibration have been retired. Measurements below retain their original
> execution context. See [the current reference](IMPLEMENTATION_REFERENCE.md).

2026-12-04. Stock PyTorch 2.15.0+cu132, D256, B16/T16384, BF16,
real PG19 training bytes, seed5678 and LR0 AdamW. Hierarchies use FiLM,
G3, dedup off and coarse capacity fixed at8192. Baseline is [4] with
SWA outside and global MHA in the middle; it has no routing group.

## Setup timing with NTP graph reuse

Each configuration ran in a fresh process, with10 setup steps and100 measured
steps. The same existing Inductor/Triton cache seed was restored to the same
private paths before each case. This is cached setup, not cold compilation;
cache copies are excluded from setup. All timing, compiler and memory metrics
come from one prepared model per case through the shared profiler.

Baseline uses its ordinary whole-step capture without extra trimming. Both
hierarchies use capture-only pre-warmup cache trimming. Original hierarchy
retains separate no-grad reward graphs. Reuse executes two sequential no-grad
reward forwards through the NTP owner, copies their costs, then executes its
last differentiable NTP forward and backward.

| Configuration | Mean / median step, ms | Total setup, s | Compiler frame time, s | Setup peak reserved, GiB | Warmed reserved, GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline [4] | 126.24 / 126.22 | 45.25 | 14.58 | 10.664 | 10.664 |
| Original hierarchy + trim | 115.40 / 109.98 | 108.16 | 75.28 | 16.264 | 16.264 |
| NTP reuse + trim | 109.85 / 109.84 | 118.70 | 83.89 | 12.715 | 12.088 |

Total setup ends after10 setup steps and includes imports, CUDA/model/data
preparation, compilation/cache loading and capture. First replay-ready time is
also saved separately. Compiler frame time is inclusive `_compile.compile_inner`
time, overlaps setup, and must not be added to it.

Original hierarchy's mean includes one653ms outlier. Median109.985ms and
P95 110.072ms characterize its typical steps; the outlier's cause was not
attributed and it remains included in the mean. No case compiled during
measurement. Hierarchy regions each captured once, with zero warmed captures
or evictions. Finite losses/gradients and unchanged LR0 parameters passed.

Reuse saved approximately4.18GiB warmed reservation and3.55GiB setup peak.
Typical step time was about110ms for both hierarchy protocols; these results
do not establish a throughput advantage. Setup peak allocated memory was
10.356GiB baseline,11.732GiB original hierarchy and9.227GiB reuse.

## Why setup can exceed steady reservation

Native autograd warmup uses ordinary allocator memory, while captured graphs
retain private pools. Ordinary cached blocks are associated with their
allocation stream. A fresh warmup stream can therefore allocate more storage
while default-stream cache remains reserved, even after synchronization.
Hierarchy regions are constructed while earlier regions remain resident;
baseline instead captures one complete step. Fixed input shape does not merge
allocator arenas or imply setup and warmed reservations must match.

Trimming releases inactive ordinary allocator cache at an already synchronized
boundary before new native warmup. Earlier timing controls observed only about
0.3–0.5seconds added total setup. This supports capture-only trimming as a low
observed overhead companion to reuse, not a universal zero-cost claim.
It does not reduce required live tensors or persistent graph storage. Never
clear caches each step or discard live replay resources to achieve this.

## Integration limits

The temporary trim inserts a call into an inspected helper in the current
process only; it is not the final production API. Production integration should
use the shared capture boundary, retain native warmup/stream handling and all
ownership/headroom controls, and avoid depending on an installed-source edit.
Only fixed-capacity random-init execution was measured. Learned routing,
variable buckets, safe retirement and per-module numerical equivalence remain
adoption checks. Reuse requires every reward forward to precede NTP, and costs
must be copied before the owner is overwritten.

[Raw reports](../../runs/profiling/stock-setup-reuse-20261204/comparison.json),
[cache controls](../../runs/profiling/stock-setup-reuse-20261204/controls.json),
[source snapshots](../../runs/profiling/stock-setup-reuse-20261204/source/),
[shared pipeline](../../diagnostics/README.md) and
[execution proposal](../plans/REUSE_NTP_GRAPH_FOR_REWARDS.md).
