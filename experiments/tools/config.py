"""Single CLI/default contract for training, evaluation and saved JSON configs."""
import argparse
import json
from pathlib import Path
from model.architecture.pooling import POOLING_METHODS
from experiments.tools.optimizer import DEFAULT_GATE_LR_MULTIPLIER

ROOT = Path(__file__).resolve().parents[2]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train requested scale layouts on matched corpus windows")
    evaluation = commands.add_parser("evaluate", help="evaluate saved weights and replay validation routes")
    for command in (training, evaluation):
        command.add_argument("--output", required=True, help="directory for weights, routes and metrics")
        command.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None, help="compile the byte readout and loss")
        command.add_argument("--stochastic-evaluation", action="store_true",
                             help="sample validation emissions instead of default deterministic p>=0.5")
        command.add_argument("--device", default="auto", choices=["auto", "cuda"])
    training.add_argument("--cuda-graph-train-step", action="store_true", help="capture complete static baseline forward/backward/fused-AdamW step; requires whole-baseline compile and full batches")
    training.add_argument("--compile-whole-baseline", action="store_true", help="compile the complete fixed-shape baseline and byte CE; validation uses the native model")
    training.add_argument("--cuda-graph-backbone", action=argparse.BooleanOptionalAction, default=None,
                          help="enable hierarchy encoder/gate and decoder region replay")
    training.add_argument("--cuda-graph-selected", action="store_true",
                          help="replay encoder, policy preparation, selected predictor and joint loss; training always uses selected-route byte NTP")
    training.add_argument("--cpu-threads", type=int, help="CPU workers after seeded model initialization")
    training.add_argument("--coarse-bucket-size", type=int, default=128)
    training.add_argument("--reward-graph-cache-gib", type=float)
    training.add_argument("--reward-cache-policy", choices=["bucket"], default="bucket",
                          help="Adaptive bucket scheduling for reward, selected and backbone caches (deferred execution surface)")
    training.add_argument("--reward-graph-cache", type=int)
    training.add_argument("--reward-graph-admission-hits", type=int,
                          help="recent occurrences before reward capture; omitted preserves existing admission policy")
    training.add_argument("--bucket-reward-rows", action="store_true")
    training.add_argument("--cuda-graph-reward", action="store_true",
                          help="forward-only replay of packed no-grad rewards for single-route NTP")
    training.add_argument("--coarse-graph-cache", type=int,
                          help="maximum cached coarse-stage shapes (default 2 with replay; 0 disables coarse replay)")
    training.add_argument("--deduplicate-routes", action="store_true",
                          help="execute each unique sampled boundary mask once per window")
    training.add_argument("--pinned-input", action="store_true",
                          help="stage byte windows through two reusable pinned host/device buffers")
    training.add_argument("--fused-regions", action=argparse.BooleanOptionalAction, default=True, help="compile actual block, pooling and fusion methods")
    training.add_argument("--optimize-routes", action="store_true",
                          help="use consolidated exact route metadata for selected-route NTP")
    training.add_argument("--retain-checkpoint-steps", type=int, nargs="*", default=[],
                          help="retain diagnostic weight snapshots at these steps")
    training.add_argument("--retain-checkpoint-every", type=int,
                          help="retain diagnostic weight snapshots every N steps (default disabled)")
    training.add_argument("--scale-integration", choices=["film", "co-modulation", "slot-flex"], default=None,
                          help="coarse-to-fine integration (default film)")
    training.add_argument('--scale-widths',type=int,nargs='+',help='channel widths from fine to coarsest')
    training.add_argument('--stage-mixers',nargs='+',choices=['swa','global-rope'],help='coarse-stage mixer list (one entry for the two-scale hierarchy)')
    training.add_argument("--coarse-mixer", choices=["swa", "global-rope"], default="swa",
                          help="coarse-stage mixer: existing SWA or global Flash SDPA with coarse-index RoPE")
    training.add_argument("--coarse-width", type=int, help="coarse channel width for a two-scale hierarchy; fine/post width follows --width")
    training.add_argument("--layer-mixers", nargs="+", choices=["swa","global-rope"], help="per-block mixers for a variable-width baseline")
    training.add_argument("--layer-widths", type=int, nargs="+", help="per-block widths for a single-scale baseline; normalized linear projections at width changes")
    training.add_argument("--attention-window", type=int, default=128)
    training.add_argument("--post-fine-layers", type=int, default=0,
                          help="byte-resolution blocks applied after coarse-to-fine fusion (default 0)")
    training.add_argument("--mlp-ratio", type=int, default=4)
    training.add_argument("--max-grad-norm", type=float, default=None,
                          help="clip global model gradient L2 norm before each optimizer step (default disabled)")
    training.add_argument("--gate-output-weight-decay", type=float, default=None,
                          help="override AdamW decay for each gate's final projection weight only (default 0.01)")
    training.add_argument("--gate-lr-multiplier", type=float, default=DEFAULT_GATE_LR_MULTIPLIER,
                          help="emission-gate learning rate relative to the model (default 0.1), including cosine decay")
    training.add_argument("--tokenizer-lr-multiplier", type=float,
                          help="learning rate for the whole fine tokenizer (embedding, fine stage, gate, pooling, fusion) "
                               "relative to the coarse stage and readout; requires --gate-lr-multiplier 1")
    training.add_argument("--lambda-gate-confidence", type=float, default=0., help="weight of mean squared policy-logit excess above the bound")
    training.add_argument("--gate-confidence-bound", type=float, default=4., help="absolute policy-logit bound for confidence penalty")
    training.add_argument("--lambda-emit", type=float, default=0., help="weight of per-window squared mean emission probability")
    training.add_argument("--detailed-replay-logging", action="store_true", help="opt-in full residency/scheduling diagnostics in training logs")
    training.add_argument("--emission-ceiling", type=lambda x: None if x.lower() == 'none' else float(x), default=.5,
                          help="training per-window sampled emission ceiling; 'none' disables")
    training.add_argument("--filter-all-nul-windows", action=argparse.BooleanOptionalAction, default=True,
                          help="exclude all-NUL tiled within-book training windows")
    training.add_argument("--lambda-emit-levels", type=float, nargs="+", default=None,
                          help="per-emission-scale weights, fine to coarse; overrides --lambda-emit")
    training.add_argument("--init-emit-prob", type=float)
    training.add_argument("--pooling", choices=POOLING_METHODS,
                          help="pooling method (default mean-query-flex; mean is the plain-mean control)")
    training.add_argument("--layers-per-scale", type=int, nargs="+", action="append",
                          help="positive layer counts from bytes to coarsest scale; repeat for each model")
    training.add_argument("--width", type=int, default=64)
    training.add_argument("--head-dim", type=int, default=32)
    training.add_argument("--lambda-byte", type=float, default=1.)
    training.add_argument("--routing-decay", type=float, help="per-byte routing discount in [0, 1]")
    training.add_argument("--lambda-route", type=float, default=1.,
                          help="routing loss weight")
    training.add_argument("--data", default=str(ROOT / "data/pg19/bytes"),
                          help="byte corpus directory (PG19 protocol; defaults to data/pg19/bytes)")
    training.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    training.add_argument("--length", type=int, default=8192)
    training.add_argument("--microbatch-size", type=int,
                          help="windows per forward/backward (default full batch); all trajectories stay together, one optimizer update per batch")
    training.add_argument("--group-size", type=int, default=3)
    duration = training.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, default=1000)
    duration.add_argument("--epochs", type=int, help="shuffle nonoverlapping windows once per epoch")
    training.add_argument("--cosine-schedule-steps", type=int,
                          help="optional cosine horizon for a truncated diagnostic run (default training steps)")
    training.add_argument("--cosine", action="store_true", help="decay LR from --lr to --min-lr over the full run")
    training.add_argument("--within-book", action="store_true", help="tile each book independently using split offsets")
    training.add_argument("--drop-book-tails", action="store_true",
                          help="train on full within-book windows and full batches; keep all validation bytes")
    training.add_argument("--full-validation", action="store_true", help="score every held-out byte once")
    training.add_argument("--routing-diagnostics", action="store_true",
                          help="evaluate initialization and three routing controls on the held-out split")
    training.add_argument("--batch-size", type=int, default=1, help="independent byte windows per step")
    training.add_argument("--eval-windows", type=int, default=4)
    training.add_argument("--loss-tail-steps", type=int, default=0, help="opt-in mean byte NTP over the final N updates")
    training.add_argument("--checkpoint-every", type=int, default=1000, help="replace weights.pt every N completed optimizer steps")
    training.add_argument("--log-every", type=int, default=200)
    training.add_argument("--log-details-every", type=int, default=0,
                          help="training token-length histogram interval; 0 disables training histograms")
    training.add_argument("--min-lr", type=float, default=0., help="cosine decay endpoint (default zero)")
    training.add_argument("--weight-decay", type=float, default=.01, help="AdamW decay excluding biases/norm parameters (default 0.01)")
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=1234)
    return parser


def normalize_config(config):
    """Fill declared defaults and reject retired/unknown configuration fields."""
    values = vars(config).copy() if isinstance(config, argparse.Namespace) else dict(config)
    command = values.get('command', 'train')
    parser = build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    if command not in commands.choices:
        raise ValueError(f'unknown command {command!r}')
    actions = commands.choices[command]._actions
    allowed = {a.dest for a in actions} | {'command'}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f'unknown configuration fields: {sorted(unknown)}')
    defaults = {a.dest: a.default for a in actions if a.dest != 'help'}
    defaults.update(values)
    result = argparse.Namespace(**defaults)
    result.command = command
    if command == 'train':
        result.scale_integration = result.scale_integration or 'film'
        result.pooling = result.pooling or 'mean-query-flex'
        result.layers_per_scale = result.layers_per_scale or [[2], [1, 1]]
        result.init_emit_prob = .2 if result.init_emit_prob is None else result.init_emit_prob
        result.routing_decay = 1. if result.routing_decay is None else result.routing_decay
        result.compile = True if result.compile is None else result.compile
        # Baselines need no hierarchy adapter; gated models require selected replay.
        if result.cuda_graph_backbone is None:
            result.cuda_graph_backbone = result.cuda_graph_selected
        if not result.output:
            raise ValueError('output directory is required')
        result.data = str(Path(result.data).resolve())
    return result


def load_config(path):
    return normalize_config(json.loads(Path(path).read_text()))
