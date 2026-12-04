"""Single CLI/default contract for training, evaluation and saved JSON configs."""
import argparse
import json
import math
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
    training.add_argument('--native-variable-regions', action='store_true',
                          help='compiled native pooling/coarse/fusion/decoder/rewards on 128-token buckets; replay only fixed regions; no scheduler or calibration')
    training.add_argument("--cuda-graph-selected", action="store_true",
                          help="replay encoder, policy preparation, selected predictor and joint loss; training always uses selected-route byte NTP")
    training.add_argument('--replay-costs', help='optional frozen predictor costs JSON; missing/incompatible costs are calibrated and cached at training setup')
    training.add_argument('--replay-horizon', type=int, help='remaining optimizer-step horizon for economic replay (defaults to training steps)')
    training.add_argument("--cpu-threads", type=int, help="CPU workers after seeded model initialization")
    training.add_argument("--coarse-bucket-size", type=int, default=128)
    training.add_argument("--reward-graph-admission-hits", type=int,
                          help="recent occurrences before reward capture; omitted preserves existing admission policy")
    training.add_argument("--bucket-reward-rows", action="store_true")
    training.add_argument("--cuda-graph-reward", action="store_true",
                          help="forward-only replay of packed no-grad rewards for single-route NTP")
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
    training.add_argument("--group-size", type=int, default=2)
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
    if command not in ('train', 'evaluate'):
        raise ValueError(f'unknown command {command!r}')
    # The public parser supplies the same defaults as the CLI; no private
    # argparse action inspection or second configuration schema.
    defaults = vars(parser.parse_args([command, '--output', str(values.get('output') or '')]))
    policy = values.pop('reward_cache_policy', 'bucket')
    if policy != 'bucket':
        raise ValueError('only adaptive bucket replay is supported')
    # Accept old saved configurations without restoring removed dedup behavior.
    values.pop('deduplicate_routes', None)
    # Historical configs remain loadable, but retired training quotas must not
    # override shared residency/headroom planning. Replay has explicit flags.
    for field in ('coarse_graph_cache', 'reward_graph_cache', 'reward_graph_cache_gib'):
        values.pop(field, None)
    unknown = set(values) - set(defaults)
    if unknown:
        raise ValueError(f'unknown configuration fields: {sorted(unknown)}')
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
        if result.native_variable_regions:
            # This is an execution mode, not a combination of legacy replay flags.
            result.cuda_graph_backbone = result.cuda_graph_selected = True
            result.optimize_routes = result.fused_regions = result.compile = True
            result.coarse_bucket_size = 128
        if result.scale_widths is not None:
            widths = result.scale_widths
            if result.coarse_width is not None or len(widths) != 2 or widths[0] != result.width or any(len(layers)!=2 for layers in result.layers_per_scale):
                raise ValueError('scale-widths requires two scales, the configured fine width and no coarse-width override')
            result.coarse_width = widths[1]
        if result.stage_mixers is not None:
            if len(result.stage_mixers) != 1 or result.coarse_mixer != 'swa':
                raise ValueError('choose one coarse mixer or stage-mixers alias')
            result.coarse_mixer = result.stage_mixers[0]
        if result.lambda_emit_levels is not None:
            if len(result.lambda_emit_levels) != 1 or any(len(layers)!=2 for layers in result.layers_per_scale):
                raise ValueError('one emission weight is required for the two-scale hierarchy')
            result.lambda_emit = result.lambda_emit_levels[0]
        del result.scale_widths, result.stage_mixers, result.lambda_emit_levels
        validate_training(result)
        if not result.output:
            raise ValueError('output directory is required')
        result.data = str(Path(result.data).resolve())
    return result


def load_config(path):
    return normalize_config(json.loads(Path(path).read_text()))


def pg19_config():
    return load_config(ROOT / 'configs/pg19-hierarchy-128d.json')


def validate_training(config):
    if not math.isfinite(config.min_lr) or not 0 <= config.min_lr <= config.lr:
        raise ValueError('min LR must be finite and between zero and peak LR')
    if config.max_grad_norm is not None and (not math.isfinite(config.max_grad_norm) or config.max_grad_norm <= 0):
        raise ValueError('max gradient norm must be finite and positive')
    if config.tokenizer_lr_multiplier is not None and (not math.isfinite(config.tokenizer_lr_multiplier) or config.tokenizer_lr_multiplier <= 0 or config.gate_lr_multiplier != 1):
        raise ValueError('tokenizer LR multiplier must be positive and requires gate LR multiplier 1')
    for field in ('steps', 'length', 'batch_size', 'eval_windows', 'log_every', 'head_dim', 'width', 'checkpoint_every', 'group_size'):
        if getattr(config, field) < 1:
            raise ValueError(f'{field} must be positive')
    if config.epochs is not None and config.epochs < 1:
        raise ValueError('epochs must be positive')
    hierarchy = any(len(layers)>1 for layers in config.layers_per_scale)
    if config.native_variable_regions and (config.compile_whole_baseline or config.cuda_graph_train_step):
        raise ValueError('native-variable-regions cannot use whole-baseline or whole-step capture')
    if config.native_variable_regions and (not hierarchy or any(len(layers)!=2 for layers in config.layers_per_scale)):
        raise ValueError('native-variable-regions requires two-scale hierarchy models')
    if hierarchy and config.group_size < 2 and config.lambda_route != 0:
        raise ValueError('group_size must be at least two for learned boundaries')
    if config.log_details_every < 0 or config.loss_tail_steps < 0:
        raise ValueError('logging and loss-tail intervals must be nonnegative')
    if config.microbatch_size is not None and not 1 <= config.microbatch_size <= config.batch_size:
        raise ValueError('microbatch size must be between 1 and batch size')
    if config.cuda_graph_train_step and (config.microbatch_size is not None or config.max_grad_norm is not None or not config.drop_book_tails or not config.compile_whole_baseline or hierarchy):
        raise ValueError('complete-step replay requires a whole-compiled baseline, full windows/batches, and no microbatching or clipping')
    if config.cuda_graph_backbone and not config.cuda_graph_selected:
        raise ValueError('hierarchy replay requires selected-region replay')
    if config.cuda_graph_selected and not (config.cuda_graph_backbone and config.optimize_routes and hierarchy):
        raise ValueError('selected replay requires an optimized hierarchy and backbone replay')
    if any(n<1 for n in config.retain_checkpoint_steps) or (config.retain_checkpoint_every is not None and config.retain_checkpoint_every<1):
        raise ValueError('retained checkpoint steps and interval must be positive')
    if config.cpu_threads is not None and config.cpu_threads < 1:
        raise ValueError('CPU thread count must be positive')
    if config.drop_book_tails and not config.within_book:
        raise ValueError('drop-book-tails requires within-book')
    if config.within_book and not config.full_validation:
        raise ValueError('within-book requires full validation')
