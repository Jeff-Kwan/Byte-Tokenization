"""Single CLI/default contract for training, evaluation and saved JSON configs."""
import argparse
import json
import math
from pathlib import Path
from model.architecture.pooling import POOLING_METHODS

ROOT = Path(__file__).resolve().parents[2]

RETIRED_EXECUTION_FIELDS = (
    'cuda_graph_backbone', 'cuda_graph_selected', 'cuda_graph_reward',
    'native_variable_regions', 'replay_costs', 'replay_horizon', 'coarse_bucket_size',
    'reward_graph_admission_hits', 'bucket_reward_rows', 'detailed_replay_logging',
    'reward_cache_policy', 'coarse_graph_cache', 'reward_graph_cache',
    'reward_graph_cache_gib', 'deduplicate_routes',
)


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
    training.add_argument("--cpu-threads", type=int, help="CPU workers after seeded model initialization")
    training.add_argument("--pinned-input", action="store_true",
                          help="stage byte windows through two reusable pinned host/device buffers")
    training.add_argument("--fused-regions", action=argparse.BooleanOptionalAction, default=True, help="compile actual block, pooling and fusion methods")
    training.add_argument("--optimize-routes", action=argparse.BooleanOptionalAction, default=True,
                          help="use native hierarchy execution with fixed-region replay; disable for the reference path")
    training.add_argument("--retain-checkpoint-steps", type=int, nargs="*", default=[],
                          help="retain diagnostic weight snapshots at these steps")
    training.add_argument("--retain-checkpoint-every", type=int,
                          help="retain diagnostic weight snapshots every N steps (default disabled)")
    training.add_argument("--scale-integration", choices=["film", "co-modulation", "slot-flex"], default=None,
                          help="coarse-to-fine integration (default film)")
    training.add_argument("--coarse-mixer", choices=["swa", "global-rope"], default="swa",
                          help="coarse-stage mixer: existing SWA or global Flash SDPA with coarse-index RoPE")
    training.add_argument("--coarse-width", type=int, help="coarse channel width for a two-scale hierarchy; fine/post width follows --width")
    training.add_argument("--scale-widths", type=int, nargs=3,
                          help="three-scale widths in byte, middle, top order (default --width throughout)")
    training.add_argument("--scale-mixers", choices=["swa", "global-rope"], nargs=3,
                          help="three-scale mixers in byte, middle, top order")
    training.add_argument("--decoder-depths", type=int, nargs=2,
                          help="three-scale decoder depths for receiving byte, middle scales")
    training.add_argument("--routing-decays", type=float, nargs=2,
                          help="three-scale gate discounts, both per raw byte; default broadcasts --routing-decay")
    training.add_argument("--lambda-emit-levels", type=float, nargs=2,
                          help="three-scale probability penalty weights, byte then middle gate")
    training.add_argument("--lambda-gate-softplus-levels", type=float, nargs=2,
                          help="three-scale softplus penalty weights, byte then middle gate")
    training.add_argument("--lambda-gate-confidence-levels", type=float, nargs=2,
                          help="three-scale confidence penalty weights, byte then middle gate")
    training.add_argument("--emission-ceilings", type=lambda x: None if x.lower() == 'none' else float(x), nargs=2,
                          help="three-scale truncation ceilings, byte then middle gate; defaults to scalar ceiling")
    training.add_argument("--latent-ntp-weights", type=float, nargs=2,
                          help="three-scale latent weights for middle and top; default enabled objective uses top only")
    training.add_argument("--latent-ntp-bottlenecks", type=int, nargs=2,
                          help="three-scale middle/top latent widths; default half of each scale width")
    training.add_argument("--layer-mixers", nargs="+", choices=["swa","global-rope"], help="per-block mixers for a variable-width baseline")
    training.add_argument("--layer-widths", type=int, nargs="+", help="per-block widths for a single-scale baseline; normalized linear projections at width changes")
    training.add_argument("--attention-window", type=int, default=128)
    training.add_argument("--post-fine-layers", type=int, default=0,
                          help="byte-resolution blocks applied after coarse-to-fine fusion (default 0)")
    training.add_argument("--mlp-ratio", type=int, default=4)
    training.add_argument("--max-grad-norm", type=float, default=None,
                          help="optional stricter gradient limit; the fixed global norm cap of 1.0 always applies")
    training.add_argument("--lambda-gate-confidence", type=float, default=0., help="weight of mean squared policy-logit excess above the bound")
    training.add_argument("--gate-confidence-bound", type=float, default=4., help="absolute policy-logit bound for confidence penalty")
    training.add_argument("--lambda-gate-softplus", type=float, default=0.,
                          help="weight of per-window mean softplus(logits) raised to gate-softplus-power")
    training.add_argument("--gate-softplus-power", type=float, default=1., help="softplus penalty exponent k (at least 1)")
    training.add_argument("--latent-ntp", choices=['none', 'low_rank'], default='none',
                          help="optional low-rank next normalized pooled-state prediction")
    training.add_argument("--latent-ntp-bottleneck", type=int,
                          help="latent predictor bottleneck width (default half the coarse width)")
    training.add_argument("--lambda-latent-ntp", type=float, default=.1)
    training.add_argument("--lambda-emit", type=float, default=0., help="weight of per-window squared mean emission probability")
    training.add_argument("--emission-ceiling", type=lambda x: None if x.lower() == 'none' else float(x), default=.5,
                          help="training per-window sampled emission ceiling; 'none' disables")
    training.add_argument("--filter-all-nul-windows", action=argparse.BooleanOptionalAction, default=True,
                          help="exclude all-NUL tiled within-book training windows")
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
    # Load historical learned weights/configs using the current native runtime.
    # Retired execution settings never restore deleted implementations.
    for field in RETIRED_EXECUTION_FIELDS:
        values.pop(field, None)
    # Retired method controls do not restore alternative optimizer/ceiling paths.
    for field in ('emission_ceiling_mode', 'gate_lr_multiplier',
                  'tokenizer_lr_multiplier', 'gate_output_weight_decay'):
        values.pop(field, None)
    target = values.pop('latent_ntp_target', 'next')
    if values.get('latent_ntp', 'none') != 'none' and target != 'next':
        raise ValueError('residual latent NTP is retired; use the historical frozen source for that checkpoint')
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
    for field in ('steps', 'length', 'batch_size', 'eval_windows', 'log_every', 'head_dim', 'width', 'checkpoint_every', 'group_size'):
        if getattr(config, field) < 1:
            raise ValueError(f'{field} must be positive')
    if not math.isfinite(config.lambda_gate_softplus) or config.lambda_gate_softplus < 0:
        raise ValueError('softplus penalty weight must be finite and nonnegative')
    if not math.isfinite(config.gate_softplus_power) or config.gate_softplus_power < 1:
        raise ValueError('softplus penalty exponent must be finite and at least 1')
    if config.latent_ntp not in ('none', 'low_rank'):
        raise ValueError('dense latent NTP is retired; choose none or low_rank')
    if not math.isfinite(config.lambda_latent_ntp) or config.lambda_latent_ntp < 0:
        raise ValueError('latent NTP weight must be finite and nonnegative')
    three_fields = ('scale_widths', 'scale_mixers', 'decoder_depths', 'routing_decays',
                    'lambda_emit_levels', 'lambda_gate_softplus_levels',
                    'lambda_gate_confidence_levels', 'emission_ceilings',
                    'latent_ntp_weights', 'latent_ntp_bottlenecks')
    if any(getattr(config, field) is not None for field in three_fields):
        if any(len(layers) != 3 for layers in config.layers_per_scale):
            raise ValueError('per-scale settings require three-scale model specifications')
    if config.scale_widths is not None:
        heads = config.width // config.head_dim
        if len(config.scale_widths) != 3 or not heads or any(type(w) is not int or w < 1 or w % heads for w in config.scale_widths):
            raise ValueError('three scale widths must be positive multiples of the attention head count')
        if config.scale_widths[0] != config.width:
            raise ValueError('the first scale width must equal --width')
    if config.scale_mixers is not None and (len(config.scale_mixers) != 3 or config.scale_mixers[0] != 'swa' or any(m not in ('swa', 'global-rope') for m in config.scale_mixers)):
        raise ValueError('supply byte SWA and two SWA/global-rope mixers')
    if config.decoder_depths is not None and (len(config.decoder_depths) != 2 or any(type(n) is not int or n < 0 for n in config.decoder_depths)):
        raise ValueError('supply two nonnegative decoder depths in byte, middle order')
    if config.routing_decays is not None and (len(config.routing_decays) != 2 or any(not math.isfinite(g) or not 0 <= g <= 1 for g in config.routing_decays)):
        raise ValueError('supply two per-byte routing discounts in [0,1]')
    for field in ('lambda_emit_levels', 'lambda_gate_softplus_levels', 'lambda_gate_confidence_levels', 'latent_ntp_weights'):
        value = getattr(config, field)
        if value is not None and (len(value) != 2 or any(not math.isfinite(w) or w < 0 for w in value)):
            raise ValueError(f'{field} requires two finite nonnegative weights')
    if config.emission_ceilings is not None and (len(config.emission_ceilings) != 2 or any(x is not None and (not math.isfinite(x) or not 0 < x <= 1) for x in config.emission_ceilings)):
        raise ValueError('supply two truncation ceilings in (0,1] or none')
    if config.latent_ntp == 'none' and (config.latent_ntp_weights is not None or config.latent_ntp_bottlenecks is not None):
        raise ValueError('per-scale latent settings require --latent-ntp low_rank')
    if config.latent_ntp_bottlenecks is not None and config.latent_ntp_bottleneck is not None:
        raise ValueError('choose scalar or per-scale latent bottlenecks')
    if config.latent_ntp != 'none':
        if config.layer_widths or any(len(layers) not in (2, 3) for layers in config.layers_per_scale):
            raise ValueError('latent NTP requires a two- or three-scale hierarchy')
        if all(len(layers) == 3 for layers in config.layers_per_scale):
            widths = (config.scale_widths or [config.width] * 3)[1:]
            ranks = config.latent_ntp_bottlenecks or [config.latent_ntp_bottleneck] * 2
        else:
            widths, ranks = [config.coarse_width or config.width], [config.latent_ntp_bottleneck]
        if len(ranks) != len(widths):
            raise ValueError('supply one latent bottleneck per compressed scale')
        for width, rank in zip(widths, ranks):
            rank = width // 2 if rank is None else rank
            if type(rank) is not int or not 0 < rank < width:
                raise ValueError('latent NTP bottleneck must be an integer between 1 and scale width - 1')
    if not math.isfinite(config.min_lr) or not 0 <= config.min_lr <= config.lr:
        raise ValueError('min LR must be finite and between zero and peak LR')
    if config.max_grad_norm is not None and (not math.isfinite(config.max_grad_norm) or config.max_grad_norm <= 0):
        raise ValueError('max gradient norm must be finite and positive')
    if config.epochs is not None and config.epochs < 1:
        raise ValueError('epochs must be positive')
    hierarchy = any(len(layers)>1 for layers in config.layers_per_scale)
    if hierarchy and config.group_size < 2 and config.lambda_route != 0:
        raise ValueError('group_size must be at least two for learned boundaries')
    if config.log_details_every < 0 or config.loss_tail_steps < 0:
        raise ValueError('logging and loss-tail intervals must be nonnegative')
    if config.microbatch_size is not None and not 1 <= config.microbatch_size <= config.batch_size:
        raise ValueError('microbatch size must be between 1 and batch size')
    if config.cuda_graph_train_step and (config.microbatch_size is not None or config.max_grad_norm is not None or not config.drop_book_tails or not config.compile_whole_baseline or hierarchy):
        raise ValueError('complete-step replay requires a whole-compiled baseline, full windows/batches, and no microbatching or clipping override')
    if any(n<1 for n in config.retain_checkpoint_steps) or (config.retain_checkpoint_every is not None and config.retain_checkpoint_every<1):
        raise ValueError('retained checkpoint steps and interval must be positive')
    if config.cpu_threads is not None and config.cpu_threads < 1:
        raise ValueError('CPU thread count must be positive')
    if config.drop_book_tails and not config.within_book:
        raise ValueError('drop-book-tails requires within-book')
    if config.within_book and not config.full_validation:
        raise ValueError('within-book requires full validation')
