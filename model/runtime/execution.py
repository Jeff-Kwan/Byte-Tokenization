"""One execution selection and lifecycle for training, profiling and load checks."""


def shared_pool_eligible(config):
    """One fixed-shape predictor call per optimizer step, with shared rewards."""
    full_chunk = (config.microbatch_size or config.batch_size) >= config.batch_size
    fixed_windows = (config.within_book and config.drop_book_tails) or (config.epochs is None and not config.within_book)
    return config.cuda_graph_reward and full_chunk and fixed_windows


class TrainingExecution:
    def __init__(self, model, optimizer, config, *, shared_downstream=None):
        self.model, self.optimizer = model, optimizer
        self.group_size = config.group_size
        self.shape = (config.microbatch_size or config.batch_size, config.length)
        self.full_step = config.cuda_graph_train_step
        self.compiled = model
        self.backbone = self.static_step = None
        if config.compile_whole_baseline:
            if model.gates or config.cuda_graph_backbone:
                raise ValueError('whole-baseline compilation requires a baseline without hierarchy replay')
            from model.runtime.compiled_baseline import compile_baseline
            self.compiled = compile_baseline(model, config.length)
        elif config.native_variable_regions:
            if shared_downstream is True:
                raise ValueError('native-variable execution has no shared graph providers')
            from model.runtime.native_variable import NativeVariableRegions
            self.backbone = NativeVariableRegions(model)
        elif config.cuda_graph_backbone:
            from model.runtime.backbone_graph import AttentionBackboneGraphs
            eligible = shared_pool_eligible(config)
            shared = eligible if shared_downstream is None else shared_downstream
            if shared and not eligible:
                raise ValueError('shared downstream requires fixed-shape full-batch execution and reward replay')
            if not eligible and config.cuda_graph_reward:
                import warnings
                warnings.warn('Using separate predictor replay for configured microbatch/tail batching; '
                              'shared pools require one fixed-shape forward per optimizer step. '
                              'Batch/context/G are unchanged.', RuntimeWarning, stacklevel=2)
            self.backbone = AttentionBackboneGraphs(model,
                selected_replay=config.cuda_graph_selected, reward_replay=config.cuda_graph_reward,
                coarse_bucket_size=config.coarse_bucket_size,
                reward_admission_hits=config.reward_graph_admission_hits,
                bucket_reward_rows=config.bucket_reward_rows,
                replay_costs=config.replay_costs, replay_horizon=config.replay_horizon or config.steps,
                shared_downstream=shared)

    def __call__(self, tokens, **kwargs):
        if self.full_step:
            if tokens.shape != self.shape or kwargs:
                raise ValueError('complete-step replay requires its fixed batch and no routing overrides')
            if self.static_step is None:
                from model.runtime.static_baseline_step import StaticBaselineStep
                self.static_step = StaticBaselineStep(self.model, self.compiled, self.optimizer, tokens)
            return self.static_step(tokens)
        if self.backbone is not None:
            kwargs['stage_backbone'] = self.backbone
        model = self.compiled if tokens.shape == self.shape else self.model
        return model(tokens, self.group_size, **kwargs)

    def finish_step(self):
        if self.backbone is not None:
            self.backbone.step_boundary()

    def stats(self):
        return self.backbone.stats() if self.backbone is not None else None

    def close(self):
        if self.backbone is not None:
            self.backbone.clear()
        if self.static_step is not None:
            import torch
            torch.cuda.synchronize()
            self.static_step = None
        self.compiled = self.model
