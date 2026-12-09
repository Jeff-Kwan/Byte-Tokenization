"""One execution selection and lifecycle for training, profiling and load checks."""


class TrainingExecution:
    def __init__(self, model, optimizer, config):
        self.model, self.optimizer = model, optimizer
        self.group_size = config.group_size
        self.shape = (config.microbatch_size or config.batch_size, config.length)
        self.full_step = config.cuda_graph_train_step
        self.compiled = model
        self.backbone = self.static_step = None
        if config.compile_whole_baseline:
            if model.gates:
                raise ValueError('whole-baseline compilation requires a baseline')
            from model.runtime.baseline import compile_baseline
            self.compiled = compile_baseline(model, config.length)
        elif model.gates and config.compile and model.optimize_routes:
            from model.runtime.native_variable import NativeVariableRegions, ThreeScaleVariableRegions
            adapter = ThreeScaleVariableRegions if len(model.gates) == 2 else NativeVariableRegions
            self.backbone = adapter(model)

    def __call__(self, tokens, **kwargs):
        if self.full_step:
            if tokens.shape != self.shape or kwargs:
                raise ValueError('complete-step replay requires its fixed batch and no routing overrides')
            if self.static_step is None:
                from model.runtime.baseline import StaticBaselineStep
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
