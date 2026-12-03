"""Window microbatch accumulation with independent gradient storage."""


def backward_microbatch(loss, model, *, weight, more_microbatches):
    """Weight a window-mean loss; preserve gradients before replay buffers are reused."""
    (loss * weight).backward()
    if more_microbatches:
        # CUDA graph backward may return views of persistent replay buffers.
        # A later forward can overwrite them, so own the accumulated storage.
        # Leave unused parameters at None to preserve AdamW's skip semantics.
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad = parameter.grad.detach().clone()
