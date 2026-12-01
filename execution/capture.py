"""Model-independent differentiable CUDA capture with private cotangent staging."""
import torch


def capture_autograd(module, inputs, borrowed=None, resources=()):
    """Capture independent surfaces, or read-only producer-owned inputs.

    Borrowing requires cache keys tied to storage identity and producer lifetime
    references. Only the adapters supplying persistent replay outputs use it;
    eager tensors retain independent staging. Backward cotangents stay private.
    """
    borrowed=borrowed or {}
    named = tuple(module.named_parameters())
    names = tuple(name for name, _ in named)
    parameters = tuple(parameter for _, parameter in named)
    leaves = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
    samples = tuple((x.detach() if i in borrowed else torch.zeros_like(x)).requires_grad_(x.requires_grad)
                    for i,x in enumerate(inputs))
    def forward(*values):
        args, weights = values[:len(inputs)], values[len(inputs):]
        return torch.func.functional_call(module, dict(zip(names, weights)), args)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        replay = torch.cuda.make_graphed_callables(forward, (*samples, *leaves),
                    num_warmup_iters=2, allow_unused_input=True)
    from execution.lifetime import OwnedReplay
    owned=OwnedReplay(replay,parameters,resources)
    owned.module=module
    owned.producers=tuple(binding.owner for binding in borrowed.values())
    return owned
