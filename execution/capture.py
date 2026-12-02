"""Model-independent differentiable CUDA capture with private cotangent staging."""
import torch
import types
from contextlib import nullcontext


def capture_forward(function,static,*,dtype=None,warmup=3):
    """Shared forward-only capture; adapters supply already-owned input buffers."""
    from execution.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
    device=static[0].device;stream=torch.cuda.Stream(device=device)
    current=torch.cuda.current_stream(device);stream.wait_stream(current)
    def autocast():return nullcontext() if dtype is None else torch.autocast('cuda',dtype=dtype,cache_enabled=False)
    with torch.cuda.stream(stream),torch.no_grad(),autocast():
        for _ in range(warmup):function(*static)
    current.wait_stream(stream);torch.cuda.synchronize();torch.cuda.empty_cache()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph),torch.no_grad(),autocast():output=function(*static)
    return graph,output


def replay_tensors(replay,parameters=()):
    """Inventory tensors held by a callable's capture/autograd closures.

    PyTorch's graph backward cotangents can live outside its private pools.
    Traverse function closures and autograd methods, never modules/globals or
    tensor grad_fn graphs. Existing references only; no copies or new buffers.
    """
    excluded={(p.device,p.untyped_storage().data_ptr()) for p in parameters}
    pending=[replay];seen=set();tensors={}
    while pending:
        value=pending.pop()
        if id(value) in seen:continue
        seen.add(id(value))
        if isinstance(value,torch.Tensor):
            key=(value.device,value.untyped_storage().data_ptr())
            if key not in excluded:tensors[key]=value
        elif isinstance(value,(tuple,list)):pending.extend(value)
        elif isinstance(value,dict):pending.extend(value.values())
        elif isinstance(value,types.FunctionType):
            pending.extend(cell.cell_contents for cell in (value.__closure__ or ()))
        elif isinstance(value,type) and issubclass(value,torch.autograd.Function):
            pending.extend(getattr(value,name) for name in ('forward','backward'))
    return tuple(tensors.values())


def capture_autograd(module, inputs, borrowed=None, resources=(),*,dtype=torch.bfloat16):
    """Capture independent surfaces, or read-only producer-owned inputs.

    Borrowing requires cache keys tied to storage identity and producer lifetime
    references. Only the adapters supplying persistent replay outputs use it;
    eager tensors retain independent staging. Backward cotangents stay private.
    """
    from execution.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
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
    with (nullcontext() if dtype is None else torch.autocast('cuda', dtype=dtype, cache_enabled=False)):
        replay = torch.cuda.make_graphed_callables(forward, (*samples, *leaves),
                    num_warmup_iters=2, allow_unused_input=True)
    from execution.lifetime import OwnedReplay
    from execution.staging import BorrowedInputs
    contract=BorrowedInputs.capture(inputs,borrowed) if borrowed else None
    owned=OwnedReplay(replay,parameters,resources,input_contract=contract)
    owned.module=module
    owned.static_inputs=samples
    owned.static_tensors=replay_tensors(replay,parameters)
    owned.producers=tuple(binding.owner for binding in borrowed.values())
    return owned
