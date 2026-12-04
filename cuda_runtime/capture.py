"""Model-independent capture with private cotangents and owned input buffers."""
from contextlib import nullcontext
import types
import torch

# Diagnostics installs its scoped journal here; ordinary capture does no logging.
_JOURNAL = None


def prepare_capture():
    """Trim inactive ordinary allocations only at an approved capture boundary."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def capture_forward(function,static,*,dtype=None,warmup=3):
    """Shared forward-only capture; adapters supply already-owned input buffers."""
    from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
    device=static[0].device;stream=torch.cuda.Stream(device=device)
    current=torch.cuda.current_stream(device);stream.wait_stream(current)
    journal=_JOURNAL
    if journal is not None:
        journal.helper('helper_capture_begin','forward',warmup_stream=journal.stream(stream),
                       current_stream=journal.stream(current))
    def autocast():return nullcontext() if dtype is None else torch.autocast('cuda',dtype=dtype,cache_enabled=False)
    with torch.cuda.stream(stream),torch.no_grad(),autocast():
        for _ in range(warmup):function(*static)
    current.wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream),torch.no_grad(),autocast():output=function(*static)
    if journal is not None:
        journal.helper('helper_capture_end','forward',graph=id(graph),
                       warmup_stream=journal.stream(stream),pool=journal.pool_of(graph))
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


def staging_sample(value):
    """Own ordinary/gapped layouts; expanded reads use independent dense staging."""
    if any(size > 1 and stride == 0 for size, stride in zip(value.shape, value.stride())):
        return torch.zeros_like(value, memory_format=torch.contiguous_format)
    if torch._debug_has_internal_overlap(value) == 1:
        raise ValueError('capture input has unsupported overlapping non-expanded strides')
    return torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=value.device).zero_()


def capture_autograd(module, inputs, borrowed=None, resources=(), *,
                     dtype=torch.bfloat16, pool=None, prepare_capture=prepare_capture,
                     stream=None, lease=None, enable_annotations=False):
    from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
    from cuda_runtime.lifetime import OwnedReplay
    from cuda_runtime.staging import BorrowedInputs
    borrowed = borrowed or {}
    journal = _JOURNAL
    if journal is not None:
        journal.helper('helper_capture_begin', 'autograd', current_stream=journal.stream(), dtype=str(dtype))
    annotation = nullcontext
    if enable_annotations:
        from torch.cuda import graph_annotations
        if not graph_annotations.is_available():
            raise RuntimeError('CUDA graph kernel annotations requested but unavailable')
        annotation = lambda: graph_annotations.mark_kernels(type(module).__name__)
    if prepare_capture is not None:
        prepare_capture()  # Approved boundary, before parameter/sample staging.
    named = tuple(module.named_parameters())
    names = tuple(name for name, parameter in named)
    parameters = tuple(parameter for name, parameter in named)
    leaves = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
    samples = tuple((x.detach() if i in borrowed else staging_sample(x)).requires_grad_(x.requires_grad)
                    for i, x in enumerate(inputs))
    surface = (*samples, *leaves)
    required = tuple(x for x in surface if x.requires_grad)
    def autocast():
        return nullcontext() if dtype is None else torch.autocast('cuda', dtype=dtype, cache_enabled=False)
    def function(*values):
        with annotation():
            return torch.func.functional_call(module, dict(zip(names, values[len(inputs):])), values[:len(inputs)])
    stream = torch.cuda.Stream(device=inputs[0].device) if stream is None else stream
    current = torch.cuda.current_stream(inputs[0].device)
    stream.wait_stream(current)
    # Native helper warmup contracts: source forward and autograd.grad are both
    # warmed under the exact capture stream, dtype and parameter-leaf surface.
    with torch.cuda.stream(stream), torch.enable_grad(), autocast():
        for _ in range(2):
            value = function(*surface)
            outputs = (value,) if isinstance(value, torch.Tensor) else tuple(value)
            differentiable = tuple(x for x in outputs if x.requires_grad)
            grads = torch.autograd.grad(differentiable, required,
                grad_outputs=tuple(torch.empty_like(x) for x in differentiable),
                allow_unused=True) if differentiable else (None,) * len(required)
        output_meta = tuple((x.shape, x.dtype, x.device, x.requires_grad) for x in outputs)
        participating = tuple(x is not None for x in grads)
        single = isinstance(value, torch.Tensor)
        del value, outputs, differentiable, grads
    current.wait_stream(stream)
    warmup_peak_allocated = torch.cuda.max_memory_allocated(inputs[0].device)
    # Cotangents are outside graph-private scratch. Lease serialization permits
    # sharing this small equal-contract bank across bucket members, while returned
    # gradients are cloned before any upstream/native accumulation consumes them.
    bank_key = (tuple((x.shape, x.stride(), x.dtype, x.device, x.requires_grad) for x in surface),
                output_meta, participating)
    bank = {} if lease is None else lease._cotangents
    if bank_key not in bank:
        output_grads = tuple(torch.empty(shape, dtype=kind, device=device) if grad else None
                             for shape, kind, device, grad in output_meta)
        input_grads = tuple(torch.empty_like(x) if active else None
                            for x, active in zip(required, participating))
        bank[bank_key] = output_grads, input_grads
    output_grads, input_grads = bank[bank_key]
    if pool is None:
        pool = torch.cuda.graph_pool_handle()
    fwd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd, pool=pool, stream=stream, enable_annotations=enable_annotations), torch.enable_grad(), autocast():
        value = function(*surface)
    static_outputs = (value,) if single else tuple(value)
    active_outputs = tuple(x for x in static_outputs if x.requires_grad)
    bwd = torch.cuda.CUDAGraph() if active_outputs else None
    if bwd is not None:
        with torch.cuda.graph(bwd, pool=pool, stream=stream, enable_annotations=enable_annotations), torch.enable_grad(), autocast():
            captured = torch.autograd.grad(active_outputs, required,
                grad_outputs=tuple(x for x in output_grads if x is not None), allow_unused=True)
            for private, actual in zip(input_grads, captured):
                if private is not None:
                    private.copy_(actual)
        del captured
    flags = tuple(x.requires_grad for x in surface)
    metadata = tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad)
                     for x in (*inputs, *parameters))
    outputs_require_grad = tuple(x.requires_grad for x in static_outputs)

    class Graphed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, graphs, *actual):
            forward_graph, ctx.backward_graph = graphs
            if tuple((x.device, x.dtype, x.shape, x.stride(), x.requires_grad) for x in actual) != metadata:
                raise RuntimeError('captured input metadata changed')
            ctx.set_materialize_grads(False)
            for static, source in zip(surface, actual):
                if static.data_ptr() != source.data_ptr():
                    static.copy_(source)
            forward_graph.replay()
            result = tuple(x.detach() for x in static_outputs)
            ctx.mark_non_differentiable(*(x for x, active in zip(result, outputs_require_grad) if not active))
            return result

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, *incoming):
            if ctx.backward_graph is None:
                return (None,) * (len(surface) + 1)
            for private, actual in zip(output_grads, incoming):
                if private is not None:
                    if actual is None:
                        private.zero_()
                    else:
                        private.copy_(actual)
            ctx.backward_graph.replay()
            iterator = iter(input_grads)
            return (None, *tuple((None if (gradient := next(iterator)) is None else gradient.clone())
                         if active else None for active in flags))

    def replay(*actual):
        values = Graphed.apply((fwd, bwd), *actual)
        return values[0] if single else values
    if journal is not None:
        journal.helper('helper_capture_end', 'autograd', current_stream=journal.stream(),
                       replay=type(replay).__name__)
    owned = OwnedReplay(replay, parameters, resources,
        input_contract=BorrowedInputs.capture(inputs, borrowed) if borrowed else None)
    owned.graphs = (fwd,) if bwd is None else (fwd, bwd)
    owned.module = module
    owned.static_inputs = samples
    owned.static_tensors = replay_tensors(replay, parameters)
    owned.producers = tuple(binding.owner for binding in borrowed.values())
    owned.capture_stream = stream
    owned.capture_memory = dict(warmup_peak_allocated=warmup_peak_allocated)
    owned.cotangent_key = bank_key
    if lease is not None:
        lease.register(owned)
    return owned
