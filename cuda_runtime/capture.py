"""Model-independent capture with private cotangents and owned input buffers."""
from contextlib import nullcontext
import types
import weakref
import torch

# Diagnostics installs its scoped journal here; ordinary capture does no logging.
_JOURNAL = None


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


def capture_autograd(module, inputs, borrowed=None, resources=(),*,dtype=torch.bfloat16, enable_annotations=False):
    """Capture independent surfaces, or read-only producer-owned inputs.

    Borrowing requires cache keys tied to storage identity and producer lifetime
    references. Only the adapters supplying persistent replay outputs use it;
    eager tensors retain independent staging. Backward cotangents stay private.
    """
    from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
    borrowed=borrowed or {}
    journal=_JOURNAL
    if journal is not None:
        journal.helper('helper_capture_begin','autograd',current_stream=journal.stream(),
                       dtype=str(dtype))
    named = tuple(module.named_parameters())
    names = tuple(name for name, _ in named)
    parameters = tuple(parameter for _, parameter in named)
    # Native module capture retains the original forward autograd graph, keeping
    # capture-stream AccumulateGrad nodes attached to real parameters. Isolate
    # those nodes with storage-sharing leaves; optimizer parameters stay intact.
    leaves = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
    samples = tuple((x.detach() if i in borrowed else torch.zeros_like(x)).requires_grad_(x.requires_grad)
                    for i,x in enumerate(inputs))
    annotation = nullcontext
    if enable_annotations:
        from torch.cuda import graph_annotations
        if not graph_annotations.is_available():
            raise RuntimeError('CUDA graph kernel annotations requested but unavailable')
        annotation = lambda: graph_annotations.mark_kernels(type(module).__name__)
    def forward(*values):
        args, weights = values[:len(inputs)], values[len(inputs):]
        with annotation():
            return torch.func.functional_call(module, dict(zip(names, weights)), args)
    # Discover native forward/backward pools without retaining temporary
    # autotuning graphs that may be captured during warmup.
    graphs=[]
    handle=torch.cuda.graphs.register_graph_capture_end_hook(lambda graph:graphs.append(weakref.ref(graph)))
    try:
        with (nullcontext() if dtype is None else torch.autocast('cuda', dtype=dtype, cache_enabled=False)):
            replay = torch.cuda.make_graphed_callables(forward, (*samples, *leaves),
                        num_warmup_iters=2, allow_unused_input=True,
                        **({'enable_annotations': True} if enable_annotations else {}))
    finally:
        handle.remove()
    if journal is not None:
        journal.helper('helper_capture_end','autograd',current_stream=journal.stream(),
                       replay=type(replay).__name__)
    from cuda_runtime.lifetime import OwnedReplay
    from cuda_runtime.staging import BorrowedInputs
    contract=BorrowedInputs.capture(inputs,borrowed) if borrowed else None
    owned=OwnedReplay(replay,parameters,resources,input_contract=contract)
    owned.graphs=tuple({id(graph):graph for ref in graphs if (graph:=ref()) is not None}.values())
    owned.module=module
    owned.static_inputs=samples
    owned.static_tensors=replay_tensors(replay,parameters)
    owned.producers=tuple(binding.owner for binding in borrowed.values())
    return owned
