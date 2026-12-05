"""Compile actual module methods with isolated semantic contexts.

No model imports or mathematical reconstruction. Adapters prepare resources and
supply the module/method; native PyTorch guards trace architecture changes.
"""
import types
import torch


def _call_method(module, name, *args):
    for parameter in module.parameters():
        torch._dynamo.mark_static(parameter)
    return getattr(module, name)(*args)


class CompiledMethod:
    """Compile an actual module method, preserving parameters and its semantics.

    This is a plain Python object, not another registered model module. Keep one
    per compiled method. Parameter dimensions are marked static when Dynamo
    traces the method; activation axes remain dynamic. Warmed Python dispatch does not traverse
    parameters: native guards track parameter and module mutations.
    ``backend='eager'`` allows quick compiler-contract controls without Inductor.
    """
    def __init__(self, name, *, backend=None, fullgraph=True, dynamic=True):
        self.name, self.backend = name, backend
        self.fullgraph, self.dynamic = fullgraph, dynamic
        self.variants = {}

    @staticmethod
    def argument_key(value):
        if isinstance(value, torch.Tensor):
            return (type(value), value.device, value.dtype, value.requires_grad,
                    value.ndim, tuple(n <= 1 for n in value.shape),
                    tuple(sorted(range(value.ndim), key=lambda i:(abs(value.stride(i)),i))))
        if isinstance(value, (tuple,list)):
            return (type(value),tuple(CompiledMethod.argument_key(x) for x in value))
        if isinstance(value, dict):
            return tuple((key,CompiledMethod.argument_key(x)) for key,x in sorted(value.items()))
        return value

    def __call__(self, module, *args):
        if torch.compiler.is_compiling():
            return getattr(module, self.name)(*args)
        key = (torch.is_grad_enabled(), torch.is_autocast_enabled('cuda'),
               torch.get_autocast_dtype('cuda'), torch.is_autocast_cache_enabled(),
               tuple(self.argument_key(x) for x in args))
        compiled = self.variants.get(key)
        if compiled is None:
            code = _call_method.__code__.replace(co_name=f'{self.name}_variant_{len(self.variants)}')
            function = types.FunctionType(code, _call_method.__globals__, code.co_name)
            options = dict(fullgraph=self.fullgraph, dynamic=self.dynamic)
            if self.backend is not None:
                options['backend'] = self.backend
            compiled = torch.compile(function, **options)
            self.variants[key] = compiled
        return compiled(module, self.name, *args)
