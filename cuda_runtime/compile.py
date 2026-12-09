"""Compile actual module methods with isolated semantic contexts.

No model imports or mathematical reconstruction. Adapters prepare resources and
supply the module/method; native PyTorch guards trace architecture changes.
"""
import types
import functools
import shlex
import torch


def _guard_cpp_paths():
    """Quote generated source/output paths omitted by the 2.15 command builder.

    Inductor subsequently shlex-splits this command. This guard changes only
    command quoting, never generated math, compilation flags or cache ownership.
    """
    from torch._inductor.cpp_builder import CppBuilder
    original=CppBuilder.get_command_line
    if getattr(original,'_quoted_cache_paths',False):return
    @functools.wraps(original)
    def command(builder):
        value=original(builder)
        paths=(*getattr(builder,'_quoted_source_paths',builder._orig_source_paths),builder._target_file)
        return _quote_command_paths(value,paths)

    command._quoted_cache_paths=True
    CppBuilder.get_command_line=command
    initializer=CppBuilder.__init__
    @functools.wraps(initializer)
    def initialize(builder,name,sources,*args,**kwargs):
        initializer(builder,name,sources,*args,**kwargs)
        builder._quoted_source_paths=(sources,) if isinstance(sources,str) else tuple(sources)
    CppBuilder.__init__=initialize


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
            _guard_cpp_paths()
            code = _call_method.__code__.replace(co_name=f'{self.name}_variant_{len(self.variants)}')
            function = types.FunctionType(code, _call_method.__globals__, code.co_name)
            options = dict(fullgraph=self.fullgraph, dynamic=self.dynamic)
            if self.backend is not None:
                options['backend'] = self.backend
            compiled = torch.compile(function, **options)
            self.variants[key] = compiled
        return compiled(module, self.name, *args)


def _quote_command_paths(command,paths):
    """One original-command pass: a source may prefix its .gch target."""
    import re
    variants=[]
    for path in sorted(set(paths),key=len,reverse=True):
        if any(c.isspace() for c in path):
            variants.extend((shlex.quote(path),'"'+path+'"',path))
    if not variants:return command
    pattern='|'.join(re.escape(value) for value in variants)
    originals=set(paths)
    return re.sub(pattern,lambda match:shlex.quote(match[0]) if match[0] in originals else match[0],command)
