"""Context-isolated compilation of native FlexAttention; dynamic sequence lengths."""
import types
import torch
from torch.nn.attention.flex_attention import flex_attention


def _attention(query, key, value, block_mask, score_mod, kernel_options=None):
    return flex_attention(query, key, value, block_mask=block_mask, score_mod=score_mod, kernel_options=kernel_options)


class CompiledAttention:
    """Each layer owns retained variants with independent Dynamo code objects.

    Geometry, layout and execution context are stable keys. Ordinary non-singleton
    batch/sequence lengths remain dynamic. Whole-model compile traces native
    FlexAttention directly instead of nesting this Python dispatch.
    """
    def __init__(self):
        self.variants = {}

    @staticmethod
    def _tensor_key(x):
        return (x.device, x.dtype, x.requires_grad, x.shape[1], x.shape[-1],
                tuple(n <= 1 for n in x.shape), x.stride(-1),
                tuple(sorted(range(x.ndim), key=lambda i: (abs(x.stride(i)), i))))

    def __call__(self, query, key, value, *, block_mask, score_mod=None, kernel_options=None):
        if torch.compiler.is_compiling():
            return _attention(query, key, value, block_mask, score_mod, kernel_options)
        signature = (torch.is_grad_enabled(), torch.is_autocast_enabled('cuda'),
                     torch.get_autocast_dtype('cuda'), torch.is_autocast_cache_enabled(),
                     tuple(self._tensor_key(x) for x in (query, key, value)),
                     getattr(block_mask.mask_mod, '__code__', None),
                     getattr(score_mod, '__code__', None),getattr(block_mask, 'BLOCK_SIZE', None),
                     tuple(sorted((kernel_options or {}).items())))
        compiled = self.variants.get(signature)
        if compiled is None:
            code = _attention.__code__.replace(co_name=f'attention_variant_{len(self.variants)}')
            fn = types.FunctionType(code, _attention.__globals__, code.co_name)
            compiled = torch.compile(fn, fullgraph=True, dynamic=True)
            self.variants[signature] = compiled
        return compiled(query, key, value, block_mask, score_mod, kernel_options)
