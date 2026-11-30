"""Byte-resolution SWA baseline with normalized channel projections."""
from torch import nn
from model.attention_hierarchy import LocalAttentionBlock
from model.routed import RoutedByteModel


class VariableWidthAttentionBaseline(RoutedByteModel):
    def __init__(self, depths=(4,), *, widths=(32,64,64,32), dim=64, heads=2,
                 window=512, mlp_ratio=4, **kwargs):
        super().__init__()
        widths=tuple(widths)
        if tuple(depths)!=(len(widths),) or not widths:
            raise ValueError('layer widths must match a single baseline depth')
        if any(type(w) is not int or w < 1 or w % heads for w in widths):
            raise ValueError('positive layer widths must be divisible by the head count')
        if kwargs.get('post_depth',0):
            raise ValueError('variable-width baseline does not use post-fusion layers')
        self.embedding=nn.Embedding(256,widths[0])
        blocks=[LocalAttentionBlock(widths[0],heads,window,mlp_ratio)]
        for previous,width in zip(widths,widths[1:]):
            if previous!=width:
                blocks.extend([nn.RMSNorm(previous,eps=1e-5),nn.Linear(previous,width,bias=False)])
            blocks.append(LocalAttentionBlock(width,heads,window,mlp_ratio))
        self.stages=nn.ModuleList([nn.Sequential(*blocks)])
        self.out_norm=nn.RMSNorm(widths[-1],eps=1e-5)
        self.readout=nn.Linear(widths[-1],256,bias=False)
        self.layer_widths=widths

        self.lambda_byte=kwargs.get('lambda_byte',1.)
        self.scale_pool=None
        self.gates=nn.ModuleList()
        self.single_route_ntp=False

    def forward(self, tokens, group_size=1, **kwargs):
        hidden=self.out_norm(self.stages[0](self.embedding(tokens.long())))
        return self._result([hidden[:,None]],tokens,[])
