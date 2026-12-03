import copy
import pytest
import torch
from torch.nn import functional as F
from model.architecture.pooling import MeanQueryAttentionPool, FlexMeanQueryAttentionPool


def reference(pool, hidden, ends, rows=None):
    groups=[]
    for batch in range(ends.size(0)):
        routes=[]
        for route in range(ends.size(1)):
            h=hidden[batch if rows is None else rows[batch],0 if hidden.size(1)==1 else route]
            patches=[]
            for lo,hi in zip(ends[batch,route,:-1],ends[batch,route,1:]):
                chunk=h[int(lo):int(hi)]
                if not len(chunk):
                    patches.append(pool.output(h.new_zeros(pool.output.in_features)));continue
                q=pool.query(pool.query_norm(chunk.mean(0)))[None,None].unflatten(-1,(pool.heads,-1)).transpose(1,2)
                norm=pool.kv_norm(chunk)
                k=pool.key(norm)[None].unflatten(-1,(pool.heads,-1)).transpose(1,2)
                v=pool.value(norm)[None].unflatten(-1,(pool.heads,-1)).transpose(1,2)
                value=F.scaled_dot_product_attention(q,k,v).transpose(1,2).flatten(2)[0,0]
                patches.append(pool.output(value))
            routes.append(torch.stack(patches))
        groups.append(torch.stack(routes))
    return torch.stack(groups).float()


@pytest.mark.parametrize('native_routes,select',[(1,False),(3,False),(1,True)])
def test_mean_query_sdpa_outputs_gradients_and_optimizer(native_routes,select):
    torch.manual_seed(4)
    a=MeanQueryAttentionPool(8,12,heads=2);b=copy.deepcopy(a)
    x=torch.randn(2,native_routes,11,8,requires_grad=True);y=x.detach().clone().requires_grad_()
    ends=torch.tensor([[[0,1,4,8,8],[0,2,6,9,10],[0,0,1,7,11]]]*2)
    rows=torch.tensor([1,0]) if select else None
    want=reference(a,x,ends,rows);got=b(y,ends,rows=rows)
    torch.testing.assert_close(got,want,atol=2e-6,rtol=2e-5)
    dy=torch.randn_like(want);want.backward(dy);got.backward(dy)
    torch.testing.assert_close(x.grad,y.grad,atol=3e-6,rtol=3e-5)
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=3e-5)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.1) for m in (a,b)]
    for opt in opts:opt.step()
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-5)


@pytest.mark.parametrize('native_routes', [1, 2])
def test_shared_patch_query_selects_endpoints_before_kv_rows(native_routes):
    from torch.utils._python_dispatch import TorchDispatchMode
    torch.manual_seed(55)
    pool=FlexMeanQueryAttentionPool(8,12,2)
    other=copy.deepcopy(pool)
    x=torch.randn(2,native_routes,11,8,requires_grad=True)
    y=x.detach().clone().requires_grad_()
    rows=torch.tensor([1,0,1])
    ends=torch.tensor([[[0,0,3,7,11],[0,2,2,6,9]]]*3)
    prepared=pool.prepare(x);operations=[]
    class Indexing(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.index.Tensor and args[0] is prepared[2]:
                operations.append('endpoints')
            if func is torch.ops.aten.index_select.default and any(args[0] is t for t in prepared[:2]):
                operations.append('kv_rows')
            assert not (func is torch.ops.aten.index_select.default and args[0] is prepared[2])
            return func(*args, **(kwargs or {}))
    with Indexing():
        actual=pool.forward_prepared(prepared,ends,rows=rows)
    assert operations==['endpoints','kv_rows','kv_rows']
    expected=reference(other,y,ends,rows)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    cotangent=torch.randn_like(actual)
    actual.backward(cotangent);expected.backward(cotangent)
    for a,b in [(x.grad,y.grad),*((p.grad,q.grad) for p,q in zip(pool.parameters(),other.parameters()))]:
        torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
