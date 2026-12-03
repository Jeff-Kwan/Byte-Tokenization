import copy
import pytest
import torch
from torch.nn import functional as F
from model.pooling import MeanQueryAttentionPool, FlexMeanQueryAttentionPool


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


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
@pytest.mark.parametrize('kind',[MeanQueryAttentionPool,FlexMeanQueryAttentionPool])
def test_mean_query_compiled_capture(kind):
    from experiments.region_graph import capture_region
    torch.manual_seed(22)
    a=MeanQueryAttentionPool(32,64,2).cuda();b=kind(32,64,2).cuda();b.load_state_dict(a.state_dict())
    x=torch.randn(2,1,128,32,device='cuda',requires_grad=True)
    ends=torch.tensor([[[0,1,8,61,128],[0,0,3,7,90],[0,4,8,16,128]]]*2,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        want=reference(a,x,ends)
        want_grads=torch.autograd.grad(want.float().square().sum(),(x,*a.parameters()))
    want=want.detach();sample=x.detach().clone().requires_grad_()
    replay=capture_region(b,(sample,ends))
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        got=replay(sample,ends)
        grads=torch.autograd.grad(got.float().square().sum(),(sample,*b.parameters()))
    torch.testing.assert_close(got,want,atol=.008,rtol=.02)
    for p,q in zip(grads,want_grads):
        assert (p.float()-q.float()).norm()/q.float().norm().clamp_min(1e-8)<.03


def test_pool_uses_encoder_head_count():
    from model.attention_hierarchy import AttentionHierarchy
    model=AttentionHierarchy((1,1),dim=63,coarse_dim=96,heads=3,pooling_factory=MeanQueryAttentionPool)
    assert model.pooling[0].heads==3


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
@pytest.mark.parametrize('tile',[(128,128),(64,64),(32,64),(32,32)])
def test_flex_pool_cross_blocks_empty_queries_and_revisit(tile):
    from experiments.region_graph import capture_region
    torch.manual_seed(31)
    native=MeanQueryAttentionPool(32,64,2).cuda()
    flex=FlexMeanQueryAttentionPool(32,64,2,tile=tile).cuda();flex.load_state_dict(native.state_dict())
    h=torch.randn(2,1,513,32,device='cuda',requires_grad=True)
    offsets=[0,200]+list(range(201,321))+[320]*12
    ends=torch.tensor([[offsets,offsets]]*2,device='cuda')
    replay=capture_region(flex,(h,ends))
    for mask in (ends,torch.zeros_like(ends),ends):
        x=h.detach().clone().requires_grad_()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            a=native(x,mask);b=replay(h,mask)
            ga=torch.autograd.grad(a.square().sum(),(x,*native.parameters()))
            gb=torch.autograd.grad(b.square().sum(),(h,*flex.parameters()))
        torch.testing.assert_close(a,b,atol=.008,rtol=.02)
        for p,q in zip(ga,gb):
            assert (p.float()-q.float()).norm()/p.float().norm().clamp_min(1e-8)<.03


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
def test_flex_selected_rows_and_no_grad_metadata():
    torch.manual_seed(44)
    old=MeanQueryAttentionPool(32,64,2).cuda();new=FlexMeanQueryAttentionPool(32,64,2).cuda()
    new.load_state_dict(old.state_dict())
    x=torch.randn(2,1,129,32,device='cuda',requires_grad=True)
    y=x.detach().clone().requires_grad_()
    ends=torch.tensor([[[0,0,3,88,129]],[[0,7,30,30,120]],[[0,2,5,50,128]]],device='cuda')
    rows=torch.tensor([1,0,1],device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        a=old(x,ends,rows=rows);b=new(y,ends,rows=rows)
        ga=torch.autograd.grad(a.square().sum(),(x,*old.parameters()))
        gb=torch.autograd.grad(b.square().sum(),(y,*new.parameters()))
    torch.testing.assert_close(a,b,atol=.008,rtol=.02)
    for p,q in zip(ga,gb):assert (p-q).norm()/p.norm().clamp_min(1e-8)<.03
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        a=old(x,ends,rows=rows);b=new(y,ends,rows=rows)
    torch.testing.assert_close(a,b,atol=.008,rtol=.02)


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


def test_pool_uses_actual_norm_and_projection_modules_and_empty_queries():
    pool=FlexMeanQueryAttentionPool(8,12,2)
    pool.kv_norm=torch.nn.LayerNorm(8,elementwise_affine=False)
    pool.query_norm=torch.nn.LayerNorm(8,elementwise_affine=False)
    pool.key=torch.nn.Linear(8,8,bias=True)
    pool.query=torch.nn.Sequential(torch.nn.Linear(8,8,bias=True),torch.nn.SiLU())
    x=torch.randn(2,1,7,8,requires_grad=True)
    rows=torch.tensor([1,0,1]);ends=torch.tensor([[[0,0,3,7]]]*3)
    torch.testing.assert_close(pool(x,ends,rows=rows),reference(pool,x,ends,rows),atol=2e-6,rtol=2e-5)
    # No completed query slots avoids K/V row materialization and preserves None.
    pool.zero_grad(set_to_none=True)
    empty=pool(x,torch.zeros(3,1,1,dtype=torch.long),rows=rows)
    assert empty.shape==(3,1,0,12)
    empty.sum().backward()
    assert pool.key.weight.grad is None and pool.value.weight.grad is None


@pytest.mark.extended
@pytest.mark.compile
def test_pool_actual_methods_trace_changed_modules_and_dynamic_rows():
    """CPU eager compiler control; no Inductor build or CUDA work."""
    from execution.compile import CompiledMethod
    torch.manual_seed(81)
    native=MeanQueryAttentionPool(8,12,2)
    native.kv_norm=torch.nn.LayerNorm(8,elementwise_affine=False)
    native.query_norm=torch.nn.LayerNorm(8,elementwise_affine=False)
    native.key=torch.nn.Linear(8,8,bias=True)
    native.query=torch.nn.Sequential(torch.nn.Linear(8,8,bias=True),torch.nn.SiLU())
    fast=copy.deepcopy(native)
    prepare=CompiledMethod('_prepare',backend='eager')
    query=CompiledMethod('_patch_query',backend='eager')
    opts=[torch.optim.AdamW(m.parameters(),lr=1e-4) for m in (native,fast)]
    for length,row_count,patches in [(7,3,2),(11,2,3),(7,3,2)]:
        x=torch.randn(2,1,length,8,requires_grad=True)
        y=x.detach().clone().requires_grad_()
        rows=torch.tensor([1,0,1])[:row_count]
        points=([0,0,length] if patches==2 else [0,0,length//2,length])
        ends=torch.tensor(points)[None,None].expand(row_count,2,-1)
        for opt in opts:opt.zero_grad(set_to_none=True)
        expected=native(x,ends,rows=rows)
        keys,values,prefix=prepare(fast,y)
        q=query(fast,prefix,ends,rows)
        actual=fast.output(fast._attention(q,keys.index_select(0,rows),values.index_select(0,rows),ends)).float()
        torch.testing.assert_close(actual,expected)
        expected.square().sum().backward();actual.square().sum().backward()
        torch.testing.assert_close(x.grad,y.grad)
        for p,q in zip(native.parameters(),fast.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad)
        for opt in opts:opt.step()
        for p,q in zip(native.parameters(),fast.parameters()):
            torch.testing.assert_close(p,q)
            for field in ('step','exp_avg','exp_avg_sq'):
                torch.testing.assert_close(opts[0].state[p][field],opts[1].state[q][field])
    assert len(prepare.variants)==len(query.variants)==1
