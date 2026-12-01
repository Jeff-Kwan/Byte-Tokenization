import copy
import pytest
import torch
from model.attention_hierarchy import AttentionHierarchy
from experiments.region_graph import WholeModelGraphs

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA graphs')]


def test_whole_loss_gradients_adamw_dynamic_fallback():
    torch.manual_seed(54)
    a=AttentionHierarchy((2,),dim=32,heads=1,lambda_byte=.7).cuda()
    b=copy.deepcopy(a)
    a.compile_byte_objective();b.compile_byte_objective()
    graph=WholeModelGraphs(b,1)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in [a,b]]
    for length in [128,128,128,256,256,128]:
        t=torch.randint(256,(2,length),device='cuda');results=[]
        for model,opt,fn in zip([a,b],opts,[lambda x:a(x,1),graph]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):r=fn(t)
            if model is b:
                assert r['loss'].requires_grad and not r['byte_loss'].requires_grad
            r['loss'].backward();results.append(r)
        for key in ['loss','byte_loss']:
            torch.testing.assert_close(results[0][key],results[1][key],atol=2e-5,rtol=2e-4)
        for pa,pb in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(pa.grad,pb.grad,atol=2e-4,rtol=3e-3)
        for opt in opts:opt.step()
        for pa,pb in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(pa,pb,atol=3e-5,rtol=3e-4)
            for key in ['step','exp_avg','exp_avg_sq']:
                torch.testing.assert_close(opts[0].state[pa][key],opts[1].state[pb][key],atol=2e-5,rtol=3e-3)
    assert len(graph.graphs)==1 and graph.hits>=3
    b.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        r=graph(t);assert 'logits' in r
    graph.clear()
