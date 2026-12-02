"""CPU stubs verify adapter vetoes preserve compatible replay and planning."""
import pytest
import torch
from experiments.backbone_graph import RewardGraphs


def test_reward_staging_never_overwrites_changed_borrowed_producer():
    from execution.lifetime import OwnedReplay
    from execution.staging import BorrowedInputs,BufferBinding,TensorMetadata
    producer=torch.ones(1,1,8,4,requires_grad=True)
    owner=OwnedReplay(lambda x:x)
    binding=BufferBinding(owner,'hidden',TensorMetadata.of(producer))
    tokens=torch.full((1,8),2,dtype=torch.long)
    rows=torch.zeros(4,dtype=torch.long)
    masks=torch.ones(4,8,dtype=torch.bool)
    captured=(tokens,producer.detach(),rows,masks)
    contract=BorrowedInputs.capture(captured,{1:binding})
    static=(torch.zeros_like(tokens),producer.detach(),rows.clone(),masks.clone())
    changed=(tokens,torch.full_like(producer,7.).detach(),rows,masks)
    with pytest.raises(RuntimeError,match='borrowed replay input 1 differs'):
        RewardGraphs._copy_inputs(static,changed,4,4,contract)
    torch.testing.assert_close(producer,torch.ones_like(producer))
    assert not static[0].any()  # No earlier staging write happened either.

    # Actual detached metadata was captured, not the producer's grad=True
    # publication; smaller NON-borrowed route rows still pad as before.
    current=(tokens,producer.detach(),rows[:2],masks[:2])
    RewardGraphs._copy_inputs(static,current,2,4,contract)
    torch.testing.assert_close(static[0],tokens)
    assert static[3][:2].all() and not static[3][2:].any()
    torch.testing.assert_close(producer,torch.ones_like(producer))
    with pytest.raises(RuntimeError,match='borrowed replay input 1 differs'):
        RewardGraphs._copy_inputs(static,(tokens,producer,rows,masks),4,4,contract)


def test_reward_eviction_discards_borrowed_input_contract():
    cache=RewardGraphs(None,1)
    cache.graphs['entry']=object();cache.input_contracts['entry']=object()
    cache.entry_shared_key['entry']='shared';cache.shared_refs['shared']=1
    cache.shared_inputs['shared']={};cache.pool_bytes['entry']=1
    cache.pool_shapes['entry']=(1,1)
    cache._evict('entry',synchronize=False)
    assert not cache.graphs and not cache.input_contracts and not cache.shared_inputs


def test_missing_reward_contract_uses_captured_borrow_markers(monkeypatch):
    # Even if today's producer registry is empty, a captured alias must not
    # silently become an ordinary staging destination.
    from types import SimpleNamespace
    cache=RewardGraphs(SimpleNamespace(training=True,coarse_slots=lambda n,*args:n),4)
    tokens=torch.zeros(1,8,dtype=torch.long)
    producer=torch.ones(1,1,8,4).as_subclass(CpuCudaView)
    rows=torch.zeros(1,dtype=torch.long);masks=torch.ones(1,8,dtype=torch.bool)
    inputs=(tokens,producer,rows,masks)
    metadata=[(x.device,x.dtype,x.shape) for x in inputs]
    metadata[1]=(*metadata[1],('captured-producer',))
    resident=(tuple(metadata),2,False)
    cache.graphs[resident]=(SimpleNamespace(replay=lambda:None),inputs,torch.zeros(1,1,8),())
    monkeypatch.setattr(cache.cache,'resolve',lambda *args,**kwargs:resident)
    monkeypatch.setattr(torch,'is_autocast_enabled',lambda *args:True)
    monkeypatch.setattr(torch,'get_autocast_dtype',lambda *args:torch.bfloat16)
    with pytest.raises(RuntimeError,match='no capture-time input contract'):
        cache(tokens,torch.full_like(producer,7),rows,masks,False,emission_count=2)
    torch.testing.assert_close(producer,torch.ones_like(producer))


class CpuCudaView(torch.Tensor):
    # Exercise CUDA eligibility only; all storage/operations remain CPU.
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize('bad', [0, -1, 33, 1.5, True])
def test_reward_admission_range_validated_before_model_setup(bad):
    from experiments.backbone_graph import AttentionBackboneGraphs
    from experiments.multiscale_graph import NestedDecoderGraphs
    for constructor in (
            lambda: RewardGraphs(None,4,admission_hits=bad),
            lambda: NestedDecoderGraphs(None,reward_admission_hits=bad),
            lambda: AttentionBackboneGraphs(None,reward_admission_hits=bad)):
        with pytest.raises(ValueError,match='integer between 1 and 32'):
            constructor()


@pytest.mark.parametrize('scales', [2,3])
def test_reward_admission_override_reaches_both_runtime_paths(scales):
    from model.attention_hierarchy import AttentionHierarchy
    from model.multiscale_attention import MultiscaleAttentionHierarchy
    from experiments.backbone_graph import AttentionBackboneGraphs
    model=(AttentionHierarchy((1,1),dim=8,heads=1) if scales==2 else
           MultiscaleAttentionHierarchy((1,1,1),dim=8,heads=1))
    model.single_route_ntp=True;model.optimize_routes=True
    graph=AttentionBackboneGraphs(model,selected_replay=True,reward_replay=True,
                                 reward_admission_hits=7)
    cache=graph.reward.cache if scales==2 else graph.nested.caches[False]
    assert cache.demand.admission_hits==7
    assert [cache.observe('same') for _ in range(7)]==[False]*6+[True]


@pytest.mark.parametrize('veto', ['retry', 'cooldown'])
@pytest.mark.parametrize('compatible', [True, False])
def test_reward_capture_veto_preserves_serving_or_plans_native(monkeypatch, veto, compatible):
    class Model(torch.nn.Module):
        training = True
        native_calls = 0

        @staticmethod
        def coarse_slots(count, length, grid):
            return count

        def _packed_route_objective(self, tokens, fine, rows, masks, *args, **kwargs):
            self.native_calls += 1
            return None, masks[:, None].float()

    class Planner:
        active = True
        measuring = False

        def __init__(self):
            self.proposals = set()
            self.serving = []
            self.native_plans = 0

        def replay_allowed(self, cache):
            return True

        def before(self, cache, request, *, enabled, serving):
            self.serving.append(serving)
            self.native_plans += serving is None

        def allow_capture(self, *args):
            raise AssertionError('adapter-vetoed capture must never be proposed')

        def accessed(self, *args):
            pass

    class Graph:
        replays = 0

        def replay(self):
            self.replays += 1

    model = Model()
    cache = RewardGraphs(model, 4, bucket_rows=True, admission_hits=1)
    cache.demand.cooldown = 0  # Isolate the additional adapter-level veto.
    planner = Planner()
    cache.cache.residency = planner
    monkeypatch.setattr(torch, 'is_autocast_enabled', lambda *args: True)
    monkeypatch.setattr(torch, 'get_autocast_dtype', lambda *args: torch.bfloat16)
    tokens = torch.zeros(1, 8, dtype=torch.long)
    fine = torch.zeros(1, 1, 8, 4).as_subclass(CpuCudaView)
    rows = torch.zeros(2, dtype=torch.long)
    masks = torch.ones(2, 8, dtype=torch.bool)

    def key(count, slots):
        return (((tokens.device, tokens.dtype, tokens.shape),
                 (fine.device, fine.dtype, fine.shape),
                 (rows.device, rows.dtype, (count,)),
                 (masks.device, masks.dtype, (count, 8))), slots, False)

    request, resident = key(2, 2), key(4, 4)
    replay = Graph()
    if compatible:
        static = (tokens.clone(), fine.clone(), torch.zeros(4, dtype=torch.long),
                  torch.zeros(4, 8, dtype=torch.bool))
        cache.graphs[resident] = (replay, static, torch.full((4, 1, 8), 9.), ())
    if veto == 'retry':
        cache.retry_after[request] = 100
    else:
        cache.last_capture_call = 0

    result = cache(tokens, fine, rows, masks, False, emission_count=2, max_rows=4)
    assert list(cache.demand.recent) == [request]  # Requested demand is preserved.
    assert cache.captures == 0
    if compatible:
        torch.testing.assert_close(result, torch.full((2, 1, 8), 9.))
        assert replay.replays == 1 and model.native_calls == 0
        assert cache.compatible_hits == 1 and resident in cache.graphs
        assert planner.serving == [resident] and planner.native_plans == 0
    else:
        torch.testing.assert_close(result, masks[:, None].float())
        assert model.native_calls == 1 and replay.replays == 0
        assert planner.serving == [None] and planner.native_plans == 1
