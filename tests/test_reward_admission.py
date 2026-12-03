from cuda_runtime.regions import ForwardEntry
from types import SimpleNamespace
"""CPU stubs verify adapter vetoes preserve compatible replay and planning."""
import pytest
import torch
from model.runtime.backbone_graph import RewardGraphs


def test_reward_staging_never_overwrites_changed_borrowed_producer():
    from cuda_runtime.lifetime import OwnedReplay
    from cuda_runtime.staging import BorrowedInputs,BufferBinding,TensorMetadata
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
    cache.graphs['entry']=object()
    cache.entry_shared_key['entry']='shared';cache.shared_refs['shared']=1
    cache.shared_inputs['shared']={};cache.pool_bytes['entry']=1
    cache.pool_shapes['entry']=(1,1)
    cache._evict('entry',synchronize=False)
    assert not cache.graphs and not cache.shared_inputs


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
    cache.graphs[resident]=ForwardEntry(SimpleNamespace(replay=lambda:None),inputs,torch.zeros(1,1,8))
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
    from model.runtime.backbone_graph import AttentionBackboneGraphs
    for constructor in (
            lambda: RewardGraphs(None,4,admission_hits=bad),
            lambda: AttentionBackboneGraphs(None,reward_admission_hits=bad)):
        with pytest.raises(ValueError,match='integer between 1 and 32'):
            constructor()


def test_reward_admission_override_reaches_runtime():
    from model.architecture.attention_hierarchy import AttentionHierarchy
    from model.runtime.backbone_graph import AttentionBackboneGraphs
    model=AttentionHierarchy((1,1),dim=8,heads=1)
    model.optimize_routes=True
    graph=AttentionBackboneGraphs(model,selected_replay=True,reward_replay=True,
                                 reward_admission_hits=7)
    cache=graph.reward.cache
    assert cache.demand.admission_hits==7
    assert [cache.observe('same') for _ in range(7)]==[False]*6+[True]


@pytest.mark.parametrize('veto', ['retry', 'cooldown','budget','budget_lost'])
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
            if veto.startswith('budget'):return True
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
        cache.graphs[resident] = ForwardEntry(replay, static, torch.full((4, 1, 8), 9.), contract=__import__('cuda_runtime.staging',fromlist=['BorrowedInputs']).BorrowedInputs.capture((tokens,fine,rows,masks),{}))
    if veto == 'retry':
        cache.retry_after[request] = 100
    elif veto == 'cooldown':
        cache.demand.cooldown=64
        cache.demand.captured()
    else:
        def decline(*args):
            if veto=='budget_lost':cache.graphs.clear()
            return False
        monkeypatch.setattr(cache,'_reserve_for',decline)

    result = cache(tokens, fine, rows, masks, False, emission_count=2, max_rows=4)
    assert list(cache.demand.recent) == [request]  # Requested demand is preserved.
    assert cache.captures == 0
    if compatible and veto!='budget_lost':
        torch.testing.assert_close(result, torch.full((2, 1, 8), 9.))
        assert replay.replays == 1 and model.native_calls == 0
        assert cache.compatible_hits == 1 and resident in cache.graphs
        assert planner.serving == [resident] and planner.native_plans == 0
    else:
        torch.testing.assert_close(result, masks[:, None].float())
        assert model.native_calls == 1 and replay.replays == 0
        assert planner.serving == ([resident,None] if compatible else [None])
        assert planner.native_plans == 1


@pytest.fixture
def reward_capture_stub(monkeypatch):
    """Exercise the adapter on CPU; only capture and allocator APIs are fake.

    Scheduler, staging, budget accounting and served values are the real code.
    A separate tiny CUDA control verifies actual graph lifetime and cuda_runtime.
    """
    class Model(torch.nn.Module):
        post=None
        def __init__(self):
            super().__init__()
            self.scale=torch.nn.Parameter(torch.ones(()))
            self.stages=torch.nn.ModuleList([torch.nn.Identity(),torch.nn.Identity()])
        @staticmethod
        def coarse_slots(n,length,grid):return n
        def _packed_route_objective(self,tokens,fine,rows,masks,*args,**kwargs):
            return None,(masks.float()*self.scale)[:,None]

    def capture(function,static,**kwargs):
        output=function(*static).clone()
        class Graph:
            def replay(self):output.copy_(function(*static))
            @staticmethod
            def pool():return (1,1)
        return Graph(),output

    import cuda_runtime.capture
    monkeypatch.setattr(cuda_runtime.capture,'capture_forward',capture)
    monkeypatch.setattr(torch,'is_autocast_enabled',lambda *args:True)
    monkeypatch.setattr(torch,'get_autocast_dtype',lambda *args:torch.bfloat16)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(torch.cuda,'memory_snapshot',lambda:[dict(segment_pool_id=(1,1),total_size=4096)])
    tokens=torch.zeros(1,128,dtype=torch.long)
    fine=torch.zeros(1,1,128,4).as_subclass(CpuCudaView)
    rows=torch.zeros(1,dtype=torch.long)
    def step(cache,count):
        mask=torch.arange(128)[None]<count
        value=cache(tokens,fine,rows,mask,False,emission_count=count).clone()
        torch.testing.assert_close(value[:,0],mask.float())
        return value
    return Model,step




def test_measured_oversized_reward_cache_rejection_can_return_later(reward_capture_stub):
    Model,step=reward_capture_stub
    cache=RewardGraphs(Model(),2,cache_gib=1e-6)
    for _ in range(10):step(cache,32)
    assert cache.captures==1 and cache.admission_rejections==1
    assert not cache.graphs and not cache.pool_bytes and not cache.shared_inputs
    assert cache.too_large
    # Rejection concerns retained cache overhead, not hardware cuda_runtime.
    # Changing the budget permits recapture after the normal cooldown.
    cache.byte_budget=2**20
    for _ in range(64):step(cache,32)
    assert cache.captures==2 and len(cache.graphs)==1
    assert cache.cache_footprint()['total_bytes']<=cache.byte_budget


def test_reward_budget_evicts_stale_demand_before_recent_fallback(monkeypatch):
    cache=RewardGraphs(torch.nn.Linear(1,1),2,cache_gib=1.)
    cache.graphs.update(common=ForwardEntry(SimpleNamespace(pool=lambda:(1,0)),(),None),stale=ForwardEntry(SimpleNamespace(pool=lambda:(2,0)),(),None))
    cache.pool_bytes.update(common=100,stale=100)
    cache.pool_shapes.update(common=(1,32),stale=(1,128))
    cache.demand.observe('common');cache.demand.accessed('common')
    # Merely serving stale's compatible capacity does not restore exact demand.
    cache.demand.accessed('stale')
    cache.demand.observe('candidate')
    victims=[]
    def release(key):
        victims.append(key)
        for values in (cache.graphs,cache.pool_bytes,cache.pool_shapes):del values[key]
    monkeypatch.setattr(cache,'_evict',release)
    assert cache._reserve_for(1,64,'candidate')
    assert victims==['stale'] and list(cache.graphs)==['common']
