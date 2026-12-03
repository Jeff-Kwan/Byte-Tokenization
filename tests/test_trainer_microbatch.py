"""CPU trainer/runtime lifecycle controls for optimizer-step microbatches."""
import pytest
from argparse import Namespace
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.lifetime import OwnedReplay
from cuda_runtime.residency import ResidencyManager
from cuda_runtime.spec import Resources
from model.runtime.backbone_graph import AttentionBackboneGraphs


class Memory:
    def __init__(self):self.live=0;self.high=0
    def allocated(self):return self.live
    def peak(self):return self.high
    def reset_segment(self):self.high=self.live
    def snapshot(self):return []
    def available(self,snapshot):return 10**12
    def synchronize(self):pass
    def collect(self):pass


def test_chunk_measurements_cover_remaining_optimizer_step_and_keep_pins():
    memory=Memory();manager=ResidencyManager(memory);cache=ReplayCache(4)
    owner=OwnedReplay(lambda x:x.square());cache.entries['full']=owner
    manager.register(cache,'encoder',lambda k:cache.allocations[k].capacity,
        lambda k:cache.entries.pop(k),resources=lambda value:Resources(owner=value))
    manager.begin_chunk();cache.describe('full',(2,8));cache.resolve('full',False)
    # Pin a retained serving owner while measuring native suffix allocation.
    manager.current.add((cache,'full'));memory.high=100
    manager.execution['skipped_in_next_chunk']=('native',(2,8))
    manager.begin_chunk()
    assert manager.step_clock==1 and manager.chunk_clock==2 and manager.calibrating
    assert (cache,'full') in manager.current
    assert not manager.execution and not manager.requests and not manager.phase_names
    memory.live=20
    cache.describe('tail',(1,3));cache.resolve('tail',False)
    memory.high=300  # Backward/optimizer peak after both forwards.
    manager.end_step()
    assert manager.step_clock==1 and not manager.current
    # First chunk reserves the future300 peak; later chunk subtracts20 already live.
    assert dict(manager.observations['encoder'])=={(2,8):300,(1,3):280}
    assert manager.native_steps[0][0]=={'encoder':(2,8)}
    assert manager.operating[cache][-1][2]==(2,8)


@pytest.mark.slow
def test_actual_trainer_accumulates_microbatches_and_short_tail_in_one_runtime_step(tmp_path,monkeypatch):
    from experiments.tools import experiment
    runtimes=[];optimizers=[]

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.tensor(.2,dtype=torch.float64))
            self.gates=torch.nn.ModuleList([torch.nn.Identity()])
        def forward(self,tokens,routes,stage_backbone=None):
            assert stage_backbone is not None, 'short chunks must keep runtime instrumentation'
            # Only the CUDA flag is simulated: actual arithmetic/backward/AdamW
            # are CPU. This exercises the real runtime.encode lifecycle prologue.
            tag=SimpleNamespace(is_cuda=True,values=tokens)
            fine,_,_=stage_backbone.encode(tag)
            loss=(fine/255).square().mean()
            actions=(torch.zeros(tokens.size(0),routes,tokens.size(1),dtype=torch.bool),)
            return dict(loss=loss,byte_loss=loss,coarse_loss=None,route_loss=loss*0,
                actions=actions,probabilities=tuple(a.float()+.25 for a in actions),
                eligible=tuple(torch.ones_like(a) for a in actions))

    class Runtime:
        encode=AttentionBackboneGraphs.encode
        def __init__(self,model,*args,**kwargs):
            self.model=model;self.residency=ResidencyManager(Memory());self.cache=ReplayCache(4)
            self.records=[];self.boundaries=[];self.upstream=self.consume
            for shape in ((2,5),(1,3)):
                self.cache.describe(shape,shape)
                self.cache.entries[shape]=OwnedReplay(lambda x,w:x.double()*w,(model.weight,))
            self.residency.register(self.cache,'encoder',lambda key:key,
                lambda key:self.cache.entries.pop(key),resources=lambda owner:Resources(owner=owner))
            runtimes.append(self)
        def consume(self,tag):
            assert not self.residency.execution, 'prior chunk contexts must not leak'
            tokens=tag.values;shape=tuple(tokens.shape)
            self.cache.observe(shape)
            self.cache.resolve(shape,False,enabled=self.cache.replay_allowed)
            if self.cache.replay_allowed:
                self.cache.accessed(shape);fine=self.cache.entries[shape](tokens)
            else:fine=tokens.double()*self.model.weight
            self.records.append((self.residency.step_clock,self.residency.chunk_clock,
                shape,self.residency.calibrating,frozenset(self.residency.current)))
            return fine,None,None
        def stats(self):return dict(step=self.residency.step_clock,chunks=self.residency.chunk_clock)
        def step_boundary(self):
            self.boundaries.append(self.residency.step_clock)
            self.residency.end_step();self.cache.finish()
        def clear(self):self.cache.reset();self.residency.clear_step()

    model=Model();reference=deepcopy(model)
    config=Namespace(steps=2,length=5,batch_size=5,microbatch_size=2,eval_windows=1,
        log_every=1,head_dim=2,width=4,checkpoint_every=250,layers_per_scale=[[1,1]],
        group_size=3,lambda_route=1.,lr=.001,seed=23,
        cuda_graph_selected=True,cuda_graph_backbone=True,optimize_routes=True,deduplicate_routes=True,
        data='unused',eval_split='validation',full_validation=False,
        epochs=None,cosine=False,log_details_every=0)
    original_optimizer=experiment.make_optimizer
    def optimizer(*args,**kwargs):
        value=original_optimizer(*args,**kwargs);optimizers.append(value);return value
    monkeypatch.setattr(experiment,'models',lambda *args:{'test':model})
    monkeypatch.setattr(experiment,'make_optimizer',optimizer)
    monkeypatch.setattr(experiment,'AttentionBackboneGraphs',Runtime)
    monkeypatch.setattr(experiment,'open_bytes',lambda *args:np.arange(23,dtype=np.uint8))
    monkeypatch.setattr(experiment,'training_batches',lambda *args:iter([[0,5,10,15,20]]*2))
    monkeypatch.setattr(experiment,'initial_reference',lambda *args:{})
    monkeypatch.setattr(experiment,'evaluate_models',lambda *args:{'done':True})
    report=experiment.train(config,tmp_path/'training',torch.device('cpu'))
    report.pop('runtime',None)  # provenance record is additive (task-7)
    assert report=={'done':True}

    reference_optimizer=original_optimizer(reference,.001,1.,None,weight_decay=.01)
    for _ in range(2):
        reference_optimizer.zero_grad(set_to_none=True)
        for starts,length in (([0,5],5),([10,15],5),([20],3)):
            tokens=torch.stack([torch.arange(start,start+length,dtype=torch.float64) for start in starts])
            ((tokens*reference.weight/255).square().mean()*len(starts)/5).backward()
        reference_optimizer.step()
    torch.testing.assert_close(model.weight,reference.weight,rtol=0,atol=1e-14)
    for name in ('step','exp_avg','exp_avg_sq'):
        torch.testing.assert_close(optimizers[0].state[model.weight][name],
            reference_optimizer.state[reference.weight][name],rtol=0,atol=1e-14)
    runtime=runtimes[0]
    assert runtime.boundaries==[1,2]
    assert [(step,chunk,shape,calibrating) for step,chunk,shape,calibrating,_ in runtime.records]==[
        (1,1,(2,5),True),(1,2,(2,5),True),(1,3,(1,3),True),
        (2,1,(2,5),False),(2,2,(2,5),False),(2,3,(1,3),False)]
    assert len(runtime.records[-1][-1])==2  # Full and tail owners pinned together.
