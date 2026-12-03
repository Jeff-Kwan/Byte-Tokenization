"""Thin hierarchy adapters for explicit allocation and resource contracts."""
import torch
from cuda_runtime.residency import ResidencyManager
from cuda_runtime.spec import Resources
from cuda_runtime.lifetime import OwnedReplay


from cuda_runtime.regions import TrainingEntry, ForwardEntry, retained_tensors
from cuda_runtime.regions import training_resources as owner_resources


def training_resources(entry):
    return entry.inventory() if isinstance(entry, TrainingEntry) else owner_resources(entry)


def forward_resources(entry):
    return entry.inventory()


def attach_residency(runtime):
    def shared():
        from model.runtime.region_graph import attention_owners
        return (*runtime.model.parameters(),*runtime.model.buffers(),*retained_tensors(attention_owners(runtime.model)))
    manager=ResidencyManager(shared_resources=shared);runtime.residency=manager
    def registered(cache,name,release,resources,features,dependencies=()):
        def described(key):return cache.allocations[key].capacity
        manager.register(cache,name,described,release,resources=resources,features=features,dependencies=dependencies)
    def training(cache,name,owner,features,dependencies=(),after=None):
        def release(key):
            del owner.graphs[key];cache.demand.forget(key)
            if cache.retirement is not None:cache.retirement.evictions+=1
            if hasattr(owner,'bucket_evictions'):owner.bucket_evictions+=1
            if after is not None:after()
        registered(cache,name,release,training_resources,features,dependencies)
    sequence=lambda s:(*s,s[0]*s[1])
    decoder=lambda s:(*s,s[0]*s[1],s[0]*s[2])
    group=lambda s:(*s,s[0]*s[1]*s[2])
    prior=[]
    for i,level in enumerate(runtime.levels):
        def retain(level=level):level.sources.retain(level.resident_owners())
        training(level.cache,f'encoder{i}',level,sequence if i==0 else decoder,tuple(prior),retain)
        prior.append(f'encoder{i}')
        def release(key,level=level):
            del level.preparation_graphs[key];level.preparation_demand.forget(key)
            level.preparation_retirement.evictions+=1;level.sources.retain(level.resident_owners())
        registered(level.preparation_cache,f'preparation{i}',release,training_resources,sequence,tuple(prior))
        prior.append(f'preparation{i}')
    if runtime.selected:training(runtime.selected.cache,'selected',runtime.selected,decoder,tuple(prior))
    if runtime.reward:registered(runtime.reward.cache,'reward',lambda key:runtime.reward._evict(key,synchronize=False),forward_resources,decoder,(*prior,'selected'))
    if runtime.result:training(runtime.result.cache,'result',runtime.result,group,(*prior,'selected','reward'))
    if runtime.layout:registered(runtime.layout.cache,'layout',lambda key:release_layout(runtime.layout,key),forward_resources,group,('encoder0',))


def release_layout(owner,key):
    del owner.graphs[key];owner.demand.forget(key);owner.retirement.evictions+=1
