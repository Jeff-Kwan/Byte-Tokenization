"""Thin hierarchy adapters for explicit allocation and resource contracts."""
import torch
from execution.residency import ResidencyManager
from execution.spec import Resources
from execution.lifetime import OwnedReplay


def retained_tensors(values):
    """Tensor leaves in declared resources, including public BlockMask tuples."""
    pending=[values];result=[];seen=set()
    while pending:
        value=pending.pop()
        if id(value) in seen:continue
        seen.add(id(value))
        if isinstance(value,torch.Tensor):result.append(value)
        elif isinstance(value,OwnedReplay):continue  # Dependencies, not owned copies.
        elif isinstance(value,(tuple,list)):pending.extend(value)
        elif isinstance(value,dict):pending.extend(value.values())
        elif hasattr(value,'as_tuple'):pending.extend(value.as_tuple())
    return tuple(result)


def training_resources(entry):
    owner=entry if isinstance(entry,OwnedReplay) else entry[0]
    return Resources(owner=owner,dependencies=getattr(owner,'producers',()),
                     tensors=(*getattr(owner,'static_tensors',getattr(owner,'static_inputs',())),*retained_tensors(getattr(owner,'resources',()))))


def forward_resources(entry):
    graph,static,_,*rest=entry
    resources=rest[0] if rest else ()
    return Resources(dependencies=tuple(x for x in resources if isinstance(x,OwnedReplay)),
                     tensors=(*static,*retained_tensors(resources)),pools=(tuple(graph.pool()),))


def attach_residency(runtime):
    def shared():
        from experiments.region_graph import attention_owners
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
    nested=lambda s:(*s,s[0]*s[1],s[0]*s[2],s[0]*s[3])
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
    if runtime.result:training(runtime.result.cache,'result',runtime.result,group,(*prior,'selected','reward','nested_selected','nested_reward'))
    if runtime.layout:registered(runtime.layout.cache,'layout',lambda key:release_layout(runtime.layout,key),forward_resources,group,('encoder0',))
    if runtime.nested:
        n=runtime.nested
        def release(key):
            del n.graphs[True][key];n.demand[True].forget(key);n.selected_retirement.evictions+=1
        registered(n.caches[True],'nested_selected',release,training_resources,nested,tuple(prior))
        registered(n.caches[False],'nested_reward',lambda key:n._evict_reward(key,synchronize=False),forward_resources,nested,(*prior,'nested_selected'))


def release_layout(owner,key):
    del owner.graphs[key];owner.demand.forget(key);owner.retirement.evictions+=1
