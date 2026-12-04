"""Register hierarchy regions with the shared residency coordinator."""
from cuda_runtime.residency import ResidencyManager
from cuda_runtime.regions import retained_tensors



def attach_residency(runtime):
    def shared():
        from model.runtime.region_graph import attention_owners
        return (*runtime.model.parameters(),*runtime.model.buffers(),*retained_tensors(attention_owners(runtime.model)))
    manager=ResidencyManager(shared_resources=shared);runtime.residency=manager
    def register(cache,name,features,dependencies=(),after=None,release=None):
        def drop(key):
            if release is not None:release(key)
            else:del cache.entries[key];cache.demand.forget(key)
            if after is not None:after()
        manager.register(cache,name,lambda key:cache.allocations[key].capacity,drop,
            resources=lambda entry:entry.inventory(),features=features,dependencies=dependencies)
    sequence=lambda s:(*s,s[0]*s[1])
    decoder=lambda s:(*s,s[0]*s[1],s[0]*s[2])
    group=lambda s:(*s,s[0]*s[1]*s[2])
    upstream=runtime.upstream
    retain=lambda:upstream.sources.retain(upstream.resident_owners())
    register(upstream.cache,'encoder0',sequence,after=retain)
    register(upstream.preparation_cache,'preparation0',sequence,('encoder0',),retain)
    prior=('encoder0','preparation0')
    downstream = getattr(runtime, 'downstream', None)
    register(runtime.selected.cache,'selected',decoder,prior,
             release=downstream._release if downstream is not None else None)
    if downstream is not None:
        manager.register_shared(downstream.cache, capture_pool_metadata=lambda key: dict(pool=downstream.lease._pool,
            stream=downstream.lease._capture_stream),
            capture_producer_ids=lambda key: tuple(binding[1][0] for binding in key[-1]))
    if runtime.reward:
        register(runtime.reward.cache,'reward',decoder,(*prior,'selected'),release=runtime.reward._release)
    register(runtime.result.cache,'result',group,(*prior,'selected','reward'))
    register(runtime.layout.cache,'layout',group,('encoder0',))
