"""Bounded replay after the final gate; upstream middle policy stays differentiable."""
import time
import torch
from experiments.training_telemetry import record_capacity
from torch import nn
from torch.nn import functional as F
from execution.cache import ReplayCache
from experiments.region_graph import capture_region,attention_resources
from experiments.residency_adapter import training_resources,forward_resources
from execution.spec import Allocation,TensorSpec


class NestedDecoderRegion(nn.Module):
    def __init__(self,model,top_slots,ablate,save_scores):
        super().__init__();self.model=model;self.top_slots=top_slots;self.ablate=ablate;self.save_scores=save_scores
    def forward(self,tokens,fine,middle,first,second):
        scores,costs=self.model.decode_nested(tokens,fine,middle,first,second,self.top_slots,self.ablate)
        if self.save_scores:self.scores=scores.detach()
        return costs


class NestedDecoderGraphs:
    """Selected graphs use bounded deferred eviction; reward outputs own cloned costs.

    Keys include both compressed capacities. No graph with a different context
    or insufficient capacity may serve a request. No sampling or data-dependent
    scalar extraction occurs inside capture.
    """
    def __init__(self,model,selected_max=4,reward_max=16,bucket=1024,reward_gib=16,bucket_rows=True,
                 reward_admission_hits=None):
        if reward_admission_hits is not None and (type(reward_admission_hits) is not int or not 1<=reward_admission_hits<=32):
            raise ValueError('reward admission hits must be a positive integer between 1 and 32')
        self.model=model;self.bucket=bucket;self.bucket_rows=bucket_rows
        self.logical_rows=0;self.physical_rows=0
        self.maxima={True:selected_max,False:reward_max}
        self.caches={mode:ReplayCache(self.maxima[mode],admission_hits=4 if mode else (reward_admission_hits or 4),
                     training=mode,resources=training_resources if mode else forward_resources) for mode in (True,False)}
        self.graphs={mode:cache.entries for mode,cache in self.caches.items()}
        self.demand={mode:cache.demand for mode,cache in self.caches.items()}
        self.selected_retirement=self.caches[True].retirement
        self.calls={True:0,False:0};self.hits={True:0,False:0};self.captures={True:0,False:0}
        self.compatible={True:0,False:0};self.capture_ms={True:0.,False:0.}
        self.pool_bytes={};self.pool_rows={};self.reward_budget=int(reward_gib*2**30);self.evictions=0;self.rejections=0;self.last_budget_decision=None
    @staticmethod
    def signature(inputs,ablate,rows=None):
        values=[]
        for i,x in enumerate(inputs):
            shape=tuple(x.shape)
            if rows is not None:shape=(rows,*shape[1:])
            if i==2:shape=(*shape[:2],shape[-1]) # middle capacity excluded
            if i==4:shape=shape[:2]             # native middle mask capacity excluded
            values.append((x.device,x.dtype,x.requires_grad,shape))
        return tuple(values),ablate
    def reserve_sources(self,tokens,fine,middle,logical,top_count,ablate=False):
        """Plan source gathers before the model materializes their large tensors."""
        cache=self.caches[torch.is_grad_enabled()]
        if cache.residency is None:return
        physical=logical if torch.is_grad_enabled() or not self.bucket_rows else 1 << (logical-1).bit_length()
        length=tokens.size(1);n=middle.size(2)
        n1=self.model.coarse_slots(n,length,self.bucket);n2=self.model.coarse_slots(top_count,n,self.bucket)
        one=length*tokens.element_size()+length*fine.size(-1)*fine.element_size()+n*middle.size(-1)*middle.element_size()+length+n
        grad=torch.is_grad_enabled();flags=(False,grad and getattr(fine,'requires_grad',False),grad and getattr(middle,'requires_grad',False),False,False)
        allocation=Allocation((physical,length,n1,n2),(ablate,n1==0,n2==0,flags))
        serving=None
        if cache.entries and self.model.training and fine.is_cuda and cache.replay_allowed and torch.is_autocast_enabled('cuda'):
            specs=(TensorSpec.contiguous(tokens.device,tokens.dtype,(physical,length)),
                TensorSpec.contiguous(fine.device,fine.dtype,(physical,1,length,fine.size(-1)),flags[1]),
                TensorSpec.contiguous(middle.device,middle.dtype,(physical,1,n,middle.size(-1)),flags[2]),
                TensorSpec.contiguous(tokens.device,torch.bool,(physical,1,length)),
                TensorSpec.contiguous(tokens.device,torch.bool,(physical,1,n)))
            request=((self.signature(specs,ablate),n1==0,n2==0),n1,n2)
            serving=cache.serving_key(request,signature=lambda k:k[0],minimum=(n1,n2),capacity=lambda k:k[1:],cost=lambda k:k[1]+k[2])
        cache.residency.reserve(cache,allocation,logical*one,stage='gather',serving=serving)
    def _resources(self,n1,n2,length,device):
        resources=[]
        if n2:resources+=attention_resources([self.model.stages[2]],n2,device)
        if n1:resources+=attention_resources([self.model.middle_post],n1,device)
        if self.model.post is not None:resources+=attention_resources([self.model.post],length,device)
        return resources
    def _evict_reward(self,key,*,synchronize=True):
        if synchronize:torch.cuda.synchronize()
        del self.graphs[False][key];self.pool_bytes.pop(key,None);self.pool_rows.pop(key,None)
        self.demand[False].forget(key);self.evictions+=1
        if self.caches[False].residency is not None:self.caches[False].residency.dirty=True
    def __call__(self,tokens,fine,middle,first,second,top_count,ablate=False):
        grad=torch.is_grad_enabled();self.calls[grad]+=1
        n1=self.model.coarse_slots(middle.size(2),tokens.size(1),self.bucket)
        n2=self.model.coarse_slots(top_count,middle.size(2),self.bucket)
        logical=tokens.size(0)
        physical=logical
        if not grad:
            self.logical_rows+=logical
            physical=(1 << (logical-1).bit_length()) if self.bucket_rows else logical
            self.physical_rows+=physical
        inputs=(tokens,fine,middle,first,second)
        # Empty tiers must never reuse nonempty graphs: grad=None and zero
        # gradients have different AdamW skip/decay semantics.
        signature=(self.signature(inputs,ablate,physical),n1==0,n2==0);request=(signature,n1,n2)
        cache=self.caches[grad];demand=cache.demand;admit=cache.observe(request);graphs=cache.entries
        row_padding=physical*sum(x[0].numel()*x.element_size() for x in inputs) if physical!=logical else 0
        middle_padding=physical*n1*(middle.size(-1)*middle.element_size()+second.element_size()) if n1!=middle.size(2) else 0
        cache.describe(request,(physical,tokens.size(1),n1,n2),semantic=(ablate,n1==0,n2==0,tuple(x.requires_grad for x in inputs)),staging_bytes=row_padding+middle_padding)
        eligible=(self.model.training and fine.is_cuda and torch.is_autocast_enabled('cuda')
                  and torch.get_autocast_dtype('cuda')==torch.bfloat16 and self.maxima[grad]>0 and cache.replay_allowed)
        key=cache.resolve(request,admit,enabled=eligible,signature=lambda k:k[0],
            minimum=(n1,n2),capacity=lambda k:k[1:],cost=lambda k:k[1]+k[2])
        if key!=request:self.compatible[grad]+=1
        if cache.residency is not None:
            allocation=Allocation((physical,tokens.size(1),key[1],key[2]),(ablate,key[1]==0,key[2]==0))
            middle_padding=physical*key[1]*(middle.size(-1)*middle.element_size()+second.element_size()) if key[1]!=middle.size(2) else 0
            cache.residency.proposals.add((cache,key))
            try:cache.residency.reserve(cache,allocation,row_padding+middle_padding,stage='padding')
            finally:cache.residency.proposals.discard((cache,key))
        if physical!=logical:
            def pad_rows(x):return torch.cat((x,x.new_zeros(physical-logical,*x.shape[1:])),dim=0)
            tokens,fine,middle,first,second=map(pad_rows,(tokens,fine,middle,first,second))
        def padded(capacity):
            delta=capacity-middle.size(2)
            if not delta:return tokens,fine,middle,first,second
            return (tokens,fine,F.pad(middle,(0,0,0,delta)),first,F.pad(second,(0,delta)))
        def record_capacity(lower,upper):
            prefix='selected' if grad else 'reward'
            record_capacity(self.model,prefix+'_level0',physical,lower)
            record_capacity(self.model,prefix+'_level1',physical,upper)
        values=padded(key[1])
        if cache.residency is not None:cache.residency.resume(cache,key)
        if eligible and key not in graphs and admit and cache.allow_capture(key):
            if not grad:
                from execution.accounting import cache_footprint
                estimate=0
                if self.pool_bytes:
                    nearest=min(self.pool_bytes,key=lambda k:abs(k[1]-n1)+abs(k[2]-n2))
                    # Measured footprint extrapolation guides cache victims only.
                    scale=max(1.,n1/max(1,nearest[1]) if nearest[1] else 1.,
                              n2/max(1,nearest[2]) if nearest[2] else 1.)
                    estimate=self.pool_bytes[nearest]*tokens.size(0)/self.pool_rows[nearest]*scale
                while graphs and (len(graphs)>=self.maxima[False] or
                                  cache_footprint(self.pool_bytes,graphs)['total_bytes']+estimate>self.reward_budget):
                    self._evict_reward(demand.victim(graphs))
            # Only measured cache residency is budgeted; real OOMs propagate.
            if len(graphs)<self.maxima[grad]:
                began=cache.captured()
                resources=self._resources(n1,n2,tokens.size(1),fine.device)
                region=NestedDecoderRegion(self.model,n2,ablate,grad)
                if grad:
                    replay=capture_region(region,values)
                    entry=(replay,resources,region)
                else:
                    static=tuple(x.detach().clone() for x in values)
                    from execution.capture import capture_forward
                    graph,output=capture_forward(region,static,dtype=torch.bfloat16)
                    entry=(graph,static,output,resources,region)
                graphs[request]=entry;self.captures[grad]+=1
                self.capture_ms[grad]+=cache.capture_finished(began)
                if not grad:
                    pool=entry[0].pool()
                    self.pool_rows[request]=tokens.size(0)
                    self.pool_bytes[request]=sum(s['total_size'] for s in torch.cuda.memory_snapshot() if tuple(s['segment_pool_id'])==tuple(pool))
                    from execution.accounting import cache_footprint
                    while cache_footprint(self.pool_bytes,graphs)['total_bytes']>self.reward_budget and len(graphs)>1:
                        victim=demand.victim([k for k in graphs if k!=request])
                        self._evict_reward(victim)
                    footprint=cache_footprint(self.pool_bytes,graphs)
                    self.last_budget_decision=dict(reason='retained',budget_bytes=self.reward_budget,**footprint)
                    if footprint['total_bytes']>self.reward_budget:
                        graph.replay();value=output[:logical].clone()
                        self.last_budget_decision['reason']='single_entry_exceeds_cache_budget'
                        self._evict_reward(request);del entry,graph,static,output,resources,region
                        torch.cuda.empty_cache();self.rejections+=1
                        record_capacity(n1,n2)
                        return None,value
                key=request
        if eligible and key in graphs:
            record_capacity(key[1],key[2])
            self.hits[grad]+=1;cache.accessed(key)
            if grad:
                replay,_,region=graphs[key];costs=replay(*values)
                return region.scores,costs
            graph,static,output,_,_=graphs[key]
            for dst,src in zip(static,values):dst.copy_(src)
            graph.replay()
            return None,output[:logical].clone() # Must survive later forward-only evictions.
        record_capacity(values[2].size(2),n2)
        scores,costs=self.model.decode_nested(*values,n2,ablate)
        return scores[:logical],costs[:logical]
    def stats(self):
        return {name:dict(calls=self.calls[g],hits=self.hits[g],captures=self.captures[g],capture_ms=self.capture_ms[g],
                         shapes=len(self.graphs[g]),compatible_hits=self.compatible[g],
                         eviction_waits=self.selected_retirement.blocked if g else 0,
                         capacities=[list(k[1:]) for k in self.graphs[g]],evictions=self.selected_retirement.evictions if g else self.evictions,
                         pool_GiB=None if g else sum(self.pool_bytes.values())/2**30,
                         logical_rows=None if g else self.logical_rows,physical_rows=None if g else self.physical_rows,
                         admission_rejections=0 if g else self.rejections,
                         last_budget_decision=None if g else self.last_budget_decision)
                for name,g in [('selected',True),('reward',False)]}
    def step_boundary(self):
        self.caches[True].finish()

    def clear(self):
        torch.cuda.synchronize()
        for g in (True,False):self.caches[g].reset()
        self.pool_bytes.clear();self.pool_rows.clear();self.selected_retirement.pending=None
