"""CPU sparse-fusion bounds/oracle controls; no CUDA cuda_runtime."""
import copy
import pytest
import torch
from model.architecture.slot_fusion import SlotCrossAttentionFusion,_fourway


@pytest.mark.parametrize('length,capacity',[(1,0),(129,128),(511,256)])
def test_sparse_slot_metadata_covers_adversarial_routes_and_own_gradients(length,capacity):
    previous=torch.get_num_threads();torch.set_num_threads(1)
    try:
        torch.manual_seed(430)
        actual=SlotCrossAttentionFusion(128,128,heads=4,backend='native')
        oracle=copy.deepcopy(actual)
        # Shared fine route and a noncontiguous byte/channel view.
        fine=torch.randn(2,1,length,256)[...,::2].requires_grad_()
        coarse=torch.randn(2,3,capacity,128,requires_grad=True)
        masks=torch.zeros(2,3,length,dtype=torch.bool)
        if capacity:
            masks[0,0,-1]=True
            masks[0,1,:min(31,capacity)]=True
            if length==511:masks[0,1,129:256]=True # five KV tiles in one Q tile
            masks[0,2,::3]=True
            masks[1,0,:min(capacity,length//2)]=True
            masks[1,1,-min(capacity,length//2):]=True
        fine2=fine.detach().clone().requires_grad_();coarse2=coarse.detach().clone().requires_grad_()
        values=actual.prepare(fine,coarse,masks)
        normalized,q,k,v,patch,counts,indices=values
        assert int(counts.min())>=1 and int(counts.max())<=5
        assert int(indices.min())>=0 and int(indices.max())<(k.size(2)+127)//128
        if length==511:assert int(counts.max())==5
        # Independently enumerate every usable key, including first/dummy slots.
        for b in range(6):
            for tile in range((length+127)//128):
                positions=patch[b,tile*128:min(length,(tile+1)*128),0]
                keys=positions[:,None]*4+torch.arange(4)[None]
                assert int(keys.max())<k.size(2)
                needed=set((keys//128).flatten().tolist())
                served=set(indices[b,0,tile,:int(counts[b,0,tile])].tolist())
                assert needed==served
        output=actual.finish(_fourway(q,k,v,patch[:,:,0]),normalized,False)
        # Flex backward consumes transposed block metadata. Independently invert
        # the active KV lists, including partial tiles and repeated inactive tail.
        from torch.nn.attention.flex_attention import BlockMask
        bm=BlockMask.from_kv_blocks(counts,indices,BLOCK_SIZE=128,seq_lengths=(length,k.size(2)))
        for b in range(6):
            reverse={key:set() for key in range((k.size(2)+127)//128)}
            for tile in range(counts.size(2)):
                for key in indices[b,0,tile,:int(counts[b,0,tile])].tolist():reverse[key].add(tile)
            for key,needed in reverse.items():
                served=set(bm.q_indices[b,0,key,:int(bm.q_num_blocks[b,0,key])].tolist())
                assert needed==served
        expected=oracle(fine2,coarse2,masks)
        torch.testing.assert_close(output,expected,atol=2e-6,rtol=2e-5)
        cotangent=torch.randn_like(output)/output.numel()
        (output*cotangent).sum().backward();(expected*cotangent).sum().backward()
        for left,right in [(fine,fine2),(coarse,coarse2),*zip(actual.parameters(),oracle.parameters())]:
            assert (left.grad is None)==(right.grad is None)
            if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=2e-6,rtol=2e-4)
    finally:torch.set_num_threads(previous)
