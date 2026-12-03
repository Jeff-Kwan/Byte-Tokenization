import copy
import pytest
import torch
from model.architecture.scale_integration import FiLMFusion,align_completed


def test_film_formula_and_missing_context():
    m=FiLMFusion(32,64);m.use_compile=False
    fine=torch.randn(2,1,8,32);coarse=torch.randn(2,1,2,64)
    closed=torch.zeros(2,1,8,dtype=torch.bool);closed[:,:,2]=True;closed[:,:,6]=True
    a,b=align_completed(m.modulation(m.coarse_norm(coarse)),closed).chunk(2,-1)
    torch.testing.assert_close(m(fine,coarse,closed),m.skip_norm(fine)*(1+a)+b)
    torch.testing.assert_close(m(fine,coarse[:,:,:0],torch.zeros_like(closed)),m.skip_norm(fine))
