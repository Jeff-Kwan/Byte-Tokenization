import pytest
import torch

from model.attention_hierarchy import AttentionHierarchy

pytestmark = [pytest.mark.compile, pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention needs CUDA")]


@pytest.mark.parametrize("depths,integration", [((2,), "film"), ((1,1), "film")])
def test_attention_scales_causal_loss_and_gradients(depths, integration):
    torch.manual_seed(1234)
    model = AttentionHierarchy(depths, scale_integration=integration).cuda()
    tokens = torch.randint(256, (2, 137), device="cuda")
    actions = None
    if len(depths) == 2:
        mask = torch.zeros(2, 2, 137, device="cuda", dtype=torch.bool)
        mask[:, 0, 2::3] = True
        mask[:, 1, 4::5] = True
        actions = (mask,)
    result = model(tokens, 2, actions=actions)
    # Training with actions uses the hardwired selected-route contract: only slot zero
    # carries byte-NTP logits. The full group is still scored for routing.
    assert result["logits"].shape == (2, 1, 137, 256)
    assert torch.isfinite(result["loss"])
    if actions:
        with torch.no_grad():
            evaluation = model(tokens, 2, actions=actions)
        # Evaluation/no-grad keeps the ordinary full-group output path.
        assert evaluation["logits"].shape == (2, 2, 137, 256)
    result["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    for stage in model.stages:
        for block in stage:
            assert block.attention.qkv.weight.grad.abs().sum() > 0
            assert block.mlp[0].weight.grad.abs().sum() > 0
    changed = tokens.clone()
    changed[:, 80:] = (changed[:, 80:] + 31) % 256
    # Training-mode causality: selected-route (slot-zero) logits must not depend on future
    # bytes, compared like-for-like against another selected-route training call.
    future_train = model(changed, 2, actions=actions)
    torch.testing.assert_close(result["logits"][:, :, :80], future_train["logits"][:, :, :80])
    if actions:
        with torch.no_grad():
            eval_future = model(changed, 2, actions=actions)
        # Eval/no-grad keeps the full-group path; compare like-for-like across eval calls.
        assert eval_future["logits"].shape == (2, 2, 137, 256)
        torch.testing.assert_close(evaluation["logits"][:, :, :80], eval_future["logits"][:, :, :80])
        with torch.no_grad():
            empty = model(tokens, 2, actions=(torch.zeros_like(actions[0]),))
            fine = model.merge.skip_norm(model.stages[0](model.embedding(tokens)))[:, None].expand(-1, 2, -1, -1)
            merged = fine if integration == "film" else model.merge.project(torch.cat((fine, torch.zeros_like(fine)), dim=-1))
            reference = model.readout(merged)
            torch.testing.assert_close(empty["logits"], reference)
    else:
        with torch.no_grad():
            reference = model.readout(model.out_norm(model.stages[0](model.embedding(tokens))))[:, None]
        torch.testing.assert_close(result["logits"], reference)
        assert result["route_loss"] == 0


def test_post_fusion_blocks_keep_causal_byte_logits():
    torch.manual_seed(1234)
    model = AttentionHierarchy((1, 2), post_depth=1).cuda()
    tokens = torch.randint(256, (2, 137), device="cuda")
    mask = torch.zeros(2, 2, 137, device="cuda", dtype=torch.bool)
    mask[:, 0, 2::3] = True
    result = model(tokens, 2, actions=(mask,))
    assert result["logits"].shape == (2, 1, 137, 256)
    with torch.no_grad():
        evaluation = model(tokens, 2, actions=(mask,))
    assert evaluation["logits"].shape == (2, 2, 137, 256)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all(), name
    changed = tokens.clone()
    changed[:, 80:] = (changed[:, 80:] + 31) % 256
    # Training-mode causality on the selected-route contract (Bx1 training vs Bx1 training).
    future = model(changed, 2, actions=(mask,))
    torch.testing.assert_close(result["logits"][:, :, :80], future["logits"][:, :, :80])


def test_threshold_emission_matches_known_masks():
    torch.manual_seed(7)
    model = AttentionHierarchy((1, 2)).cuda().eval()
    tokens = torch.randint(256, (2, 96), device="cuda")
    with torch.no_grad():
        fine = model.stages[0](model.embedding(tokens))[:, None]
        probability = model.gates[0](fine).squeeze(-1).float().sigmoid()
        masks = probability >= .5
        emitted = model(tokens, 1, threshold=.5)
        replayed = model(tokens, 1, actions=(masks,))
    torch.testing.assert_close(emitted["logits"], replayed["logits"])
    torch.testing.assert_close(emitted["actions"][0].float(), masks.float())
