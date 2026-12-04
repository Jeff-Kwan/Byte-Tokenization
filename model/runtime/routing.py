"""Fixed-capacity layout and exact assembly of all sampled route costs."""
import torch


@torch.no_grad()
def restore_route_costs(selected_costs, reward_costs):
    """Assemble [B,G,L] costs in original window/route order without arithmetic."""
    if selected_costs.ndim != 3 or selected_costs.size(1) != 1:
        raise ValueError('expected selected costs [B,1,L]')
    batch, _, length = selected_costs.shape
    if reward_costs is None:
        return selected_costs.detach()
    if (reward_costs.ndim != 3 or reward_costs.shape[1:] != (1, length)
            or reward_costs.size(0) % batch or reward_costs.dtype != selected_costs.dtype
            or reward_costs.device != selected_costs.device):
        raise ValueError('reward costs must be complete window-major [B*(G-1),1,L] routes matching selected costs')
    return torch.cat((selected_costs, reward_costs.reshape(batch, -1, length)), dim=1)


@torch.compile(fullgraph=True, dynamic=True)
def route_layout(actions):
    """Keep every sampled route; report capacities without host observation.

    Slot zero is the differentiable NTP route. Reward IDs are window-major and
    exclude only slot zero. ``first`` is the identity layout used by telemetry.
    """
    batch, routes, _ = actions.shape
    first = torch.arange(routes, device=actions.device).expand(batch, -1)
    compact = (torch.arange(batch, device=actions.device)[:, None] * routes
               + torch.arange(1, routes, device=actions.device)[None, :]).flatten()
    counts = actions.sum(-1)
    reward_max = counts[:, 1:].max() if routes > 1 else counts.new_zeros(())
    metadata = torch.stack((counts.new_full((), batch * (routes - 1)),
                            counts[:, 0].max(), reward_max))
    return first, compact, metadata
