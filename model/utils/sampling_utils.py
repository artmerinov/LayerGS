import torch
from typing import Tuple, Optional


def sample_volume_gumbel(
    vol: torch.Tensor, 
    num_points: int, 
    temperature: float = 1.0,
    jitter_strength: float = 0.0,
    min_value_threshold: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample points from a volume using the Gumbel-max trick.
    
    Args:
        vol (torch.Tensor): A 3D tensor, shape (D, H, W).
        num_points (int): Number of points to sample.
        temperature (float): Temperature parameter controlling stochasticity (> 0). 
            Larger values result in more uniform sampling.
        jitter_strength (float): Optional jitter strength in normalized [-1, 1] coordinate space.
        min_value_threshold (float, optional): If provided, only voxels with values
            greater than this threshold will be considered for sampling.

    Returns:
        coords (torch.Tensor): Normalized coordinates in [-1, 1], shape (N, 3). 
            Order is (x, y, z) == (width, height, depth).
        values (torch.Tensor): Sampled values from the volume, shape (N). 
            Values correspond to sampled voxel locations.
    """
    assert vol.ndim == 3, "Input volume must be a 3D tensor"
    assert temperature > 0, "Temperature must be positive"

    D, H, W = vol.shape
    device = vol.device

    # Create a volume of scores for sampling.
    scores_vol = vol.clone()

    if min_value_threshold is not None:
        # Create a mask of valid voxels
        valid_mask = vol > min_value_threshold
        
        # Check if there are any valid voxels to sample from
        if not torch.any(valid_mask):
            raise ValueError(f"No voxels found above the threshold {min_value_threshold}.")
            
        # Set all invalid voxels to -inf so they will never be picked by topk
        scores_vol[~valid_mask] = -torch.inf

    # Sample Gumbel noise
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(scores_vol)))
    gumbel_scores = scores_vol / temperature + gumbel_noise
    
    # Flatten the 3D volume in C-order (row-major).
    # Flatten index for (d, h, w) in shape (D, H, W):
    # flat_index = d * (H * W) + h * W + w
    flat_scores = gumbel_scores.contiguous().view(-1)

    # Ensure we don't request more points than available voxels
    num_valid_voxels = torch.isfinite(flat_scores).sum().item()
    k = min(num_points, num_valid_voxels)
    if k < num_points:
         print(f"Warning: Requested {num_points} points, but only {k} valid voxels available. Sampling {k} points.", flush=True)

    topk_scores, topk_indices = torch.topk(flat_scores, k=num_points, largest=True)

    # Convert flat indices to 3D indices
    d_idx, h_idx, w_idx = torch.unravel_index(topk_indices, (D, H, W))

    # Get values at sampled locations
    values = vol[d_idx, h_idx, w_idx]

    # Normalize voxel coordinates to [-1, 1] in (x, y, z) order:
    # x = width, y = height, z = depth
    norm_x = 2.0 * (w_idx.float() + 0.5) / W - 1.0
    norm_y = 2.0 * (h_idx.float() + 0.5) / H - 1.0
    norm_z = 2.0 * (d_idx.float() + 0.5) / D - 1.0
    coords = torch.stack([norm_x, norm_y, norm_z], dim=-1)

    if jitter_strength > 0.0:
        voxel_size = torch.tensor([2.0 / W, 2.0 / H, 2.0 / D], device=device)
        jitter = (torch.rand_like(coords) - 0.5) * voxel_size * jitter_strength
        coords += jitter
        coords = coords.clamp(-1, 1)

    return coords, values
