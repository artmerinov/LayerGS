import os
import sys
import torch
import numpy as np

sys.path.append("./")
from model.gaussian.render_query import query


def save_volume(gaussians, scanner_cfg, args, save_path):
    """
    Voxelizes the Gaussian model into a dense grid and saves it as a .npy file.
    
    Args:
        gaussians: The Gaussian model.
        scanner_cfg (dict): Geometry config (offOrigin, nVoxel, sVoxel).
        args: Config object (for debug and compute_cov3D flags).
        save_path (str): Full path including filename (e.g., 'path/to/vol.npy').
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with torch.no_grad():
        vol_pred = query(
            pc=gaussians,
            center=scanner_cfg["offOrigin"],
            nVoxel=scanner_cfg["nVoxel"],
            sVoxel=scanner_cfg["sVoxel"],
            debug=args.debug,
            compute_cov3D_python=args.compute_cov3D_python,
        )["vol"]

        # Convert to numpy and save
        vol_np = vol_pred.detach().cpu().numpy()
        np.save(save_path, vol_np)
        
    print(f"Reconstructed volume saved to: {save_path}", flush=True)
    return vol_np