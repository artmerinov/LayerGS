#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
import sys
from datetime import datetime
import numpy as np
import random
import torch.nn.functional as F


def make_reproducible(random_seed: int) -> None:
    """
    Make experiments reproducible.
    """
    print(f"Making reproducible on seed {random_seed}")
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)

    # https://pytorch.org/docs/stable/notes/randomness.html
    # https://discuss.pytorch.org/t/what-does-torch-backends-cudnn-benchmark-do/5936/5
    torch.backends.cudnn.benchmark = False 
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(random_seed)
    

def t2a(tensor):
    if torch.is_tensor(tensor):
        return tensor.detach().cpu().numpy()
    else:
        return tensor


def PILtoTorch(pil_image, resolution):
    resized_image_PIL = pil_image.resize(resolution)
    resized_image = torch.from_numpy(np.array(resized_image_PIL)) / 255.0
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)


def safe_state(silent):
    old_f = sys.stdout

    class F:
        def __init__(self, silent):
            self.silent = silent

        def write(self, x):
            if not self.silent:
                if x.endswith("\n"):
                    old_f.write(
                        x.replace(
                            "\n",
                            " [{}]\n".format(
                                str(datetime.now().strftime("%d/%m %H:%M:%S"))
                            ),
                        )
                    )
                else:
                    old_f.write(x)

        def flush(self):
            old_f.flush()

    sys.stdout = F(silent)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(torch.device("cuda:0"))


def make_coords(
    H: int, 
    D: int, 
    W: int, 
    device: torch.device, 
    for_grid_sample: bool = True
) -> torch.Tensor:
    """
    Generates a normalized 3D coordinate grid.

    This function creates a 3D grid of coordinates by dividing a cube
    (from -1 to 1 in each dimension) into H x D x W equally sized
    sub-cubes (voxels).  The coordinates represent the centers of these
    voxels (not the corners).

    Args:
        H (int): The number of subdivisions along the height dimension.
        D (int): The number of subdivisions along the depth dimension.
        W (int): The number of subdivisions along the width dimension.
        device (torch.device): The PyTorch device (e.g., 'cuda' or 'cpu').
        for_grid_sample (bool, optional):  If True (default), the coordinate
            order in the output tensor is (width, depth, height) or (x, y, z),
            which is compatible with PyTorch's `grid_sample` function. If
            False, the order is (height, depth, width).

    Returns:
        torch.Tensor: A 4D tensor of shape (H, D, W, 3) containing the
        normalized 3D coordinates.
    """
    index_h = torch.linspace(-1.0, 1.0, H + 1, device=device)[:-1] + 1 / H
    index_d = torch.linspace(-1.0, 1.0, D + 1, device=device)[:-1] + 1 / D
    index_w = torch.linspace(-1.0, 1.0, W + 1, device=device)[:-1] + 1 / W
    grid_h, grid_d, grid_w = torch.meshgrid([index_h, index_d, index_w], indexing="ij")
    coords = (
        torch.stack([grid_w, grid_d, grid_h], -1)
        if for_grid_sample
        else torch.stack([grid_h, grid_d, grid_w], -1)
    )
    return coords


def get_grid_sample(
    vol: torch.Tensor,
    pts: torch.Tensor,
) -> torch.Tensor:
    """
    Samples a 3D volume at specified coordinates using trilinear interpolation.

    This function utilizes PyTorch's `F.grid_sample` to perform trilinear
    interpolation, retrieving values from the input volume (`vol`) at the
    given 3D coordinates (`pts`).

    Args:
        vol (torch.Tensor): The input 3D volume.
        pts (torch.Tensor): The 3D coordinates at which to sample the volume.
            Expected shape is (N, 3), where N is the number of points.

    Returns:
        torch.Tensor: A tensor containing the interpolated values from the
        volume at the specified coordinates.  The output shape is (N).
    """
    vals = F.grid_sample(
        input=vol[None, None], 
        grid=pts[None, None, None], 
        align_corners=False, 
        mode="bilinear"
    )
    return vals