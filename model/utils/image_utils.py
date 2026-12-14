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
import sys
import numpy as np
import torch
from typing import Tuple

sys.path.append("./")
from model.utils.loss_utils import ssim
from model.gaussian.render_query import render, query


def mse(img1, img2, mask=None):
    """MSE error

    Args:
        img1 (_type_): [b, c, h, w]
        img2 (_type_): [b, c, h, w]
        mask (_type_, optional): [b, c, h, w]. Defaults to None.

    Returns:
        _type_: _description_
    """
    n_channel = img1.shape[1]
    if mask is not None:
        img1 = img1.flatten(1)
        img2 = img2.flatten(1)

        mask = mask.flatten(1).repeat(1, n_channel)
        mask = torch.where(mask != 0, True, False)

        mse = torch.stack(
            [
                (((img1[i, mask[i]] - img2[i, mask[i]])) ** 2).mean(0, keepdim=True)
                for i in range(img1.shape[0])
            ],
            dim=0,
        )

    else:
        mse = (((img1 - img2)) ** 2).reshape(img1.shape[0], -1).mean(1, keepdim=True)
    return mse


@torch.no_grad()
def psnr(img1, img2, mask=None, pixel_max=1.0):
    """PSNR

    Args:
        img1 (_type_): [b, c, h, w]
        img2 (_type_): [b, c, h, w]
        mask (_type_, optional): [b, c, h, w]. Defaults to None.

    Returns:
        _type_: _description_
    """
    mse_out = mse(img1, img2, mask)
    psnr_out = 10 * torch.log10(pixel_max**2 / mse_out.float())
    if mask is not None:
        if torch.isinf(psnr_out).any():
            print(mse_out.mean(), psnr_out.mean())
            psnr_out = 10 * torch.log10(pixel_max**2 / mse_out.float())
            psnr_out = psnr_out[~torch.isinf(psnr_out)]

    return psnr_out


@torch.no_grad()
def metric_vol(img1, img2, metric="psnr", pixel_max=1.0):
    """Metrics for volume. img1 must be GT."""
    assert metric in ["psnr", "ssim"]
    if isinstance(img2, np.ndarray):
        img1 = torch.from_numpy(img1.copy())
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2.copy())

    if metric == "psnr":
        if pixel_max is None:
            pixel_max = img1.max()
        mse_out = torch.mean((img1 - img2) ** 2)
        psnr_out = 10 * torch.log10(pixel_max**2 / mse_out.float())
        return psnr_out.item(), None
    elif metric == "ssim":
        ssims = []
        for axis in [0, 1, 2]:
            results = []
            count = 0
            n_slice = img1.shape[axis]
            for i in range(n_slice):
                if axis == 0:
                    slice1 = img1[i, :, :]
                    slice2 = img2[i, :, :]
                elif axis == 1:
                    slice1 = img1[:, i, :]
                    slice2 = img2[:, i, :]
                elif axis == 2:
                    slice1 = img1[:, :, i]
                    slice2 = img2[:, :, i]
                else:
                    raise NotImplementedError
                if slice1.max() > 0:
                    result = ssim(slice1[None, None], slice2[None, None])
                    count += 1
                else:
                    result = 0
                results.append(result)
            results = torch.tensor(results)
            mean_results = torch.sum(results) / count
            ssims.append(mean_results.item())
        return float(np.mean(ssims)), ssims


@torch.no_grad()
def metric_proj(img1, img2, metric="psnr", axis=2, pixel_max=1.0):
    """Metrics for projection

    Args:
        img1 (_type_): [x, y, z]
        img2 (_type_): [x, y, z]
        pixel_max (float, optional): _description_. Defaults to 1.0.
    """
    assert axis in [0, 1, 2, None]
    assert metric in ["psnr", "ssim"]
    if isinstance(img2, np.ndarray):
        img1 = torch.from_numpy(img1)
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2)
    n_slice = img1.shape[axis]

    results = []
    count = 0
    for i in range(n_slice):
        if axis == 0:
            slice1 = img1[i, :, :]
            slice2 = img2[i, :, :]
        elif axis == 1:
            slice1 = img1[:, i, :]
            slice2 = img2[:, i, :]
        elif axis == 2:
            slice1 = img1[:, :, i]
            slice2 = img2[:, :, i]
        else:
            raise NotImplementedError
        if slice1.max() > 0:
            slice1 = slice1 / slice1.max()
            slice2 = slice2 / slice2.max()
            if metric == "psnr":
                result = psnr(
                    slice1[None, None], slice2[None, None], pixel_max=pixel_max
                )
            elif metric == "ssim":
                result = ssim(slice1[None, None], slice2[None, None])
            else:
                raise NotImplementedError
            count += 1
        else:
            result = 0
        results.append(result)
    results = torch.tensor(results)
    mean_results = torch.sum(results) / count
    return mean_results.item(), results.tolist()


@torch.no_grad()
def evaluate_nvs_task(gaussians, scene, args) -> Tuple[float, float]:
    """
    Evaluate the Gaussian model on the NVS task using PSNR and SSIM.

    Args:
        gaussians: The trained Gaussian model.
        scene: Scene object.
        args: Configuration object.

    Returns:
        Tuple[float, float]: (mean PSNR, mean SSIM) over all test images.
    """
    viewpoints = scene.getTestCameras()

    pred_images = []
    true_images = []

    for viewpoint in viewpoints:
        pred_img = render(
            viewpoint_camera=viewpoint, 
            pc=gaussians,             
            debug=args.debug,
            compute_cov3D_python=args.compute_cov3D_python,
            scaling_modifier=1.0,
        )["render"]
        true_img = viewpoint.original_image.to("cuda")

        pred_images.append(pred_img)
        true_images.append(true_img)

    pred_images = torch.cat(pred_images, dim=0)
    true_images = torch.cat(true_images, dim=0)

    psnr_2d, _ = metric_proj(true_images, pred_images, "psnr", axis=0)
    ssim_2d, _ = metric_proj(true_images, pred_images, "ssim", axis=0)

    return psnr_2d, ssim_2d


@torch.no_grad()
def evaluate_rec_task(gaussians, scene, scanner_cfg, args) -> Tuple[float, float]:
    """
    Evaluate the Gaussian model on the 3D volume reconstruction task using PSNR and SSIM.

    Args:
        gaussians: The trained Gaussian model.
        scene: Scene object containing the ground-truth volume.
        scanner_cfg: Configuration dictionary with keys 'offOrigin', 'nVoxel', 'sVoxel'.
        args: Configuration object.

    Returns:
        Tuple[float, float]: (mean 3D PSNR, mean 3D SSIM) across the volume.
    """
    vol_pred = query(
        pc=gaussians,
        center=scanner_cfg["offOrigin"],
        nVoxel=scanner_cfg["nVoxel"],
        sVoxel=scanner_cfg["sVoxel"],
        debug=args.debug,
        compute_cov3D_python=args.compute_cov3D_python
    )["vol"]
    vol_true = scene.vol_gt

    psnr_3d, _ = metric_vol(vol_true, vol_pred, "psnr")
    ssim_3d, _ = metric_vol(vol_true, vol_pred, "ssim")

    return psnr_3d, ssim_3d
