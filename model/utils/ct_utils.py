import os
import sys
import numpy as np
import os.path as osp
import yaml
import time
import matplotlib.pyplot as plt
import json

from tqdm import trange
from typing import List, Tuple, Dict, Any

import tigre
import tigre.algorithms as algs
from tigre.utilities.im3Dnorm import im3DNORM

sys.path.append("./")
from model.utils.image_utils import metric_vol


def recon_volume(
    projs: np.ndarray, 
    angles: np.ndarray,
    geo, 
    recon_method: str,
    niter: int,
) -> np.ndarray:
    """
    Reconstruct a CT volume from projection data using various TIGRE algorithms.

    Args:
        projs (np.ndarray): Projection images with shape (num_angles, detector_rows, detector_cols).
        angles (np.ndarray): Projection angles (in radians), shape (num_angles,).
        geo (tigre.geometry): TIGRE geometry object describing scanner setup.
        recon_method (str): Reconstruction algorithm to use. Supported options:
            - "fdk"       : Filtered Back Projection (FDK)
            - "cgls"      : Conjugate Gradient Least Squares
            - "sirt"      : Simultaneous Iterative Reconstruction Technique
            - "sart"      : Simultaneous Algebraic Reconstruction Technique
            - "sart_tv"   : SART with Total Variation regularization
            - "asd_pocs"  : Adaptive Steepest Descent POCS with TV minimization

    Returns:
        np.ndarray: Reconstructed volume as a 3D numpy array with shape (D, H, W),
            which corresponds to (Z, Y, X) in world coordinates.

    Notes:
        - Input projections are flipped vertically (projs[:, ::-1, :]) to match TIGRE's expected orientation.
        - TIGRE returns volumes in shape (D, H, W) = (Z, Y, X), which is the standard volumetric order.
    """
    # Flip projections vertically for TIGRE input
    projs_flipped = projs[:, ::-1, :]

    if recon_method == "fdk":
        vol = algs.fdk(projs_flipped, geo, angles)
    elif recon_method == "cgls":
        vol, _ = algs.cgls(projs_flipped, geo, angles, niter, computel2=True)
    elif recon_method == "sirt":
        vol, _ = algs.sirt(projs_flipped, geo, angles, niter, computel2=True)
    elif recon_method == "sart":
        vol, _ = algs.sart(projs_flipped, geo, angles, niter, computel2=True)
    elif recon_method == "sart_tv":
        vol, _ = algs.sart_tv(projs_flipped, geo, angles, niter, computel2=True)
    elif recon_method == "asd_pocs":
        vol = algs.asd_pocs(projs_flipped, geo, angles, niter)
    else:
        raise ValueError(f"Unsupported reconstruction method: {recon_method}")

    return vol


def get_geometry_tigre(cfg):
    """
    For TIGRE only.
    """
    if cfg["mode"] == "parallel":
        geo = tigre.geometry(mode="parallel", nVoxel=np.array(cfg["nVoxel"][::-1]))
    elif cfg["mode"] == "cone":
        geo = tigre.geometry(mode="cone")
    else:
        raise NotImplementedError("Unsupported scanner mode!")

    geo.DSD = cfg["DSD"]  # Distance Source Detector
    geo.DSO = cfg["DSO"]  # Distance Source Origin
    # Detector parameters
    geo.nDetector = np.array(cfg["nDetector"])  # number of pixels
    geo.sDetector = np.array(cfg["sDetector"])  # size of each pixel
    geo.dDetector = geo.sDetector / geo.nDetector  # total size of the detector
    # Image parameters
    geo.nVoxel = np.array(cfg["nVoxel"][::-1])  # number of voxels
    geo.sVoxel = np.array(cfg["sVoxel"][::-1])  # size of each voxel
    geo.dVoxel = geo.sVoxel / geo.nVoxel  # total size of the image
    # Offsets
    geo.offOrigin = np.array(cfg["offOrigin"][::-1])  # Offset of image from origin
    geo.offDetector = np.array([cfg["offDetector"][1], cfg["offDetector"][0], 0])  # Offset of Detector
    # Auxiliary
    geo.accuracy = cfg["accuracy"]  # Accuracy of FWD proj
    # Mode
    geo.filter = cfg["filter"]
    
    return geo


def load_scene_data(data_path: str) -> Tuple[np.ndarray, np.ndarray, Dict, Any, str]:
    """
    Loads necessary projection data and scanner config.
    """
    print(f"Loading scene data from: {data_path}", flush=True)
    meta_path = os.path.join(data_path, "meta_data.json")

    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta_data = json.load(f)
        
        scanner_cfg = meta_data['scanner']
        geo = get_geometry_tigre(scanner_cfg)
        
        print(f"\tLoading {len(meta_data['proj_train'])} training projections...", flush=True)
        projs_train_list = []
        angles_train_list = []
        for frame_info in meta_data['proj_train']:
            proj_path = os.path.join(data_path, frame_info['file_path'])
            projs_train_list.append(np.load(proj_path))
            angles_train_list.append(frame_info['angle'])
        
        projs_train = np.stack(projs_train_list, axis=0)
        angles_train = np.array(angles_train_list)
        print("\tProjection loading complete.", flush=True)

        vol_gt_path = os.path.join(data_path, meta_data['vol'])
        return projs_train, angles_train, scanner_cfg, geo, vol_gt_path
    
    else:
        raise FileNotFoundError(f"Could not find meta_data.json in: {data_path}")