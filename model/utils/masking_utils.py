import sys
import torch
import numpy as np
from skimage.filters import threshold_otsu
from scipy.ndimage import gaussian_filter

sys.path.append("./")
from model.utils.ct_utils import recon_volume


def compute_soft_otsu_mask(rec: np.ndarray, steepness: float = 10.0) -> np.ndarray:
    """
    Computes a soft mask from a 3D volume using Otsu's thresholding.

    Args:
        rec (np.ndarray): 3D reconstructed volume, shape (D, H, W).
        steepness (float): Controls the sharpness of the sigmoid transition.
            Higher values create a sharper, more binary-like mask.
            Lower values create a smoother, more uncertain mask.

    Returns:
        np.ndarray: A soft mask of the same shape as `rec`, with float values
            ranging from 0.0 to 1.0, representing the probability of each
            voxel belonging to the object class.
    """
    # Find the single optimal threshold for 2 classes (object vs. background)
    threshold = threshold_otsu(rec)
    
    # Calculate the scaled difference from the threshold.
    # We normalize by the standard deviation to make steepness more independent of image intensity range.
    scaled_diff = steepness * (rec - threshold) / rec.std()
    
    # Apply the sigmoid function to create a probabilistic mask
    mask_soft = 1 / (1 + np.exp(-scaled_diff))
        
    return mask_soft.astype(np.float32)


def construct_uncertainty_mask(
    scene, 
    angles: np.ndarray, 
    geo,
    recon_method: str,
    niter: int = 100,
    steepness: float = 10.0,
) -> np.ndarray:
    """
    Creates a smooth uncertainty mask from a 3D reconstruction.

    Args:
        scene: Scene object providing access to camera views.
        angles (np.ndarray): Array of projection angles in radians.
        geo: TIGRE geometry object.
        recon_method (str): TIGRE reconstruction method to use.
        niter (int): Number of iterations for the reconstruction algorithm.

    Returns:
        np.ndarray: A float32 uncertainty mask of the reconstructed volume 
            with shape (D, H, W) and values between 0 and 1.
    """
    viewpoint_stack = scene.getTrainCameras()
    gt_projections = []
    for i in range(len(viewpoint_stack)): 
        viewpoint_cam = viewpoint_stack[i]
        gt_image = viewpoint_cam.original_image.cpu()
        gt_projections.append(gt_image.squeeze(0))
    gt_projections = torch.stack(gt_projections, dim=0)

    rec = recon_volume(
        projs=gt_projections.detach().cpu().numpy(),
        angles=angles,
        geo=geo,
        recon_method=recon_method,
        niter=niter,
    )

    # Compute the new soft, probabilistic mask
    # You can tune steepness and blur_sigma here
    uncertainty_mask = compute_soft_otsu_mask(rec, steepness=steepness)

    return uncertainty_mask
