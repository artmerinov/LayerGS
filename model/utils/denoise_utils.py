import torch
from typing import Tuple, Union


def create_fft_gaussian_kernel_3d(
    volume_size: Tuple[int, int, int],
    sigma: float,
    device: Union[str, torch.device]
) -> torch.Tensor:
    """
    Generates a pre-computed 3D Gaussian kernel in the frequency domain.

    This function prepares a Gaussian kernel optimized for FFT-based convolution.
    It builds the kernel in the spatial domain, shifts it to align the center
    correctly (as required by the convolution theorem), and transforms it into
    the frequency domain.

    Args:
        volume_size (Tuple[int, int, int]): The dimensions (D, H, W) of the
            target volume.
        sigma (float): The standard deviation of the Gaussian distribution.
            Controls the amount of smoothing.
        device (Union[str, torch.device]): The device ('cpu' or 'cuda') on
            which to create the tensor.

    Returns:
        torch.Tensor: A complex-valued 3D tensor representing the Gaussian
            kernel in the frequency domain, ready for element-wise
            multiplication with a volume's FFT.
    """
    # Unpack dimensions
    D, H, W = volume_size

    # Create coordinate arrays centered at zero
    # For example, if D=5 -> [-2, -1, 0, 1, 2]
    coords = [
        torch.arange(D, device=device) - D // 2, # D <-> Z
        torch.arange(H, device=device) - H // 2, # H <-> Y
        torch.arange(W, device=device) - W // 2  # W <-> X
    ]

    # Generate a 3D grid using meshgrid with 'ij' indexing to maintain (D, H, W) order
    # Each voxel in the grid will get a Gaussian value based on distance from center
    grid_z, grid_y, grid_x = torch.meshgrid(coords, indexing="ij")

    # Calculate the Gaussian function at each grid point
    # This gives a smooth, bell-shaped blob centered in the middle.
    kernel = torch.exp(-(grid_x**2 + grid_y**2 + grid_z**2) / (2 * sigma**2))

    # Normalize the kernel so that its sum is 1
    # This keeps total intensity the same after smoothing.
    kernel_sum = kernel.sum()
    if kernel_sum > 1e-9: # Avoid division by zero for tiny sigmas
        kernel /= kernel_sum

    # Move the spatial kernel center (peak) to the corner (0, 0, 0)
    # This is a mandatory step for the convolution theorem to work correctly with FFT.
    spatial_kernel_shifted = torch.fft.fftshift(kernel)

    # Transform prepared spatial kernel into the frequency domain
    # This lets us later multiply it with FFT(volume) instead of doing slow conv
    fft_kernel = torch.fft.fftn(spatial_kernel_shifted)

    return fft_kernel


def apply_fft_gaussian_smoothing_3d(
    volume: torch.Tensor,
    fft_kernel: torch.Tensor
) -> torch.Tensor:
    """
    Applies 3D Gaussian smoothing to a volume using FFT-based convolution.

    This is a high-performance alternative to traditional spatial-domain
    convolution, leveraging the convolution theorem. It is particularly
    beneficial for large 3D volumes where direct convolution would be slow.

    Args:
        volume (torch.Tensor): The input 3D volume (D, H, W) to be smoothed.
        fft_kernel (torch.Tensor): The 3D Gaussian kernel already transformed
            to the frequency domain via `torch.fft.fftn`.

    Returns:
        torch.Tensor: The smoothed, real-valued 3D volume.
    """
    assert volume.shape == fft_kernel.shape, "Volume and kernel must have same shape"

    # Transform the input volume to the frequency domain.
    fft_volume = torch.fft.fftn(volume)

    # Multiply in the frequency domain (this is the convolution).
    fft_result = fft_volume * fft_kernel

    # Transform back to the spatial domain.
    smoothed_volume = torch.fft.irfftn(fft_result, s=volume.shape)

    return smoothed_volume
