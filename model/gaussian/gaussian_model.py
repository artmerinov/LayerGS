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
import sys
import torch
import torch.nn.functional as F

from torch import nn
from typing import Dict, Any, Tuple

sys.path.append("./")
from simple_knn._C import distCUDA2
from model.utils.gaussian_utils import (
    inverse_sigmoid,
    get_expon_lr_func,
    build_rotation,
    build_covariance_from_scaling_rotation
)


class GaussianModel:
    def __init__(
        self,
        position_lr_init: float,
        position_lr_final: float,
        position_lr_max_steps: int,
        density_lr_init: float,
        density_lr_final: float,
        density_lr_max_steps: int,
        scaling_lr_init: float,
        scaling_lr_final: float,
        scaling_lr_max_steps: int, 
        rotation_lr_init: float,
        rotation_lr_final: float,
        rotation_lr_max_steps: int,
        scale_bound: Tuple[float] = None,
        device: torch.device = "cuda",
    ):
        # Learnable parameters
        self._xyz = nn.Parameter(torch.empty((0, 3), dtype=torch.float32, device=device, requires_grad=True))
        self._scaling = nn.Parameter(torch.empty((0, 3), dtype=torch.float32, device=device, requires_grad=True))
        self._rotation = nn.Parameter(torch.empty((0, 4), dtype=torch.float32, device=device, requires_grad=True))
        self._density = nn.Parameter(torch.empty((0, 1), dtype=torch.float32, device=device, requires_grad=True))

        # Params activation functions
        self.scale_bound = scale_bound
        self.setup_activation_functions()
    
        # Non-learnable tensors
        self.layer_ids = torch.empty(0, dtype=torch.int32, device=device)
        self.max_radii2D = torch.empty(0, dtype=torch.float32, device=device)
        self.xyz_gradient_accum = torch.empty((0, 1), dtype=torch.float32, device=device)
        self.denom = torch.empty((0, 1), dtype=torch.float32, device=device)
        
        # Optimization parameters
        self.position_lr_init = position_lr_init
        self.position_lr_final = position_lr_final
        self.position_lr_max_steps = position_lr_max_steps
        self.density_lr_init = density_lr_init
        self.density_lr_final = density_lr_final
        self.density_lr_max_steps = density_lr_max_steps
        self.scaling_lr_init = scaling_lr_init
        self.scaling_lr_final = scaling_lr_final
        self.scaling_lr_max_steps = scaling_lr_max_steps
        self.rotation_lr_init = rotation_lr_init
        self.rotation_lr_final = rotation_lr_final
        self.rotation_lr_max_steps = rotation_lr_max_steps

        # If None, all layers are trained (no gradient masking).
        # Set to the layer ID right after layer append method to train only this specific layer.
        self.trainable_layer_ids = None

        self.device = device
        
        # Initialize optimizer
        self.init_optimizer()
        
    def setup_activation_functions(self):

        # Scale should be positive
        if self.scale_bound is not None:
            scale_min_bound, scale_max_bound = self.scale_bound
            assert scale_min_bound < scale_max_bound, "scale_min must be smaller than scale_max"
            self.scaling_activation = lambda x: torch.sigmoid(x) * (scale_max_bound - scale_min_bound) + scale_min_bound
            self.scaling_inverse_activation = lambda x: inverse_sigmoid(torch.relu((x - scale_min_bound) / (scale_max_bound - scale_min_bound)))
        else:
            self.scaling_activation = torch.exp
            self.scaling_inverse_activation = torch.log

        # Density should be from 0 to 1
        self.density_activation = torch.sigmoid
        self.density_inverse_activation = inverse_sigmoid

        # Quaternion should be normalized
        self.rotation_activation = torch.nn.functional.normalize

    def init_optimizer(self):

        param_group = [
            {"params": [self._xyz], "lr": self.position_lr_init, "name": "xyz"},
            {"params": [self._density], "lr": self.density_lr_init, "name": "density"},
            {"params": [self._scaling], "lr": self.scaling_lr_init, "name": "scaling"},
            {"params": [self._rotation], "lr":self.rotation_lr_init, "name": "rotation"},
        ]

        # Create the optimizer
        self.optimizer = torch.optim.Adam(
            params=param_group,
            lr=0.0,
            eps=1e-15,
            weight_decay=0.0
        )

        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=self.position_lr_init,
            lr_final=self.position_lr_final,
            max_steps=self.position_lr_max_steps,
        )
        self.density_scheduler_args = get_expon_lr_func(
            lr_init=self.density_lr_init,
            lr_final=self.density_lr_final,
            max_steps=self.density_lr_max_steps,
        )
        self.scaling_scheduler_args = get_expon_lr_func(
            lr_init=self.scaling_lr_init,
            lr_final=self.scaling_lr_final,
            max_steps=self.scaling_lr_max_steps,
        )
        self.rotation_scheduler_args = get_expon_lr_func(
            lr_init=self.rotation_lr_init,
            lr_final=self.rotation_lr_final,
            max_steps=self.rotation_lr_max_steps,
        )

        # Position accumulation
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

    def append_pcd_layer(
        self, 
        new_xyz: torch.Tensor,
        new_density: torch.Tensor, 
        layer_idx: torch.Tensor, 
        scale: torch.Tensor = None,
        rotation: torch.Tensor = None,
        device: torch.device = "cuda:0",
    ):
        """
        Append a new layer of Gaussians.
        """
        # Assertions for basic parameters
        assert isinstance(new_xyz, torch.Tensor), "xyz must be a torch.Tensor"
        assert isinstance(new_density, torch.Tensor), "density must be a torch.Tensor"
        assert new_xyz.dtype == torch.float32, "xyz must be of dtype torch.float32"
        assert new_density.dtype == torch.float32, "density must be of dtype torch.float32"
        assert new_xyz.device == torch.device(device), f"xyz must be on device {device}"
        assert new_density.device == torch.device(device), f"density must be on device {device}"
        assert new_xyz.ndim == 2 and new_xyz.shape[1] == 3, "xyz must have shape [N, 3]"
        assert new_density.ndim == 2 and new_density.shape[1] == 1, "density must have shape [N, 1]"
        assert new_xyz.shape[0] == new_density.shape[0], "xyz and density must have the same number of points (N)"

        # Assertions for optional parameters
        if scale is not None:
            assert scale.shape == new_xyz.shape, f"Provided scale shape {scale.shape} must match xyz shape {new_xyz.shape}"
        if rotation is not None:
            assert rotation.shape[0] == new_xyz.shape[0] and rotation.shape[1] == 4, f"Provided rotation shape {rotation.shape} must be [N, 4]"

        # Density
        new_density_inv = self.density_inverse_activation(new_density)
        
        # Scaling
        if scale is None:
            print("Scale not provided. Initializing from nearest-neighbor distance.", flush=True)
            if self.get_num_gaussians > 0:
                old_xyz = self._xyz.detach() 
            else:
                old_xyz = torch.empty((0,3), dtype=torch.float32, device=device)
            all_xyz = torch.cat((old_xyz, new_xyz), dim=0)

            if all_xyz.shape[0] >= 2:
                # Pairwise distances to find nearest neighbor
                all_dist = torch.sqrt(torch.clamp_min(distCUDA2(all_xyz), min=1e-8))
                new_dist = all_dist[self.get_num_gaussians:]
                new_scales_inv = self.scaling_inverse_activation(new_dist).unsqueeze(-1).repeat(1, 3)
            else:
                raise ValueError("Need at least 2 points to compute pairwise distances.")
        else:
            new_scales_inv = self.scaling_inverse_activation(scale)
        
        # Rotation
        if rotation is None:
            print("Rotation not provided. Initializing with identity quaternions.", flush=True)
            new_rots = torch.zeros((new_xyz.shape[0], 4), device=device)
            new_rots[:, 0] = 1.0
        else:
            # If rotation is provided, use it directly.
            new_rots = rotation

        # Final Assembly
        new_layer_indices = torch.full((new_xyz.shape[0],), layer_idx, dtype=torch.int32, device=device)
        new_max_radii2D = torch.zeros(new_xyz.shape[0], device=device)

        self.densification_postfix(
            new_xyz=new_xyz,
            new_densities=new_density_inv,
            new_scaling=new_scales_inv,
            new_rotation=new_rots,
            new_layer_indices=new_layer_indices,
            new_max_radii2D=new_max_radii2D,
        )
        print(f"Finished appending. Total Gaussians: {self.get_num_gaussians}", flush=True)

    @property
    def get_num_gaussians(self):
        return self._xyz.shape[0]

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_density(self):
        return self.density_activation(self._density)

    def zero_frozen_gradients(self):
        """
        Zeros out the gradients for all parameters belonging to frozen layers.
        This should be called after loss.backward() and before optimizer.step().
        """
        # If all layers are trainable, there's nothing to do.
        if self.trainable_layer_ids is None:
            return

        # Create a mask for the Gaussians that should be frozen.
        train_ids_tensor = torch.tensor(self.trainable_layer_ids, device=self.layer_ids.device)
        frozen_mask = ~torch.isin(self.layer_ids, train_ids_tensor)

        # Zero out the gradients for the frozen Gaussians.
        # We check if .grad exists, as it might not for unused parameters.
        if self._xyz.grad is not None:
            self._xyz.grad[frozen_mask] = 0.0
        if self._scaling.grad is not None:
            self._scaling.grad[frozen_mask] = 0.0
        if self._rotation.grad is not None:
            self._rotation.grad[frozen_mask] = 0.0
        if self._density.grad is not None:
            self._density.grad[frozen_mask] = 0.0

    def get_covariance(self):
        return build_covariance_from_scaling_rotation(self.get_scaling, self._rotation)

    def get_subset(self, mask):
        """
        Creates a new, self-contained GaussianModel containing only the points
        indicated by the boolean mask (for visualization).
        """
         # Return None if the subset is empty
        if not mask.any():
            return None
        
        # Create a new, empty model instance with the same configuration
        subset_gaussians = GaussianModel(
            position_lr_init=self.position_lr_init,
            position_lr_final=self.position_lr_final,
            position_lr_max_steps=self.position_lr_max_steps,
            density_lr_init=self.density_lr_init,
            density_lr_final=self.density_lr_final,
            density_lr_max_steps=self.density_lr_max_steps,
            scaling_lr_init=self.scaling_lr_init,
            scaling_lr_final=self.scaling_lr_final,
            scaling_lr_max_steps=self.scaling_lr_max_steps,
            rotation_lr_init=self.rotation_lr_init,
            rotation_lr_final=self.rotation_lr_final,
            rotation_lr_max_steps=self.rotation_lr_max_steps,
            scale_bound=self.scale_bound,
            device=self._xyz.device
        )
        
        # Manually create new Parameter tensors for the subset
        subset_gaussians._xyz = nn.Parameter(self._xyz[mask].clone())
        subset_gaussians._density = nn.Parameter(self._density[mask].clone())
        subset_gaussians._scaling = nn.Parameter(self._scaling[mask].clone())
        subset_gaussians._rotation = nn.Parameter(self._rotation[mask].clone())
        
        # Copy non-parameter attributes
        subset_gaussians.layer_ids = self.layer_ids[mask].clone()
        subset_gaussians.max_radii2D = self.max_radii2D[mask].clone()
        
        # The optimizer for the subset is not needed for rendering, so we can leave it default.
        return subset_gaussians

    def update_learning_rate(self, iteration: int):
        """
        Update optimizer's learning rate per step.
        """
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                param_group["lr"] = self.xyz_scheduler_args(iteration)
            if param_group["name"] == "density":
                param_group["lr"] = self.density_scheduler_args(iteration)
            if param_group["name"] == "scaling":
                param_group["lr"] = self.scaling_scheduler_args(iteration)
            if param_group["name"] == "rotation":
                param_group["lr"] = self.rotation_scheduler_args(iteration)

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask

        optimizable_tensors = self._prune_optimizer(valid_points_mask)
        self._xyz = optimizable_tensors["xyz"]
        self._density = optimizable_tensors["density"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.layer_ids = self.layer_ids[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_densities,
        new_scaling,
        new_rotation,
        new_layer_indices,
        new_max_radii2D,
    ):
        """
        Add new Gaussians to optimizer and update Gaussian parameters (add parameters 
        of new Gaussians to the exisiting paramters of old Gaussians).
        """
        # Update opimizer
        d = {
            "xyz": new_xyz,
            "density": new_densities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }
        optimizable_tensors = self.cat_tensors_to_optimizer(d)

        # Update parameters
        self._xyz = optimizable_tensors["xyz"]
        self._density = optimizable_tensors["density"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        # Updaate aux parameters
        self.layer_ids = torch.cat([self.layer_ids, new_layer_indices], dim=0)
        self.max_radii2D = torch.cat([self.max_radii2D, new_max_radii2D], dim=0)

        # After we add new Gaussians (from a new layer or from vanilla densification process),
        # we start calculation of accumulated posisiton gradientts from scratch.
        num_new_points = new_xyz.shape[0]
        self.xyz_gradient_accum = torch.cat([self.xyz_gradient_accum, torch.zeros((num_new_points, 1), device="cuda")])
        self.denom = torch.cat([self.denom, torch.zeros((num_new_points, 1), device="cuda")])

    def densify_and_split(
        self, 
        grads, 
        grad_threshold, 
        densify_scale_threshold, 
        N: int = 2
    ):
        """
        Split Gaussians that satisfy conditions
            1) gaussian has large position gradient (grad >= grad_threshold)
            2) gaussian is large (scale > scale_threshold)
        """
        gaussians_before = self.get_num_gaussians
        grad_magnitudes = grads.squeeze() # Shape becomes (N, 1) -> (N,)

        mask_large_grad = grad_magnitudes >= grad_threshold
        mask_large_scale = torch.max(self.get_scaling, dim=1).values > densify_scale_threshold
        selected_pts_mask = torch.logical_and(mask_large_grad, mask_large_scale)

        # Exit if no points selected
        if not selected_pts_mask.any(): 
            return

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)

        # Split
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_density = self.density_inverse_activation(self.get_density[selected_pts_mask].repeat(N, 1) * (1 / N))
        new_layer_indices = self.layer_ids[selected_pts_mask].repeat(N)
        new_max_radii2D = self.max_radii2D[selected_pts_mask].repeat(N)

        # Add new Gaussians to the model
        self.densification_postfix(
            new_xyz=new_xyz,
            new_densities=new_density,
            new_scaling=new_scaling,
            new_rotation=new_rotation,
            new_layer_indices=new_layer_indices,
            new_max_radii2D=new_max_radii2D,
        )

        # Prune the original large Gaussians that were split
        prune_filter = torch.cat((
            selected_pts_mask,
            torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool),
        ))
        self.prune_points(prune_filter)

        gaussians_after = self.get_num_gaussians
        print(f"SPLIT {selected_pts_mask.sum()} gaussians: {gaussians_before} -> {gaussians_after}", flush=True)

    def densify_and_clone(
        self, 
        grads, 
        grad_threshold, 
        densify_scale_threshold
    ):
        """
        Clone Gaussians that satisfy conditions
            1) gaussian has large position gradient (grad >= grad_threshold)
            2) gaussian is not too big (max scale <= scale_threshold)
        """
        gaussians_before = self.get_num_gaussians
        grad_magnitudes = grads.squeeze() # Shape becomes (N, 1) -> (N,)

        mask_large_grad = grad_magnitudes >= grad_threshold
        mask_small_scale = torch.max(self.get_scaling, dim=1).values <= densify_scale_threshold
        selected_pts_mask = torch.logical_and(mask_large_grad, mask_small_scale)

        # Exit if no points selected
        if not selected_pts_mask.any():
            return

        # Nullify gradients of selected Gaussians that were used for cloning
        # Note: this must be done BEFORE adding new points to avoid an IndexError.
        # Note: to handle divisionn by 0 we use grads[grads.isnan()] = 0.0 in densify_and_prune
        self.xyz_gradient_accum[selected_pts_mask] = 0.0
        self.denom[selected_pts_mask] = 0

        # Get the parameters of the Gaussians to be cloned
        parent_xyz = self._xyz[selected_pts_mask]
        parent_scaling = self._scaling[selected_pts_mask]

        # Calculate the magnitude of the jitter based on the Gaussian's scale
        jitter_magnitude = torch.mean(parent_scaling, dim=1, keepdim=True)
        noise = torch.randn_like(parent_xyz) * jitter_magnitude
        new_xyz = parent_xyz + noise

        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_densities = self.density_inverse_activation(self.get_density[selected_pts_mask] * 0.5)
        
        # Also reduce density of chosen old gaussians
        self._density[selected_pts_mask] = new_densities
        
        new_layer_indices = self.layer_ids[selected_pts_mask]
        new_max_radii2D = self.max_radii2D[selected_pts_mask]

        # Add new Gaussians to the model
        # New Gaussians will have their accumulators and denoms set to 0.
        self.densification_postfix(
            new_xyz=new_xyz,
            new_densities=new_densities,
            new_scaling=new_scaling,
            new_rotation=new_rotation,
            new_layer_indices=new_layer_indices,
            new_max_radii2D=new_max_radii2D,
        )

        gaussians_after = self.get_num_gaussians
        print(f"CLONE {selected_pts_mask.sum()} gaussians: {gaussians_before} -> {gaussians_after}", flush=True)

    def densify_and_prune(
        self,
        max_grad,
        min_density,
        max_num_gaussians,
        densify_scale_threshold,
        max_screen_size,
        max_scale,
    ):
        assert self.xyz_gradient_accum.shape[0] == self.get_num_gaussians, "Must be the same size"

        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        # Densify Gaussians if number of Gaussians is less than threshold
        if densify_scale_threshold:
            if not max_num_gaussians or (max_num_gaussians and grads.shape[0] < max_num_gaussians):
                self.densify_and_clone(grads, max_grad, densify_scale_threshold)

                # Re-sync grads tensor for densify_and_split
                # The number of points might have changed after cloning.
                # We must create an updated grads tensor for the next step.
                num_points_after_clone = self.get_num_gaussians
                
                # If points were added, we need to pad the 'grads' tensor with zeros for the new points.
                if num_points_after_clone > grads.shape[0]:
                    num_new_points = num_points_after_clone - grads.shape[0]
                    new_grads_zeros = torch.zeros((num_new_points, 1), device="cuda")
                    grads_for_split = torch.cat((grads, new_grads_zeros), dim=0)
                else:
                    # If no points were added, we can just reuse the same grads tensor.
                    grads_for_split = grads

                self.densify_and_split(grads_for_split, max_grad, densify_scale_threshold)

        gaussians_before_prune = self.get_num_gaussians
        
        # Prune gaussians with too small density
        prune_mask = (self.get_density < min_density).squeeze()

        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            prune_mask = torch.logical_or(prune_mask, big_points_vs)
        
        if max_scale:
            big_points_ws = self.get_scaling.max(dim=1).values > max_scale
            prune_mask = torch.logical_or(prune_mask, big_points_ws)
        
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

        gaussians_after_prune = self.get_num_gaussians
        print(f"PRUNE {prune_mask.sum()} gaussians: {gaussians_before_prune} -> {gaussians_after_prune}", flush=True)

        return grads

    def prune(
        self, 
        density_threshold: float = 1e-5, 
        min_scale_threshold: float = 0.001, 
        max_scale_threshold: float = None, 
        verbose: bool = True
    ):
        """
        Only removes Gaussians that are:
        1. Nearly transparent (density < threshold)
        2. Too small (degenerate, causes numerical issues)
        3. Too large (optional, during layer building only)
        
        Args:
            density_threshold: Remove if density < this (default: 1e-5)
            min_scale_threshold: Remove if avg_scale < this (default: 0.001)
            max_scale_threshold: Remove if avg_scale > this (optional)
            verbose: Print per-layer statistics
        
        Returns:
            num_removed: Number of Gaussians pruned
        """
        num_before = self.get_num_gaussians
        
        if num_before == 0:
            return 0
        
        # Build pruning mask (True = remove this Gaussian)
        prune_mask = torch.zeros(num_before, dtype=torch.bool, device=self.device)
        
        # Criterion 1: Low density (nearly transparent)
        densities = self.get_density.squeeze()
        low_density_mask = densities < density_threshold
        prune_mask |= low_density_mask
        
        # Criterion 2: Too small scale (degenerate)
        avg_scales = self.get_scaling.mean(dim=1)
        small_scale_mask = avg_scales < min_scale_threshold
        prune_mask |= small_scale_mask
        
        # Criterion 3: Too large scale (optional)
        if max_scale_threshold is not None:
            large_scale_mask = avg_scales > max_scale_threshold
            prune_mask |= large_scale_mask
        
        num_removed = prune_mask.sum().item()
        
        if num_removed == 0:
            if verbose:
                print("No Gaussians to prune.")
            return 0
        
        # Print statistics before pruning
        if verbose:
            print(f"\n=== Pruning Analysis ===")
            print(f"Total Gaussians: {num_before}")
            print(f"  Low density (<{density_threshold}): {low_density_mask.sum().item()}")
            print(f"  Small scale (<{min_scale_threshold}): {small_scale_mask.sum().item()}")
            if max_scale_threshold is not None:
                print(f"  Large scale (>{max_scale_threshold}): {large_scale_mask.sum().item()}")
            
            # Per-layer breakdown
            unique_layers = self.layer_ids.unique().sort()[0]
            print(f"\nPer-layer breakdown:")
            for layer_id in unique_layers:
                layer_mask = self.layer_ids == layer_id
                removed_from_layer = (layer_mask & prune_mask).sum().item()
                total_in_layer = layer_mask.sum().item()
                pct = 100 * removed_from_layer / total_in_layer if total_in_layer > 0 else 0
                print(f"  Layer {layer_id.item()}: {removed_from_layer}/{total_in_layer} ({pct:.1f}%)")
        
        self.prune_points(prune_mask)
        
        if verbose:
            num_after = self.get_num_gaussians
            pct_removed = 100 * num_removed / num_before
            print(f"\nPruned {num_removed}/{num_before} ({pct_removed:.1f}%)")
            print(f"Remaining: {num_after} Gaussians\n")
        
        return num_removed

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        """
        Accumulate position gradients of gaussians.
        """
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def fuse_gaussians(
        self,
        fusion_centers: torch.Tensor,
        fusion_center_errors: torch.Tensor,
        fusion_radius: float,
        density_correction_factor: float,
    ):
        """
        Identifies and fuses groups of Gaussians around specified 'fusion centers'
        derived from negative error regions. This simplifies the model where it
        over-reconstructs the scene.

        Args:
            fusion_centers (torch.Tensor): A tensor of (M, 3) xyz coordinates
                sampled from negative error regions.
            fusion_center_errors (torch.Tensor): A tensor of (M,) corresponding
                negative error values (should be < 0).
            fusion_radius (float): The 3D world-space radius around each center
                to search for Gaussians to fuse.
        """
        if fusion_centers.shape[0] == 0:
            print("No fusion centers provided. Skipping.", flush=True)
            return

        assert fusion_centers.ndim == 2 and fusion_centers.shape[1] == 3, "Position must have shape [N, 3]"
        assert fusion_center_errors.ndim == 2 and fusion_center_errors.shape[1] == 1, "Density must have shape [N, 1]"

        gaussians_before = self.get_num_gaussians
        all_gaussians_xyz = self.get_xyz

        # This set will keep track of the original indices of Gaussians that have been merged
        parent_indices_to_prune = set()

        # Store all parameters for the new fused Gaussian
        new_gaussians_params = []

        for i in range(fusion_centers.shape[0]):
            center_point = fusion_centers[i]
            
            # Broad Phase: Fast AABB check to find candidate neighbors
            box_min = center_point - fusion_radius
            box_max = center_point + fusion_radius
            is_inside_box = ((all_gaussians_xyz > box_min) & (all_gaussians_xyz < box_max)).all(dim=1)
            candidate_indices = torch.where(is_inside_box)[0]

            # Need at least two Gaussians to fuse
            if len(candidate_indices) < 2:
                continue
                
            # Narrow Phase: Precise distance check
            candidate_xyz = all_gaussians_xyz[candidate_indices]
            dists_to_center = torch.norm(candidate_xyz - center_point, dim=1)
            neighbours_ids = candidate_indices[dists_to_center < fusion_radius]
            
            # Need at least two Gaussians to fuse
            if len(neighbours_ids) < 2:
                continue
                
            # Check if this group can be fused
            # If any of the parents have already been claimed by another fusion, skip this group.
            if any(idx.item() in parent_indices_to_prune for idx in neighbours_ids):
                continue

            # Perform the Fusion: Calculate new Gaussian's properties
            # Use opacity as the weight for averaging
            neighbours_density = self.get_density[neighbours_ids]
            neighbours_weights = F.softmax(neighbours_density.squeeze(), dim=0).unsqueeze(1)
            
            # Position
            fused_xyz = torch.sum(self.get_xyz[neighbours_ids] * neighbours_weights, dim=0)

            # Scale
            fused_scaling = torch.sum(self.get_scaling[neighbours_ids] * neighbours_weights, dim=0)
            
            # Rotation: inherit from the most opaque neighbour
            most_opaque_idx = neighbours_ids[torch.argmax(neighbours_weights)]
            fused_rotation = self._rotation[most_opaque_idx]
            
            new_density = torch.sum(neighbours_density) + fusion_center_errors[i] * density_correction_factor
            new_density = torch.clamp(new_density, min=1e-7, max=1.0 - 1e-7)

            # We need to store the pre-activation parameter
            fused_density_param = self.density_inverse_activation(new_density)

            # Store all parameters for the new fused Gaussian
            new_gaussians_params.append({
                'xyz': fused_xyz.unsqueeze(0),
                'density': fused_density_param.unsqueeze(0),
                'scaling': self.scaling_inverse_activation(fused_scaling.unsqueeze(0)),
                'rotation': fused_rotation.unsqueeze(0),
                'layer_idx': self.layer_ids[most_opaque_idx].unsqueeze(0), # TODO: maaybe by quantity?
                'max_radii2D': torch.zeros(1, device=self.device)
            })
            
            # Mark all parents in this group to be pruned later
            for idx in neighbours_ids:
                parent_indices_to_prune.add(idx.item())

        if not new_gaussians_params:
            print("No suitable groups found for fusion.", flush=True)
            return

        gaussians_before = self.get_num_gaussians
        num_new_fused = len(new_gaussians_params)
        num_parents_to_prune = len(parent_indices_to_prune)

        # Add the new fused Gaussians
        new_xyz = torch.cat([p['xyz'] for p in new_gaussians_params], dim=0)
        new_densities = torch.cat([p['density'] for p in new_gaussians_params], dim=0)
        new_scaling = torch.cat([p['scaling'] for p in new_gaussians_params], dim=0)
        new_rotation = torch.cat([p['rotation'] for p in new_gaussians_params], dim=0)
        new_layer_indices = torch.cat([p['layer_idx'] for p in new_gaussians_params], dim=0)
        new_max_radii2D = torch.cat([p['max_radii2D'] for p in new_gaussians_params], dim=0)

        self.densification_postfix(
            new_xyz=new_xyz,
            new_densities=new_densities,
            new_scaling=new_scaling,
            new_rotation=new_rotation,
            new_layer_indices=new_layer_indices,
            new_max_radii2D=new_max_radii2D,
        )
        
        # Prune the original parent Gaussians
        prune_mask_for_old_points = torch.zeros(gaussians_before, dtype=torch.bool, device=self.device)
        prune_indices_list = list(parent_indices_to_prune)
        if prune_indices_list:
            prune_mask_for_old_points[prune_indices_list] = True
        
        full_prune_mask = torch.cat([
            prune_mask_for_old_points,
            torch.zeros(num_new_fused, dtype=torch.bool, device=self.device)
        ])
        self.prune_points(full_prune_mask)

        gaussians_after = self.get_num_gaussians
        print(f"Fusion COMPLETE: Fused {num_parents_to_prune} Gaussians into {num_new_fused}. Total: {gaussians_before} -> {gaussians_after}", flush=True)


    def save_model(self, path):
        """
        Saves the model parameters and layer metadata.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "xyz": self._xyz.data,
            "scaling": self._scaling.data,
            "rotation": self._rotation.data,
            "density": self._density.data,
            "layer_ids": self.layer_ids,
            "max_radii2D": self.max_radii2D,
            "iteration": self.optimizer.state_dict(), # Useful if you want to resume
        }
        torch.save(data, path)
        print(f"Model saved to {path}", flush=True)


    def load_model(self, path):
        """
        Loads the model parameters and layer metadata.
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        # Re-initialize parameters with correct shapes
        self._xyz = nn.Parameter(checkpoint["xyz"].requires_grad_(True))
        self._scaling = nn.Parameter(checkpoint["scaling"].requires_grad_(True))
        self._rotation = nn.Parameter(checkpoint["rotation"].requires_grad_(True))
        self._density = nn.Parameter(checkpoint["density"].requires_grad_(True))
        
        self.layer_ids = checkpoint["layer_ids"]
        self.max_radii2D = checkpoint["max_radii2D"]
        
        # Re-init optimizer to match new parameter shapes
        self.init_optimizer()
        print(f"Model loaded from {path}", flush=True)

    def reset_densification_stats(self):
        """
        Resets the accumulation buffers to zero. 
        Call this after densification to start a new 'window'.
        """
        with torch.no_grad():
            self.xyz_gradient_accum.zero_()
            self.denom.zero_()
            # Also reset max_radii2D if you want a fresh window for floater pruning
            self.max_radii2D.zero_()