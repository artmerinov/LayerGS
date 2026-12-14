import os
import sys
import gc
import time
from random import randint
from argparse import ArgumentParser

import yaml
import torch
import tigre.algorithms as algs

sys.path.append("./")
from model.gaussian import GaussianModel, render, query
from model.dataset import Scene
from model.utils.loss_utils import l1_loss, ssim, tv_3d_loss
from model.utils.general_utils import make_reproducible
from model.utils.image_utils import evaluate_nvs_task, evaluate_rec_task
from model.utils.sampling_utils import sample_volume_gumbel
from model.utils.denoise_utils import create_fft_gaussian_kernel_3d, apply_fft_gaussian_smoothing_3d
from model.utils.ct_utils import load_scene_data
from model.utils.masking_utils import construct_uncertainty_mask
from model.utils.save_images_utils import save_volume
from model.utils.select_layer_utils import select_last_k_layers, select_prob_chain_layers, select_prob_independent_layers


def run_traditional_solver(proj, angles, geo, solver, noneg):
    """
    Reconstruct a volume from projections with a traditional TIGRE solver.
    Used for the initial volume (noneg=True) and for the 3D error map (noneg=False).
    Returns an array of shape (D, H, W).
    """
    if solver == "sarttv":
        vol, _ = algs.sart_tv(proj=proj, angles=angles, geo=geo, niter=100, tvlambda=50, tviter=50, computel2=True, noneg=noneg, init=None)
    elif solver == "cgls":
        vol, _ = algs.cgls(proj=proj, angles=angles, geo=geo, niter=10, computel2=True)
    elif solver == "sart":
        vol, _ = algs.sart(proj=proj, angles=angles, geo=geo, niter=20, computel2=True, noneg=noneg)
    else:
        raise ValueError(f"Unknown traditional solver: {solver}")
    return vol


def select_trainable_layers(gaussians, strategy):
    """
    Choose which layers are optimized after a new layer is added (None = all layers).
    """
    all_layer_ids = sorted(gaussians.layer_ids.unique().tolist())
    if strategy == "all":
        return None
    elif strategy == "last1":
        return select_last_k_layers(all_layer_ids, k=1)
    elif strategy == "last2":
        return select_last_k_layers(all_layer_ids, k=2)
    elif strategy == "last3":
        return select_last_k_layers(all_layer_ids, k=3)
    elif strategy == "prob_chain_prob80":
        return select_prob_chain_layers(all_layer_ids, prob=0.8)
    elif strategy == "prob_skiplist_prob90_decay90":
        return select_prob_independent_layers(all_layer_ids, base_prob=0.9, decay=0.9)
    elif strategy == "prob_skiplist_prob70_decay90":
        return select_prob_independent_layers(all_layer_ids, base_prob=0.7, decay=0.9)
    elif strategy == "prob_skiplist_prob50_decay90":
        return select_prob_independent_layers(all_layer_ids, base_prob=0.5, decay=0.9)
    else:
        raise ValueError(f"Unknown layer selection strategy: {strategy}")


def compute_loss(gaussians, viewpoint_cam, scene, args):
    """
    Projection loss (L1 + D-SSIM) on one training view, plus 3D TV loss on a random sub-volume.
    """
    true_img = viewpoint_cam.original_image.cuda()
    render_pkg = render(
        viewpoint_camera=viewpoint_cam,
        pc=gaussians,
        debug=args.debug,
        compute_cov3D_python=args.compute_cov3D_python,
    )
    pred_img = render_pkg["render"]

    loss_render = l1_loss(pred_img, true_img)
    loss_dssim = args.lambda_dssim * (1.0 - ssim(pred_img, true_img))
    loss_total = loss_render + loss_dssim

    loss_tv = torch.tensor(0.0)
    if args.lambda_tv > 0:
        tv_vol_nVoxel = torch.tensor([args.tv_vol_size, args.tv_vol_size, args.tv_vol_size])
        tv_vol_sVoxel = torch.tensor(scene.scanner_cfg["dVoxel"]) * tv_vol_nVoxel
        tv_vol_center = (
            (scene.bbox[0] + tv_vol_sVoxel / 2) +
            (scene.bbox[1] - tv_vol_sVoxel - scene.bbox[0]) * torch.rand(3)
        )
        vol_pred = query(
            pc=gaussians,
            center=tv_vol_center,
            nVoxel=tv_vol_nVoxel,
            sVoxel=tv_vol_sVoxel,
            debug=args.debug,
            compute_cov3D_python=args.compute_cov3D_python,
        )["vol"]
        loss_tv = args.lambda_tv * tv_3d_loss(vol_pred, reduction="mean")
        loss_total += loss_tv

    losses = {"loss_total": loss_total, "loss_render": loss_render, "loss_dssim": loss_dssim, "loss_tv": loss_tv}
    return losses, render_pkg


def print_losses(global_step, losses, start_time):
    print(
        f"global_step={global_step}",
        *[f"{k}={v:.5f}" for k, v in losses.items()],
        f"time={time.time() - start_time:.2f}s",
        flush=True,
    )


def evaluate(gaussians, scene, args, global_step, start_time, extra_elapsed_time):
    """
    Evaluate novel-view (2D) and reconstruction (3D) quality, with per-layer statistics.
    """
    te_psnr_2d, te_ssim_2d = evaluate_nvs_task(gaussians, scene, args)
    psnr_3d, ssim_3d = evaluate_rec_task(gaussians, scene, scene.scanner_cfg, args)

    log_entry = {
        "global_step": global_step,
        "num_gaussians_total": gaussians.get_num_gaussians,
        "avg_scale_total": gaussians.get_scaling.mean().item(),
        "avg_density_total": gaussians.get_density.mean().item(),
        "psnr_3d": psnr_3d,
        "ssim_3d": ssim_3d,
        "te_psnr_2d": te_psnr_2d,
        "te_ssim_2d": te_ssim_2d,
        "elapsed_time": (time.time() - start_time - extra_elapsed_time) / 60,
        "extra_elapsed_time": extra_elapsed_time / 60,
    }
    for l_id in sorted(gaussians.layer_ids.unique().tolist()):
        layer_mask = gaussians.layer_ids == l_id
        num_gaussians_in_layer = layer_mask.sum().item()
        if num_gaussians_in_layer > 0:
            avg_scale_in_layer = gaussians.get_scaling[layer_mask].mean().item()
            avg_density_in_layer = gaussians.get_density[layer_mask].mean().item()
        else:
            avg_scale_in_layer = 0.0
            avg_density_in_layer = 0.0
        log_entry[f"num_gaussians_layer{l_id}"] = num_gaussians_in_layer
        log_entry[f"avg_scale_layer{l_id}"] = avg_scale_in_layer
        log_entry[f"avg_density_layer{l_id}"] = avg_density_in_layer

    print(
        "EVALUATION",
        f"global_step={global_step}",
        f"psnr_3d={psnr_3d:.5f}",
        f"ssim_3d={ssim_3d:.5f}",
        f"te_psnr_2d={te_psnr_2d:.5f}",
        f"te_ssim_2d={te_ssim_2d:.5f}",
        flush=True,
    )
    return log_entry


if __name__ == "__main__":

    parser = ArgumentParser(description="Training script parameters")

    # General parameters
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene_name", type=str, default="seashell")
    parser.add_argument("--source_path", type=str, default="data/real_dataset/cone_ntrain_10_angle_360/seashell_cone/")
    parser.add_argument("--output_path", type=str, default="output/real_dataset/cone_ntrain_10_angle_360/seashell_cone")
    parser.add_argument("--no-eval", dest="eval", action="store_false")
    parser.add_argument("--model_path", type=str, default=None)

    # Learning parameters
    parser.add_argument("--position_lr_init", type=float, default=0.0002)
    parser.add_argument("--position_lr_final", type=float, default=0.00002)
    parser.add_argument("--position_lr_max_steps", type=int, default=30_000)
    parser.add_argument("--density_lr_init", type=float, default=0.01)
    parser.add_argument("--density_lr_final", type=float, default=0.001)
    parser.add_argument("--density_lr_max_steps", type=int, default=30_000)
    parser.add_argument("--scaling_lr_init", type=float, default=0.005)
    parser.add_argument("--scaling_lr_final", type=float, default=0.0005)
    parser.add_argument("--scaling_lr_max_steps", type=int, default=30_000)
    parser.add_argument("--rotation_lr_init", type=float, default=0.001)
    parser.add_argument("--rotation_lr_final", type=float, default=0.0001)
    parser.add_argument("--rotation_lr_max_steps", type=int, default=30_000)
    parser.add_argument("--lambda_dssim", type=float, default=0.25)
    parser.add_argument("--lambda_tv", type=float, default=0.25)
    parser.add_argument("--tv_vol_size", type=int, default=32)
    parser.add_argument("--scale_min", type=float, default=0.005)
    parser.add_argument("--scale_max", type=float, default=0.5)

    # Densification parameters (vanilla density control in the final refinement stage)
    group_enable_densification = parser.add_mutually_exclusive_group()
    group_enable_densification.add_argument("--enable-densification", dest="enable_densification", action="store_true", help="Explicitly enable vanilla densification.")
    group_enable_densification.add_argument("--disable-densification", dest="enable_densification", action="store_false", help="Disable vanilla densification.")
    parser.set_defaults(enable_densification=True)
    parser.add_argument("--densification_interval", type=int, default=300)
    parser.add_argument("--densify_from_iter", type=int, default=500)
    parser.add_argument("--densify_until_iter", type=int, default=15_000)
    parser.add_argument("--density_min_threshold", type=float, default=0.00001)
    parser.add_argument("--densify_scale_threshold", type=float, default=0.01)
    parser.add_argument("--densify_grad_threshold", type=float, default=0.0001)
    parser.add_argument("--max_screen_size", type=float, default=None)
    parser.add_argument("--max_scale", type=float, default=None)
    parser.add_argument("--max_num_gaussians", type=int, default=500_000)

    # Pipeline parameters
    parser.add_argument("--compute_cov3D_python", action="store_true")
    parser.add_argument("--debug", action="store_true")

    # Layer-based parameters
    parser.add_argument("--num_points_per_layer", nargs="+", type=int, default=[2500] * 20)
    parser.add_argument("--num_iterations_per_layer", type=int, default=500)
    parser.add_argument("--total_iterations", type=int, default=30_000)
    parser.add_argument("--sigma", type=float, default=2.0, help="Std of the Gaussian blur applied to the positive 3D error map.")
    parser.add_argument("--temperature", type=float, default=0.005, help="Gumbel sampling temperature for densification and sparsification.")
    parser.add_argument("--jitter_strength", type=float, default=0.0)
    parser.add_argument("--scale_correction_factor", type=float, default=0.5, help="Scale of new Gaussians relative to the current mean scale.")
    parser.add_argument("--fusion_radius", type=float, default=0.05)
    parser.add_argument("--fusion_num_centers", type=int, default=30_000)
    parser.add_argument("--layer_selection_strategy", type=str, default="all")
    parser.add_argument("--disable_masking", dest="enable_masking", action="store_false", help="Otsu masking is enabled by default.")
    parser.add_argument("--disable_blur", dest="enable_blur", action="store_false", help="Blur is enabled by default.")
    parser.add_argument("--eta", type=float, default=0.05, help="Density of new Gaussians relative to the sampled error.")
    parser.add_argument("--zeta", type=float, default=1.0, help="Density correction factor for sparsification.")
    parser.add_argument("--traditional_solver", type=str, default="cgls", choices=["cgls", "sart", "sarttv"])
    parser.add_argument("--otsu_steepness", type=float, default=10.0)

    # Save parameters
    parser.add_argument("--save_vol", action="store_true")
    parser.add_argument("--save_model", action="store_true")

    args = parser.parse_args()

    make_reproducible(random_seed=args.seed)

    # Save config to output
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "cfg_args.yml"), "w") as f:
        yaml.dump(vars(args), f, default_flow_style=False, sort_keys=False)

    print("\nParsed arguments:\n", flush=True)
    for key, value in vars(args).items():
        print(f"{key}: {value}", flush=True)
    print("\n", flush=True)

    # Time (evaluation time is tracked separately in extra_elapsed_time)
    start_time = time.time()
    extra_elapsed_time = 0

    # Log of metrics and per-layer statistics, written every 1000 steps
    dynamics_log = []

    # Scene configuration
    scene = Scene(
        model_path=args.model_path,
        source_path=args.source_path,
        eval=args.eval,
        shuffle=False,
        device="cuda:0",
    )

    # Load train projections and TIGRE geometry
    projs, angles, scanner_cfg, geo, _ = load_scene_data(data_path=args.source_path)
    scanner_cfg = scene.scanner_cfg

    # Precompute Otsu mask from a coarse reconstruction of the train projections
    if args.enable_masking:
        print("Precompute OTSU masking based on available GT projections", flush=True)
        otsu_mask = construct_uncertainty_mask(scene, angles, geo, recon_method="sart_tv", niter=100, steepness=args.otsu_steepness)
        otsu_mask = torch.tensor(otsu_mask, device="cuda")
    else:
        print("Masking is disabled. Using a dummy mask.", flush=True)
        otsu_mask = torch.tensor(1.0, device="cuda")

    volume_to_world = max(scanner_cfg["sVoxel"])
    max_scale = args.max_scale * volume_to_world if args.max_scale else None
    densify_scale_threshold = args.densify_scale_threshold * volume_to_world if args.densify_scale_threshold else None

    # ==============================================================================
    # LAYER-BASED TRAINING
    # ==============================================================================

    global_step = 0
    for layer_idx, num_gaussians in enumerate(args.num_points_per_layer):

        # ---------------------------------------------------------
        # LAYER 0: INITIALIZATION FROM COARSE TRADITIONAL RECON
        # ---------------------------------------------------------
        if layer_idx == 0:

            gaussians = GaussianModel(
                position_lr_init=args.position_lr_init,
                position_lr_final=args.position_lr_final,
                position_lr_max_steps=args.position_lr_max_steps,
                density_lr_init=args.density_lr_init,
                density_lr_final=args.density_lr_final,
                density_lr_max_steps=args.density_lr_max_steps,
                scaling_lr_init=args.scaling_lr_init,
                scaling_lr_final=args.scaling_lr_final,
                scaling_lr_max_steps=args.scaling_lr_max_steps,
                rotation_lr_init=args.rotation_lr_init,
                rotation_lr_final=args.rotation_lr_final,
                rotation_lr_max_steps=args.rotation_lr_max_steps,
                device="cuda:0",
            )

            vol = run_traditional_solver(projs[:, ::-1, :], angles, geo, args.traditional_solver, noneg=True)
            vol = torch.tensor(vol, dtype=torch.float32, device="cuda")

            # Sample points for the initial layer
            sampled_coords_xyz, sampled_densities = sample_volume_gumbel(
                vol=vol,
                num_points=args.num_points_per_layer[0],
                temperature=0.1,
                jitter_strength=0.0,
                min_value_threshold=1e-6,
            )
            gaussians.append_pcd_layer(
                new_xyz=sampled_coords_xyz,
                new_density=args.eta * sampled_densities.view(-1, 1),
                scale=None,
                rotation=None,
                layer_idx=layer_idx,
            )
            gaussians.trainable_layer_ids = [layer_idx]  # Only train layer 0

        # ---------------------------------------------------------
        # LAYER 1+: ERROR-GUIDED SPARSIFICATION AND DENSIFICATION
        # ---------------------------------------------------------
        else:

            # 2D residuals on the train views
            error_projs = []
            for viewpoint in scene.getTrainCameras():
                pred_image = render(
                    viewpoint_camera=viewpoint,
                    pc=gaussians,
                    debug=args.debug,
                    compute_cov3D_python=args.compute_cov3D_python,
                )["render"]
                true_image = viewpoint.original_image.cuda()
                error_projs.append((true_image - pred_image).squeeze(0))
            error_projs = torch.stack(error_projs, dim=0)

            # Back-project the residuals into a 3D error map
            torch.cuda.empty_cache()
            error_vol = run_traditional_solver(
                error_projs.detach().cpu().numpy()[:, ::-1, :].copy(), angles, geo, args.traditional_solver, noneg=False
            )

            # Sparsification: fuse Gaussians around the negative error
            neg_error_vol = -error_vol * (error_vol < 0)
            neg_error_vol = torch.tensor(neg_error_vol, device="cuda")

            if neg_error_vol.sum() > 1e-6:
                fusion_centers, fusion_errors = sample_volume_gumbel(
                    vol=neg_error_vol,
                    num_points=args.fusion_num_centers,
                    temperature=args.temperature,
                )
                gaussians.fuse_gaussians(
                    fusion_centers=fusion_centers,
                    fusion_center_errors=-fusion_errors.unsqueeze(1),
                    fusion_radius=args.fusion_radius,
                    density_correction_factor=args.zeta,
                )
            else:
                print("No significant negative error found. Skipping fusion.", flush=True)

            # Densification: add a new layer of Gaussians in the (masked, blurred) positive error
            pos_error_vol = error_vol * (error_vol > 0)
            pos_error_vol = torch.tensor(pos_error_vol).to("cuda")
            guidance_vol = otsu_mask * pos_error_vol

            if args.enable_blur:
                fft_kernel = create_fft_gaussian_kernel_3d(volume_size=guidance_vol.size(), sigma=args.sigma, device="cuda:0")
                guidance_vol = apply_fft_gaussian_smoothing_3d(volume=guidance_vol, fft_kernel=fft_kernel)  # DHW
                guidance_vol = guidance_vol * (guidance_vol > 0)
            else:
                print("Blur is disabled", flush=True)

            if guidance_vol.sum() > 1e-6:
                sampled_xyz_coords, sampled_xyz_error = sample_volume_gumbel(
                    vol=guidance_vol,
                    num_points=num_gaussians,
                    temperature=args.temperature,
                    jitter_strength=args.jitter_strength,
                )
                gaussians.append_pcd_layer(
                    new_xyz=sampled_xyz_coords,
                    new_density=args.eta * sampled_xyz_error.view(-1, 1),
                    scale=args.scale_correction_factor * gaussians.get_scaling.mean() * torch.ones((num_gaussians, 3), device="cuda:0"),
                    rotation=None,
                    layer_idx=layer_idx,
                )
            else:
                print("No significant positive error found. Skipping densification for this layer.", flush=True)

            gaussians.trainable_layer_ids = select_trainable_layers(gaussians, args.layer_selection_strategy)

            # Free space
            del error_vol, guidance_vol
            torch.cuda.empty_cache()
            gc.collect()

            # Print statistics of layers after addition of new layer
            current_layers_ids = sorted(gaussians.layer_ids.unique().tolist())
            print(f"Statistics of layers={current_layers_ids}", flush=True)
            for l in current_layers_ids:
                print(
                    f"Layer={l} stats:",
                    f"num_gaussians={(gaussians.layer_ids == l).sum()}",
                    f"avg_scaling={gaussians.get_scaling[gaussians.layer_ids == l].mean():.5f}",
                    f"avg_density={gaussians.get_density[gaussians.layer_ids == l].mean():.5f}",
                    flush=True,
                )

        # ---------------------------------------------------------
        # TRAINING LOOP FOR EACH LAYER
        # ---------------------------------------------------------
        tr_viewpoint_stack = None
        for _ in range(args.num_iterations_per_layer):

            global_step += 1
            gaussians.optimizer.zero_grad(set_to_none=True)

            if not tr_viewpoint_stack:
                tr_viewpoint_stack = scene.getTrainCameras().copy()
            tr_viewpoint_cam = tr_viewpoint_stack.pop(randint(0, len(tr_viewpoint_stack) - 1))

            losses, _ = compute_loss(gaussians, tr_viewpoint_cam, scene, args)
            losses["loss_total"].backward()
            gaussians.zero_frozen_gradients()
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            gaussians.update_learning_rate(global_step)

            if global_step % 100 == 0:
                print_losses(global_step, losses, start_time)

            extra_start_time = time.time()
            if global_step % 1_000 == 0:
                with torch.no_grad():
                    dynamics_log.append(evaluate(gaussians, scene, args, global_step, start_time, extra_elapsed_time))
            extra_elapsed_time += time.time() - extra_start_time

    # ==============================================================================
    # FINAL REFINEMENT (VANILLA GS STYLE)
    # ==============================================================================

    remaining_steps = args.total_iterations - global_step
    print(f"remaining_steps={remaining_steps}", flush=True)

    # If the layer stage already passed densify_until_iter, still run one densification step
    force_one_densification = args.enable_densification and global_step >= args.densify_until_iter
    dens_steps = set(range(args.densify_from_iter, args.densify_until_iter + 1, args.densification_interval))

    tr_viewpoint_stack = None
    for _ in range(remaining_steps):

        global_step += 1
        gaussians.optimizer.zero_grad(set_to_none=True)

        if not tr_viewpoint_stack:
            tr_viewpoint_stack = scene.getTrainCameras().copy()
        tr_viewpoint_cam = tr_viewpoint_stack.pop(randint(0, len(tr_viewpoint_stack) - 1))

        losses, render_pkg = compute_loss(gaussians, tr_viewpoint_cam, scene, args)
        losses["loss_total"].backward()
        gaussians.zero_frozen_gradients()

        if args.enable_densification:
            visibility_filter = render_pkg["visibility_filter"]
            radii = render_pkg["radii"]

            with torch.no_grad():
                # Accumulate position gradient
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(render_pkg["viewspace_points"], visibility_filter)

                # Run density control
                if (global_step in dens_steps) or force_one_densification:
                    print(f"\n[ITER={global_step:05d}] Densification...", flush=True)
                    points_before = gaussians.get_num_gaussians
                    gaussians.densify_and_prune(
                        max_grad=args.densify_grad_threshold,
                        min_density=args.density_min_threshold,
                        max_num_gaussians=args.max_num_gaussians,
                        densify_scale_threshold=densify_scale_threshold,
                        max_screen_size=args.max_screen_size,
                        max_scale=max_scale,
                    )
                    gaussians.reset_densification_stats()
                    points_after = gaussians.get_num_gaussians
                    if points_before != points_after:
                        print(f"[ITER={global_step:05d}] Points changed from {points_before} to {points_after}\n", flush=True)
                    force_one_densification = False

        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        gaussians.update_learning_rate(global_step)

        if global_step % 100 == 0:
            print_losses(global_step, losses, start_time)

        extra_start_time = time.time()
        if global_step % 1_000 == 0:
            with torch.no_grad():
                dynamics_log.append(evaluate(gaussians, scene, args, global_step, start_time, extra_elapsed_time))
        extra_elapsed_time += time.time() - extra_start_time

    elapsed_time = time.time() - start_time - extra_elapsed_time

    # ==============================================================================
    # FINAL EVALUATION
    # ==============================================================================

    with torch.no_grad():

        # 2D metrics on test views (NVS task) and 3D metrics (reconstruction task)
        te_psnr_2d, te_ssim_2d = evaluate_nvs_task(gaussians, scene, args)
        psnr_3d, ssim_3d = evaluate_rec_task(gaussians, scene, scanner_cfg, args)

        print(
            "FINAL EVALUATION",
            f"global_step={global_step}",
            f"psnr_3d={psnr_3d:.5f}",
            f"ssim_3d={ssim_3d:.5f}",
            f"te_psnr_2d={te_psnr_2d:.5f}",
            f"te_ssim_2d={te_ssim_2d:.5f}",
            flush=True,
        )

        eval_dict = {
            "layer_idx": layer_idx,
            "global_step": global_step,
            "num_gaussians": gaussians.get_num_gaussians,
            "elapsed_time": elapsed_time / 60,
            "extra_elapsed_time": extra_elapsed_time / 60,
            "psnr_3d": psnr_3d,
            "ssim_3d": ssim_3d,
            "te_psnr_2d": te_psnr_2d,
            "te_ssim_2d": te_ssim_2d,
        }
        os.makedirs(os.path.join(args.output_path, "evaluation"), exist_ok=True)

        eval_dict_path = os.path.join(args.output_path, "evaluation", "eval.yml")
        with open(eval_dict_path, "w") as f:
            yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)
        print(f"Wrote final model evaluation summary to {eval_dict_path}", flush=True)

        dynamics_log_path = os.path.join(args.output_path, "evaluation", "dynamics_log.yml")
        with open(dynamics_log_path, "w") as f:
            yaml.dump(dynamics_log, f, default_flow_style=False, sort_keys=False)
        print(f"Wrote training dynamics log to {dynamics_log_path}", flush=True)

        if args.save_vol:
            vol_file = os.path.join(args.output_path, "evaluation", "recon_volume.npy")
            save_volume(gaussians, scanner_cfg, args, vol_file)

        if args.save_model:
            final_model_path = os.path.join(args.output_path, "point_cloud", "iteration_final", "model.pth")
            gaussians.save_model(final_model_path)
