# Layer-Based Gaussian Splatting with 3D Error Guidance for Sparse-View CT Reconstruction

Implementation for the paper ["Layer-Based Gaussian Splatting with 3D Error Guidance for Sparse-View CT Reconstruction"](https://openaccess.thecvf.com/content/WACV2027/html/Merinov_Layer-Based_Gaussian_Splatting_with_3D_Error_Guidance_for_Sparse-View_CT_WACV_2027_paper.html) (WACV 2027). This work presents a progressive framework for sparse-view CT reconstruction that iteratively adds new layers of Gaussians to correct volumetric errors. The process is guided by a 3D error map, back-projected from 2D residuals, which allocates model capacity where it is needed.

## Requirements

The codebase was developed and tested on a Linux system with Python 3.10, CUDA 12.1, and GCC 12. The environment setup we used is provided in the scripts below (written for our SLURM cluster, adapt the paths and modules to your system).

```
git clone --recursive https://github.com/artmerinov/LayerGS.git
cd LayerGS/slurm_scripts/create_env

sbatch create_env.batch
sbatch create_env_add_tigre.batch
sbatch create_env_add_submodules_simple_knn.batch
sbatch create_env_add_submodules_rasterization_voxelization.batch
```

## Dataset

To generate sparse-view projections from a given volume:

```
cd slurm_scripts/prepare_data
sbatch generate_projections.batch
```

## Training

To train a model on a single scene (default parameters are defined in `train.py`):

```
cd slurm_scripts/train
sbatch train_category.batch
```

## Citation

```
@InProceedings{Merinov_2027_WACV,
    author    = {Merinov, Artem and Li, Xia and Torcinovich, Alessandro and Lanz, Oswald},
    title     = {Layer-Based {Gaussian} Splatting with {3D} Error Guidance for Sparse-View {CT} Reconstruction},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {January},
    year      = {2027},
    pages     = {7591-7600}
}
```

## Acknowledgements

Our implementation is based on the following projects:
- [Radiative Gaussian Splatting for Efficient X-ray Novel View Synthesis](https://github.com/Ruyi-Zha/r2_gaussian).
- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://github.com/graphdeco-inria/gaussian-splatting)

## License

This code is released under the Gaussian-Splatting license for non-commercial research use (see [LICENSE.md](LICENSE.md)).