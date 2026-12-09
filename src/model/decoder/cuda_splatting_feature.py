"""Render per-Gaussian features: alpha blending with the features in place of the colors.

Needs the feature rasterizer in submodules/diff_gaussian_rasterization_feature, which is installed
separately and is only used by the feature lifting scripts.
"""
from math import isqrt

import torch
from diff_gaussian_rasterization_feature import (
    FeatureDetachGaussianRasterizationSettings,
    FeatureDetachGaussianRasterizer,
)
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ...geometry.projection import get_fov
from .cuda_splatting import get_projection_matrix


def render_feature_cuda(
    extrinsics: Float[Tensor, "batch 4 4"],
    intrinsics: Float[Tensor, "batch 3 3"],
    near: Float[Tensor, " batch"],
    far: Float[Tensor, " batch"],
    image_shape: tuple[int, int],
    gaussian_means: Float[Tensor, "batch gaussian 3"],
    gaussian_covariances: Float[Tensor, "batch gaussian 3 3"],
    gaussian_sh_coefficients: Float[Tensor, "batch gaussian 3 d_sh"],
    gaussian_opacities: Float[Tensor, "batch gaussian"],
    gaussian_features: Float[Tensor, "batch gaussian feature_dim"],
    scale_invariant: bool = True,
    low_pass_filter: float = 0.3,
) -> Float[Tensor, "batch feature_dim height width"]:
    """Same camera and scale handling as render_cuda; returns the feature map instead of the image.

    feature_dim must equal NUM_SEMANTIC_CHANNELS of the installed feature rasterizer.
    """
    # Make sure everything is in a range where numerical issues don't appear.
    if scale_invariant:
        scale = 1 / near
        extrinsics = extrinsics.clone()
        extrinsics[..., :3, 3] = extrinsics[..., :3, 3] * scale[:, None]
        gaussian_covariances = gaussian_covariances * (scale[:, None, None, None] ** 2)
        gaussian_means = gaussian_means * scale[:, None, None]
        near = near * scale
        far = far * scale

    _, _, _, n = gaussian_sh_coefficients.shape
    degree = isqrt(n) - 1
    shs = rearrange(gaussian_sh_coefficients, "b g xyz n -> b g n xyz").contiguous()

    b, _, _ = extrinsics.shape
    h, w = image_shape

    fov_x, fov_y = get_fov(intrinsics).unbind(dim=-1)
    tan_fov_x = (0.5 * fov_x).tan()
    tan_fov_y = (0.5 * fov_y).tan()

    projection_matrix = get_projection_matrix(near, far, fov_x, fov_y)
    projection_matrix = rearrange(projection_matrix, "b i j -> b j i")
    view_matrix = rearrange(extrinsics.inverse(), "b i j -> b j i")
    full_projection = view_matrix @ projection_matrix

    row, col = torch.triu_indices(3, 3)
    background = torch.zeros(3, dtype=torch.float32, device=gaussian_means.device)

    all_features = []
    for i in range(b):
        settings = FeatureDetachGaussianRasterizationSettings(
            image_height=h,
            image_width=w,
            tanfovx=tan_fov_x[i].item(),
            tanfovy=tan_fov_y[i].item(),
            bg=background,
            scale_modifier=1.0,
            viewmatrix=view_matrix[i],
            projmatrix=full_projection[i],
            projmatrix_raw=projection_matrix[i],
            sh_degree=degree,
            campos=extrinsics[i, :3, 3],
            prefiltered=False,
            debug=False,
            low_pass=low_pass_filter,
        )
        rasterizer = FeatureDetachGaussianRasterizer(settings)
        _, features, _, _, _, _ = rasterizer(
            means3D=gaussian_means[i],
            means2D=torch.zeros_like(gaussian_means[i], requires_grad=True),
            shs=shs[i],
            semantic_feature=gaussian_features[i],
            opacities=gaussian_opacities[i, ..., None],
            cov3D_precomp=gaussian_covariances[i, :, row, col],
        )
        all_features.append(features)

    return torch.stack(all_features)
