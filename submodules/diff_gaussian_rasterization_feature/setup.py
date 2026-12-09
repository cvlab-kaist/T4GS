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

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = os.path.dirname(os.path.abspath(__file__))

# GLM is shared with the RGB rasterizer, where it is a git submodule.
glm = os.path.join(root, "..", "diff_gaussian_rasterization_w_pose", "third_party", "glm")
if not os.path.isfile(os.path.join(glm, "glm", "glm.hpp")):
    raise RuntimeError(
        f"GLM headers not found in {os.path.normpath(glm)}. "
        "Run `git submodule update --init --recursive` in the repository root first."
    )

setup(
    name="diff_gaussian_rasterization_feature",
    packages=["diff_gaussian_rasterization_feature"],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization_feature._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "rasterize_points.cu",
                "ext.cpp",
            ],
            extra_compile_args={"nvcc": ["-I" + glm]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
