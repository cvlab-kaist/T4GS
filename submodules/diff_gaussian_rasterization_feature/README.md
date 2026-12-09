# Differential Gaussian Rasterization with Feature Channels

A variant of [`diff_gaussian_rasterization_w_pose`](../diff_gaussian_rasterization_w_pose) that, next to
color and depth, alpha-blends one feature vector per Gaussian into a feature map. It is the feature
rasterizer of [C3G](https://github.com/cvlab-kaist/C3G), built here with 16 channels for the Wan VAE latent
example in [`scripts/vae_lifting`](../../scripts/vae_lifting).

* The feature map is rendered with the same alpha blending as the color, with the per-Gaussian features in
  place of the colors.
* Gradients of the feature map flow to the features only. They do not reach the Gaussian means, covariances
  or opacities.
* The number of feature channels is fixed at compile time by `NUM_SEMANTIC_CHANNELS` in
  [`cuda_rasterizer/config.h`](cuda_rasterizer/config.h). Change it and reinstall the package for features
  of a different width.

## Install

From the repository root, after `git submodule update --init --recursive` (the GLM headers are shared with
`diff_gaussian_rasterization_w_pose`):

```bash
pip install --no-build-isolation ./submodules/diff_gaussian_rasterization_feature
```

It installs as `diff_gaussian_rasterization_feature` and does not replace `diff_gaussian_rasterization`.

## License

The code is built on [Differential Gaussian Rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization)
and the rasterizer of [Gaussian Splatting SLAM](https://github.com/muskie82/MonoGS), and is covered by the
Gaussian-Splatting License in [LICENSE.md](LICENSE.md) (non-commercial research use).
