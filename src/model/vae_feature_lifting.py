"""Feature lifting on frozen T4GS attention, with Wan VAE latents as the lifted feature.

A feature stream runs next to the Gaussian decoder. At every layer it reuses the query and key
projections of the Gaussian decoder, so both streams share one attention map, and applies its own
value projection to the feature tokens. The Gaussian decoder computes exactly the same output as
without the feature stream; only the feature value/output projections, feed-forward layers, final
normalization and linear head are trained.
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

from .encoder.common.gmae import FeedForward


class FeatureValueBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.to_anotherv = nn.Linear(dim, dim, bias=False)
        self.to_yout = nn.Linear(dim, dim)
        self.ff = FeedForward(dim, dim * 2)

    def forward(self, y, q, k):
        v = rearrange(self.to_anotherv(y), "b n (h d) -> b h n d", h=q.shape[1])
        z = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        y = y + self.to_yout(rearrange(z, "b h n d -> b n (h d)"))
        return y + self.ff(y)


class FrozenGeometryFeatureDecoder(nn.Module):
    """Drop-in replacement for the encoder's `gmae_decoder` that also decodes one feature per Gaussian.

    `geometry` is the trained Gaussian decoder (a `Transformer`). Its token stream x is computed as
    before, without gradients. The feature stream y has the same token layout as x: the context
    feature tokens followed by one slot per Gaussian query.
    """

    def __init__(self, geometry, dim=2048, channels=16, gaussians_per_token=1):
        super().__init__()
        self.geometry = geometry.requires_grad_(False).eval()
        self.feature_blocks = nn.ModuleList([FeatureValueBlock(dim) for _ in geometry.layers])
        self.feature_norm = nn.LayerNorm(dim)
        self.feature_head = nn.Linear(dim, channels * gaussians_per_token)
        self.channels = channels
        self.gaussians_per_token = gaussians_per_token
        # Set by the lifter before each encoder call; `features` collects one entry per decoded timestamp.
        self.context_feature = None
        self.gaussian_slots = None
        self.features = []

    def forward(self, x, mask=None, context_feature=None, xpos=None):
        if mask is not None or xpos is not None:
            raise NotImplementedError("The feature stream expects the T4GS decoder without mask or RoPE.")
        y = torch.cat([self.context_feature, self.gaussian_slots], dim=1)
        if x.shape != y.shape:
            raise ValueError(f"Patch/feature sequence mismatch: {x.shape} vs {y.shape}")
        for (attn, ff), feature_block in zip(self.geometry.layers, self.feature_blocks):
            with torch.no_grad():
                q, k, v = [
                    rearrange(t, "b n (h d) -> b h n d", h=attn.heads)
                    for t in attn.to_qkv(attn.norm(x)).chunk(3, dim=-1)
                ]
                if attn.rope is not None:
                    raise NotImplementedError("The feature stream expects the T4GS decoder without mask or RoPE.")
                z = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
                x = x + attn.to_out(rearrange(z, "b h n d -> b n (h d)"))
                x = x + ff(x)
            if torch.is_grad_enabled():
                y = checkpoint(feature_block, y, q.detach(), k.detach(), use_reentrant=False)
            else:
                y = feature_block(y, q, k)
        raw = self.feature_head(self.feature_norm(y)[:, -self.gaussian_slots.shape[1]:])
        self.features.append(
            rearrange(raw, "b n (g c) -> b (n g) c", g=self.gaussians_per_token, c=self.channels)
        )
        return self.geometry.norm(x)

    def trainable_parameters(self):
        yield from self.feature_blocks.parameters()
        yield from self.feature_norm.parameters()
        yield from self.feature_head.parameters()

    def feature_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("geometry.")}

    def load_feature_state_dict(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith("geometry.") for k in missing):
            raise ValueError(f"Feature checkpoint mismatch: {missing}, {unexpected}")


class VAEFeatureLifter(nn.Module):
    """Wraps a trained T4GS encoder and predicts a 16-channel Wan VAE latent for every Gaussian.

    The encoder is frozen and kept in eval mode. Its Gaussian decoder is replaced in place by a
    `FrozenGeometryFeatureDecoder`, so the encoder keeps returning the same Gaussians.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.decoder = FrozenGeometryFeatureDecoder(
            encoder.gmae_decoder, gaussians_per_token=encoder.cfg.gaussians_per_token
        )
        encoder.gmae_decoder = self.decoder

    def forward(self, context, context_latents, timestamps):
        """
        context: the encoder's context batch (image, index, ...).
        context_latents: [batch, view, 16, h, w] latents of the context frames.
        timestamps: 1D tensor of frame indices to decode.
        Returns ({timestamp: Gaussians}, {timestamp: [batch, gaussian, 16] features}).
        """
        # Resize the latents to the encoder's patch grid (224 / 14 = 16) so that the feature tokens
        # line up one-to-one with the image tokens whose attention they reuse.
        b, v, c, _, _ = context_latents.shape
        h, w = context["image"].shape[-2:]
        patch_h, patch_w = h // self.encoder.patch_size, w // self.encoder.patch_size
        small = F.interpolate(
            context_latents.flatten(0, 1).float(), size=(patch_h, patch_w), mode="bilinear", align_corners=False
        )
        tokens = rearrange(small, "(b v) c h w -> b (v h w) c", b=b, v=v)
        dim = self.decoder.feature_norm.normalized_shape[0]
        self.decoder.context_feature = F.pad(tokens, (0, dim - c))
        self.decoder.gaussian_slots = self.encoder.gaussian_tokens.detach().unsqueeze(0).expand(b, -1, -1)
        self.decoder.features = []
        self.encoder.eval()
        try:
            gaussians = self.encoder(context, 0, target_timestamps=timestamps, visualization_dump=None)
            features = dict(zip(timestamps.tolist(), self.decoder.features))
            return gaussians, features
        finally:
            self.decoder.features = []
            self.decoder.context_feature = None
            self.decoder.gaussian_slots = None
