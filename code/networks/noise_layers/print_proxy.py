import os, sys, random
import torch
import torch.nn as nn
_HALFTONE_DIR = "/home/hdda/pk/print/AAAI/halftone"
if _HALFTONE_DIR not in sys.path:
    sys.path.insert(0, _HALFTONE_DIR)
class RandomPoisson(nn.Module):
    def __init__(self, peak_range: tuple = (50, 120)):
        super().__init__()
        self.peak_range = peak_range
    def forward(self, image_and_cover):
        x, _ = image_and_cover
        peak  = random.uniform(*self.peak_range)
        x_01  = (x + 1.0) * 0.5
        noisy = torch.poisson(x_01 * peak) / peak
        return noisy.clamp(0.0, 1.0) * 2.0 - 1.0
class RandomCSBDistortion(nn.Module):
    def __init__(
        self,
        brightness: float = 0.07,
        contrast:   float = 0.08,
        saturation: float = 0.10,
    ):
        super().__init__()
        self.b = brightness
        self.c = contrast
        self.s = saturation
    def forward(self, image_and_cover):
        x, _ = image_and_cover
        x = (x + 1.0) * 0.5
        if random.random() < 0.7:
            delta = random.uniform(-self.b, self.b)
            x = (x + delta).clamp(0.0, 1.0)
        if random.random() < 0.7:
            factor = random.uniform(1.0 - self.c, 1.0 + self.c)
            mean = x.mean(dim=[2, 3], keepdim=True)
            x = ((x - mean) * factor + mean).clamp(0.0, 1.0)
        if random.random() < 0.7:
            s_factor = random.uniform(1.0 - self.s, 1.0 + self.s)
            gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
            x = ((x - gray) * s_factor + gray).clamp(0.0, 1.0)
        return x * 2.0 - 1.0
class RandomHalftoneScale(nn.Module):
    def __init__(
        self,
        texture_strength: float = 0.30,
        beta_range:  tuple = (0.05, 0.20),
        scale_range: tuple = (0.5, 2.0),
    ):
        super().__init__()
        from diverse_halftone import DiverseHalftone
        from networks.noise_layers.print_proxy_v2 import PRINT_SHEET_PATTERN_DIR
        self.halftone = DiverseHalftone(
            PRINT_SHEET_PATTERN_DIR,
            texture_strength=texture_strength,
        )
        self.ts          = texture_strength
        self.beta_range  = beta_range
        self.scale_range = scale_range
        self._on_device  = None
    def _ensure_device(self, device):
        if self._on_device != device:
            self.halftone.to(device)
            self._on_device = device
    def forward(self, image_and_cover):
        x, _ = image_and_cover
        self._ensure_device(x.device)
        B     = x.shape[0]
        beta  = random.uniform(*self.beta_range)
        scale = random.uniform(*self.scale_range)
        rgb01 = (x + 1.0) * 0.5
        self.halftone._tile_cache.clear()
        g = self.halftone.fixed_geometry(B)
        g["scale"] = torch.full((B,), scale, dtype=torch.float32)
        g = {k: v.to(x.device) for k, v in g.items()}
        textured, raw = self.halftone.forward_rgb(rgb01, g)
        self.halftone._tile_cache.clear()
        out = ((1.0 - beta) * textured + beta * raw).clamp(0.0, 1.0)
        return out * 2.0 - 1.0
class RandomPrintFull(nn.Module):
    def __init__(
        self,
        brightness: float = 0.07,
        contrast:   float = 0.08,
        saturation: float = 0.10,
        texture_strength: float = 0.30,
        beta_range:  tuple = (0.05, 0.20),
        scale_range: tuple = (0.5, 2.0),
    ):
        super().__init__()
        self.csb = RandomCSBDistortion(brightness, contrast, saturation)
        self.ht  = RandomHalftoneScale(texture_strength, beta_range, scale_range)
    def forward(self, image_and_cover):
        after_csb = self.csb(image_and_cover)
        cover = image_and_cover[1]
        return self.ht((after_csb, cover))