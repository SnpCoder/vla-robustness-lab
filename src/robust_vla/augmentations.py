"""Multi-axis online robustness augmentation for VLA post-training.

Targets the 4 major OOD failure modes diagnosed on LIBERO-plus:
  1. Sensor Noise + Light/Texture (0.0% / 53.3% -> blur, motion blur, fog, noise, color/light jitter)
  2. Camera Viewpoints + Layout   (0.0% / 36.7% -> affine & perspective jitter, small distractor patches)
  3. Language Instructions        (13.3%        -> compositional online paraphrasing)
  4. Robot Initial States         (3.3%         -> proprioceptive pose noise + pose dropout)
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T2

from robust_vla.paraphrases import paraphrase_task


@dataclass
class RobustAugConfig:
    enabled: bool = True
    # Master probability of leaving a sample completely clean (preserves ID accuracy)
    clean_sample_prob: float = 0.20

    # Axis 1: Photometric / Lighting / Sensor Noise
    color_jitter_prob: float = 0.70
    light_gradient_prob: float = 0.40
    sensor_noise_prob: float = 0.60
    distractor_patch_prob: float = 0.25

    # Axis 2: Camera Viewpoint Geometric Jitter
    viewpoint_main_prob: float = 0.65
    viewpoint_wrist_prob: float = 0.35
    main_degrees: float = 12.0
    main_translate: float = 0.10
    main_scale: tuple[float, float] = (0.85, 1.15)
    main_perspective: float = 0.18
    wrist_degrees: float = 5.0
    wrist_translate: float = 0.04
    wrist_scale: tuple[float, float] = (0.94, 1.06)

    # Axis 3: Language Instruction Paraphrasing
    paraphrase_prob: float = 0.75

    # Axis 4: Robot Proprioceptive State Robustness
    state_noise_prob: float = 0.55
    state_pos_noise_std: float = 0.04
    state_rot_noise_std: float = 0.06
    state_grip_noise_std: float = 0.005
    state_pose_dropout_prob: float = 0.20

    # Keys
    main_camera_key: str = "observation.images.image"
    wrist_camera_key: str = "observation.images.image2"
    state_key: str = "observation.state"
    task_key: str = "task"

    @classmethod
    def from_json(cls, path: str | Path) -> "RobustAugConfig":
        raw = json.loads(Path(path).read_text())
        for k in ("main_scale", "wrist_scale"):
            if k in raw and isinstance(raw[k], list):
                raw[k] = tuple(raw[k])
        return cls(**raw)


def _motion_blur_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Fast directional motion blur on a single (3, H, W) tensor in [0, 1]."""
    ksize = rng.choice([5, 7, 9, 11])
    angle = math.radians(rng.uniform(-45.0, 45.0))
    kernel = torch.zeros((ksize, ksize), dtype=img.dtype, device=img.device)
    center = ksize // 2
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    for t in range(-center, center + 1):
        x = int(round(center + t * cos_a))
        y = int(round(center + t * sin_a))
        if 0 <= x < ksize and 0 <= y < ksize:
            kernel[y, x] = 1.0
    kernel = kernel / kernel.sum().clamp(min=1.0)
    weight = kernel.view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)
    pad = ksize // 2
    out = F.conv2d(F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="reflect"), weight, groups=3)
    return out.squeeze(0).clamp(0.0, 1.0)


def _gaussian_blur_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    ksize = rng.choice([3, 5, 7])
    sigma = rng.uniform(0.8, 3.0)
    coords = torch.arange(ksize, dtype=img.dtype, device=img.device) - (ksize // 2)
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    kernel2d = torch.outer(g, g)
    weight = kernel2d.view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)
    pad = ksize // 2
    out = F.conv2d(F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="reflect"), weight, groups=3)
    return out.squeeze(0).clamp(0.0, 1.0)


def _fog_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Smooth low-frequency haze / fog overlay."""
    _, h, w = img.shape
    grid = rng.choice([4, 6, 8])
    low = torch.rand((1, 1, grid, grid), dtype=img.dtype, device=img.device)
    fog_map = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    fog_map = (fog_map - fog_map.min()) / (fog_map.max() - fog_map.min() + 1e-6)
    strength = rng.uniform(0.20, 0.55)
    fog_color = rng.uniform(0.75, 1.0)
    alpha = (strength * (0.4 + 0.6 * fog_map)).clamp(0.0, 0.75)
    return (img * (1.0 - alpha) + fog_color * alpha).clamp(0.0, 1.0)


def _downscale_blur_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Simulates glass/zoom/resolution degradation quickly."""
    _, h, w = img.shape
    scale = rng.uniform(0.25, 0.55)
    nh, nw = max(16, int(h * scale)), max(16, int(w * scale))
    small = F.interpolate(img.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)
    back = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    return back.clamp(0.0, 1.0)


def _light_gradient_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Apply directional lighting / shadow ramp + subtle color temperature shift."""
    _, h, w = img.shape
    yy = torch.linspace(-1.0, 1.0, h, dtype=img.dtype, device=img.device).view(h, 1)
    xx = torch.linspace(-1.0, 1.0, w, dtype=img.dtype, device=img.device).view(1, w)
    theta = rng.uniform(0.0, 2.0 * math.pi)
    grad = math.cos(theta) * xx + math.sin(theta) * yy  # [-1.4, 1.4]
    amp = rng.uniform(0.15, 0.40)
    gain = (1.0 + amp * grad).clamp(0.45, 1.6).unsqueeze(0)
    tint = torch.tensor(
        [rng.uniform(0.90, 1.10), rng.uniform(0.92, 1.08), rng.uniform(0.88, 1.12)],
        dtype=img.dtype,
        device=img.device,
    ).view(3, 1, 1)
    return (img * gain * tint).clamp(0.0, 1.0)


def _distractor_patches_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Inject 1-3 small random colored patches to improve clutter/occlusion resilience."""
    out = img.clone()
    _, h, w = out.shape
    for _ in range(rng.randint(1, 3)):
        ph = rng.randint(max(8, h // 20), max(12, h // 8))
        pw = rng.randint(max(8, w // 20), max(12, w // 8))
        y0 = rng.randint(0, h - ph)
        x0 = rng.randint(0, w - pw)
        color = torch.tensor(
            [rng.random(), rng.random(), rng.random()], dtype=out.dtype, device=out.device
        ).view(3, 1, 1)
        out[:, y0 : y0 + ph, x0 : x0 + pw] = color
    return out


class MultiAxisRobustAugmenter:
    """Applies online 4-axis OOD robustness augmentations to a raw LeRobot training batch."""

    def __init__(self, cfg: RobustAugConfig, seed: int = 42, device: torch.device | str | None = None):
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.device = torch.device(device) if device is not None else None

        self.color_jitter = T2.ColorJitter(
            brightness=0.35, contrast=0.35, saturation=0.45, hue=0.08
        )
        self.main_affine = T2.RandomAffine(
            degrees=(-cfg.main_degrees, cfg.main_degrees),
            translate=(cfg.main_translate, cfg.main_translate),
            scale=cfg.main_scale,
            interpolation=T2.InterpolationMode.BILINEAR,
        )
        self.main_perspective = T2.RandomPerspective(
            distortion_scale=cfg.main_perspective,
            p=0.45,
            interpolation=T2.InterpolationMode.BILINEAR,
        )
        self.wrist_affine = T2.RandomAffine(
            degrees=(-cfg.wrist_degrees, cfg.wrist_degrees),
            translate=(cfg.wrist_translate, cfg.wrist_translate),
            scale=cfg.wrist_scale,
            interpolation=T2.InterpolationMode.BILINEAR,
        )

    def _augment_image(self, img: torch.Tensor, is_main: bool) -> torch.Tensor:
        # img: (3, H, W) float32 in [0, 1]
        out = img
        if self.rng.random() < self.cfg.color_jitter_prob:
            out = self.color_jitter(out)
        if self.rng.random() < self.cfg.light_gradient_prob:
            out = _light_gradient_single(out, self.rng)

        if is_main:
            if self.rng.random() < self.cfg.viewpoint_main_prob:
                out = self.main_affine(out)
                out = self.main_perspective(out)
        else:
            if self.rng.random() < self.cfg.viewpoint_wrist_prob:
                out = self.wrist_affine(out)

        if self.rng.random() < self.cfg.sensor_noise_prob:
            mode = self.rng.choice(["gaussian_blur", "motion_blur", "fog", "gaussian_noise", "downscale_blur"])
            if mode == "gaussian_blur":
                out = _gaussian_blur_single(out, self.rng)
            elif mode == "motion_blur":
                out = _motion_blur_single(out, self.rng)
            elif mode == "fog":
                out = _fog_single(out, self.rng)
            elif mode == "gaussian_noise":
                std = self.rng.uniform(0.02, 0.08)
                out = (out + torch.randn_like(out) * std).clamp(0.0, 1.0)
            else:
                out = _downscale_blur_single(out, self.rng)

        if is_main and self.rng.random() < self.cfg.distractor_patch_prob:
            out = _distractor_patches_single(out, self.rng)

        return out.clamp(0.0, 1.0)

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        if not self.cfg.enabled:
            return batch

        main_img = batch.get(self.cfg.main_camera_key)
        wrist_img = batch.get(self.cfg.wrist_camera_key)
        state = batch.get(self.cfg.state_key)
        tasks = batch.get(self.cfg.task_key)

        if main_img is None:
            return batch

        bsz = main_img.shape[0]
        if self.device is not None and main_img.device != self.device:
            new_main = main_img.to(self.device, non_blocking=True)
            new_wrist = wrist_img.to(self.device, non_blocking=True) if wrist_img is not None else None
        else:
            new_main = main_img.clone()
            new_wrist = wrist_img.clone() if wrist_img is not None else None
        new_state = state.clone() if state is not None else None
        new_tasks = list(tasks) if isinstance(tasks, (list, tuple)) else tasks

        for i in range(bsz):
            # Keep a clean fraction untouched to anchor In-Distribution accuracy
            if self.rng.random() < self.cfg.clean_sample_prob:
                continue

            # Axis 1 & 2: Visual / Sensor / Viewpoint
            new_main[i] = self._augment_image(new_main[i], is_main=True)
            if new_wrist is not None:
                new_wrist[i] = self._augment_image(new_wrist[i], is_main=False)

            # Axis 3: Language Instruction Paraphrasing
            if isinstance(new_tasks, list) and self.rng.random() < self.cfg.paraphrase_prob:
                new_tasks[i] = paraphrase_task(str(new_tasks[i]), self.rng)

            # Axis 4: Robot Proprioceptive State Noise & Pose Dropout
            if new_state is not None:
                s = new_state[i]
                if s.ndim == 1 and s.shape[0] >= 8:
                    if self.rng.random() < self.cfg.state_pose_dropout_prob:
                        # Zero EEF pose (0:6), keep gripper (6:8) to force visual servoing
                        s[:6] = 0.0
                    elif self.rng.random() < self.cfg.state_noise_prob:
                        s[:3] += torch.randn(3, dtype=s.dtype, device=s.device) * self.cfg.state_pos_noise_std
                        s[3:6] += torch.randn(3, dtype=s.dtype, device=s.device) * self.cfg.state_rot_noise_std
                        s[6:8] += torch.randn(2, dtype=s.dtype, device=s.device) * self.cfg.state_grip_noise_std
                    new_state[i] = s

        batch[self.cfg.main_camera_key] = new_main
        if new_wrist is not None:
            batch[self.cfg.wrist_camera_key] = new_wrist
        if new_state is not None:
            batch[self.cfg.state_key] = new_state
        if new_tasks is not None:
            batch[self.cfg.task_key] = new_tasks
        return batch
