"""Multi-axis online robustness augmentation for VLA post-training (V1 + V2).

V2 upgrades over V1 based on LIBERO-plus subtype diagnostics:
  - Adds radial `zoom_blur` (fixes 0.0% zoom_blur blind spot)
  - Widens `gaussian_blur` to sigma in [0.8, 7.5], kernel up to 15 (fixes 17.4% gaussian_blur)
  - Adds extreme gamma exposure (0.42 - 2.25) & white-balance shift (fixes L4-L5 Light Conditions)
  - Adds optional main-camera modality dropout / heavy occlusion (forces invariant wrist servoing)
  - Supports V2 multi-style long/conversational/passive paraphraser (`paraphrase_v2=True`)
  - Supports optional 6D EEF pose masking via normalizer (`mask_eef_pose_in_normalizer=True`)
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T2

from robust_vla.paraphrases import paraphrase_task
from robust_vla.paraphrases_v2 import paraphrase_task_v2


@dataclass
class RobustAugConfig:
    enabled: bool = True
    clean_sample_prob: float = 0.20

    # Axis 1: Photometric / Lighting / Sensor Noise
    color_jitter_prob: float = 0.70
    light_gradient_prob: float = 0.40
    gamma_exposure_prob: float = 0.0
    sensor_noise_prob: float = 0.60
    distractor_patch_prob: float = 0.25
    gaussian_blur_max_sigma: float = 3.0
    enable_zoom_blur: bool = False

    # Axis 2: Camera Viewpoint Geometric Jitter & Main-Cam Dropout
    viewpoint_main_prob: float = 0.65
    viewpoint_wrist_prob: float = 0.35
    main_degrees: float = 12.0
    main_translate: float = 0.10
    main_scale: tuple[float, float] = (0.85, 1.15)
    main_perspective: float = 0.18
    wrist_degrees: float = 5.0
    wrist_translate: float = 0.04
    wrist_scale: tuple[float, float] = (0.94, 1.06)
    main_cam_dropout_prob: float = 0.0

    # Axis 3: Language Instruction Paraphrasing
    paraphrase_prob: float = 0.75
    paraphrase_v2: bool = False
    tokenizer_max_length_override: int | None = None

    # Axis 4: Robot Proprioceptive State Robustness
    state_noise_prob: float = 0.55
    state_pos_noise_std: float = 0.04
    state_rot_noise_std: float = 0.06
    state_grip_noise_std: float = 0.005
    state_pose_dropout_prob: float = 0.20
    # If true, sets normalizer stats mean[:6]=0, std[:6]=1e6 in policy_preprocessor so BOTH
    # training and vanilla lerobot-eval consistently zero absolute 6D EEF pose (keeping gripper 6:8).
    mask_eef_pose_in_normalizer: bool = False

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
    ksize = rng.choice([5, 7, 9, 11, 15])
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


def _gaussian_blur_single(img: torch.Tensor, rng: random.Random, max_sigma: float = 3.0) -> torch.Tensor:
    sigma = rng.uniform(0.8, max_sigma)
    ksize = min(15, max(3, int(round(sigma * 3.0)) | 1))
    coords = torch.arange(ksize, dtype=img.dtype, device=img.device) - (ksize // 2)
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    pad = ksize // 2
    x = img.unsqueeze(0)
    wx = g.view(1, 1, 1, ksize).repeat(3, 1, 1, 1)
    wy = g.view(1, 1, ksize, 1).repeat(3, 1, 1, 1)
    x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), wx, groups=3)
    x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), wy, groups=3)
    return x.squeeze(0).clamp(0.0, 1.0)


def _zoom_blur_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Fast GPU radial zoom blur matching LIBERO-plus zoom_blur (factors 1.02 - 1.48)."""
    _, h, w = img.shape
    max_zoom = rng.uniform(1.12, 1.48)
    n_steps = rng.choice([5, 7, 9])
    acc = img.clone()
    x_in = img.unsqueeze(0)
    for k in range(1, n_steps + 1):
        zf = 1.0 + (max_zoom - 1.0) * (k / n_steps)
        ch = max(16, int(round(h / zf)))
        cw = max(16, int(round(w / zf)))
        top = (h - ch) // 2
        left = (w - cw) // 2
        crop = x_in[:, :, top : top + ch, left : left + cw]
        zoomed = F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
        acc = acc + zoomed
    return (acc / (n_steps + 1)).clamp(0.0, 1.0)


def _fog_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    _, h, w = img.shape
    grid = rng.choice([4, 6, 8])
    low = torch.rand((1, 1, grid, grid), dtype=img.dtype, device=img.device)
    fog_map = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    fog_map = (fog_map - fog_map.min()) / (fog_map.max() - fog_map.min() + 1e-6)
    strength = rng.uniform(0.20, 0.60)
    fog_color = rng.uniform(0.75, 1.0)
    alpha = (strength * (0.4 + 0.6 * fog_map)).clamp(0.0, 0.78)
    return (img * (1.0 - alpha) + fog_color * alpha).clamp(0.0, 1.0)


def _downscale_blur_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    _, h, w = img.shape
    scale = rng.uniform(0.20, 0.55)
    nh, nw = max(16, int(h * scale)), max(16, int(w * scale))
    small = F.interpolate(img.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)
    back = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    return back.clamp(0.0, 1.0)


def _gamma_exposure_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Extreme dark/bright gamma exposure + white-balance shift for L4-L5 Light Conditions."""
    gamma = rng.uniform(0.42, 2.25)
    out = img.clamp(min=1e-4).pow(gamma)
    wb = torch.tensor(
        [rng.uniform(0.80, 1.22), rng.uniform(0.85, 1.15), rng.uniform(0.78, 1.25)],
        dtype=img.dtype,
        device=img.device,
    ).view(3, 1, 1)
    return (out * wb).clamp(0.0, 1.0)


def _light_gradient_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    _, h, w = img.shape
    yy = torch.linspace(-1.0, 1.0, h, dtype=img.dtype, device=img.device).view(h, 1)
    xx = torch.linspace(-1.0, 1.0, w, dtype=img.dtype, device=img.device).view(1, w)
    theta = rng.uniform(0.0, 2.0 * math.pi)
    grad = math.cos(theta) * xx + math.sin(theta) * yy
    amp = rng.uniform(0.18, 0.48)
    gain = (1.0 + amp * grad).clamp(0.35, 1.7).unsqueeze(0)
    tint = torch.tensor(
        [rng.uniform(0.88, 1.12), rng.uniform(0.90, 1.10), rng.uniform(0.85, 1.15)],
        dtype=img.dtype,
        device=img.device,
    ).view(3, 1, 1)
    return (img * gain * tint).clamp(0.0, 1.0)


def _distractor_patches_single(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    out = img.clone()
    _, h, w = out.shape
    for _ in range(rng.randint(1, 3)):
        ph = rng.randint(max(8, h // 20), max(12, h // 7))
        pw = rng.randint(max(8, w // 20), max(12, w // 7))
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
            brightness=0.40, contrast=0.40, saturation=0.50, hue=0.10
        )
        self.main_affine = T2.RandomAffine(
            degrees=(-cfg.main_degrees, cfg.main_degrees),
            translate=(cfg.main_translate, cfg.main_translate),
            scale=cfg.main_scale,
            interpolation=T2.InterpolationMode.BILINEAR,
        )
        self.main_perspective = T2.RandomPerspective(
            distortion_scale=cfg.main_perspective,
            p=0.50,
            interpolation=T2.InterpolationMode.BILINEAR,
        )
        self.wrist_affine = T2.RandomAffine(
            degrees=(-cfg.wrist_degrees, cfg.wrist_degrees),
            translate=(cfg.wrist_translate, cfg.wrist_translate),
            scale=cfg.wrist_scale,
            interpolation=T2.InterpolationMode.BILINEAR,
        )

    def _augment_image(self, img: torch.Tensor, is_main: bool) -> torch.Tensor:
        if is_main and self.cfg.main_cam_dropout_prob > 0 and self.rng.random() < self.cfg.main_cam_dropout_prob:
            return (torch.rand_like(img) * 0.25).clamp(0.0, 1.0)

        out = img
        if self.rng.random() < self.cfg.color_jitter_prob:
            out = self.color_jitter(out)
        if self.cfg.gamma_exposure_prob > 0 and self.rng.random() < self.cfg.gamma_exposure_prob:
            out = _gamma_exposure_single(out, self.rng)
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
            modes = ["gaussian_blur", "motion_blur", "fog", "gaussian_noise", "downscale_blur"]
            if self.cfg.enable_zoom_blur:
                modes.extend(["zoom_blur", "gaussian_blur"])
            mode = self.rng.choice(modes)
            if mode == "gaussian_blur":
                out = _gaussian_blur_single(out, self.rng, max_sigma=self.cfg.gaussian_blur_max_sigma)
            elif mode == "motion_blur":
                out = _motion_blur_single(out, self.rng)
            elif mode == "zoom_blur":
                out = _zoom_blur_single(out, self.rng)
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
        para_fn = paraphrase_task_v2 if self.cfg.paraphrase_v2 else paraphrase_task

        for i in range(bsz):
            if self.rng.random() < self.cfg.clean_sample_prob:
                continue

            new_main[i] = self._augment_image(new_main[i], is_main=True)
            if new_wrist is not None:
                new_wrist[i] = self._augment_image(new_wrist[i], is_main=False)

            if isinstance(new_tasks, list) and self.rng.random() < self.cfg.paraphrase_prob:
                new_tasks[i] = para_fn(str(new_tasks[i]), self.rng)

            if new_state is not None and not self.cfg.mask_eef_pose_in_normalizer:
                s = new_state[i]
                if s.ndim == 1 and s.shape[0] >= 8:
                    if self.rng.random() < self.cfg.state_pose_dropout_prob:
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
