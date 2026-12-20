"""DINOv2 patch features from ONNX Runtime, pooled into one descriptor per image (VLAD or GeM).

VLAD follows AnyLoc: patch features are L2-normalised, hard-assigned to the nearest of k cluster
centres by cosine similarity, residuals are summed per cluster, each cluster's sum is L2-normalised
("intra-normalisation"), and the flattened k x D vector is L2-normalised again.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PATCH = 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics, as DINOv2 was trained
STD = np.array([0.229, 0.224, 0.225], np.float32)


def l2n(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


class OnnxBackbone:
    """Runs a (cut) DINOv2 ONNX graph and returns the patch tokens only."""

    def __init__(self, path: Path, provider: str = "CUDAExecutionProvider"):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA and cuDNN from the nvidia-* wheels in the environment
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), opts, providers=[provider])
        if self.sess.get_providers()[0] != provider:
            raise RuntimeError(f"{provider} not available; got {self.sess.get_providers()}")
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        self.prefix_tokens: int | None = None  # CLS (+ register tokens), found on the first call

    def __call__(self, images_rgb: np.ndarray) -> np.ndarray:
        """(B, H, W, 3) uint8 RGB, H and W multiples of 14 -> (B, H/14 * W/14, D) float32, row-major."""
        b, h, w, _ = images_rgb.shape
        x = ((images_rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2)
        y = self.sess.run(None, {self.input_name: np.ascontiguousarray(x, dtype=self.input_dtype)})[0]
        n_patches = (h // PATCH) * (w // PATCH)
        prefix = y.shape[1] - n_patches
        if self.prefix_tokens is None:
            self.prefix_tokens = prefix
        if prefix != self.prefix_tokens or prefix < 1:
            raise RuntimeError(f"unexpected token count {y.shape[1]} for {n_patches} patches")
        out = y[:, prefix:].astype(np.float32)
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite features (fp16 overflow?)")
        return out


def patch_mask(pixel_mask: np.ndarray, patch: int = PATCH) -> np.ndarray:
    """Per-patch validity, row-major: a patch counts only if all of its pixels are real image."""
    h, w = pixel_mask.shape
    m = pixel_mask[: h // patch * patch, : w // patch * patch]
    return m.reshape(h // patch, patch, w // patch, patch).all(axis=(1, 3)).reshape(-1)


def fit_vocabulary(x: np.ndarray, k: int, seed: int = 0, iters: int = 100) -> np.ndarray:
    """Spherical k-means (cosine) with k-means++ seeding. Returns (k, D) unit-norm centres."""
    rng = np.random.default_rng(seed)
    x = l2n(x.astype(np.float32))
    centres = [x[rng.integers(len(x))]]
    best = x @ centres[0]
    for _ in range(1, k):  # k-means++ on cosine distance
        d = np.clip(1.0 - best, 0, None) ** 2
        centres.append(x[rng.choice(len(x), p=d / d.sum())])
        best = np.maximum(best, x @ centres[-1])
    c = np.stack(centres)
    assign = None
    for _ in range(iters):
        sim = x @ c.T
        new = sim.argmax(1)
        if assign is not None and np.array_equal(new, assign):
            break
        assign = new
        for j in range(k):
            members = assign == j
            if members.any():
                c[j] = x[members].sum(0)
            else:  # empty cluster: restart it at the worst-fitting point
                c[j] = x[np.argmin(sim.max(1))]
        c = l2n(c)
    return c


def vlad(features: np.ndarray, centres: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """(P, D) patch features -> (k * D,) unit-norm VLAD vector."""
    f = l2n(features if valid is None else features[valid])
    k = len(centres)
    onehot = np.zeros((len(f), k), np.float32)
    onehot[np.arange(len(f)), (f @ centres.T).argmax(1)] = 1.0
    v = onehot.T @ f - onehot.sum(0)[:, None] * centres  # sum of residuals per cluster
    return l2n(l2n(v).reshape(-1))


def gem(features: np.ndarray, valid: np.ndarray | None = None, p: float = 3.0) -> np.ndarray:
    """Generalised-mean pooling, sign-preserving (the value features can be negative). Unit norm."""
    f = features if valid is None else features[valid]
    m = np.mean(np.sign(f) * np.abs(f) ** p, axis=0)
    return l2n(np.sign(m) * np.abs(m) ** (1.0 / p))
