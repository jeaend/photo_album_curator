from __future__ import annotations

import math
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass


def _parse_iso(dt: str | None) -> datetime | None:
    if not dt:
        return None
    try:
        if len(dt) == 10:
            return datetime.fromisoformat(dt + "T00:00:00")
        return datetime.fromisoformat(dt.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def compute_sharpness(image_path: str) -> float:
    """Laplacian variance on grayscale image. Higher = sharper."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        arr = np.array(im)
    # Downscale very large images for speed while preserving blur signal.
    h, w = arr.shape[:2]
    max_dim = 1024
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(arr, cv2.CV_64F)
    return float(lap.var())


def compute_exposure_score(image_path: str) -> float:
    """Score 0-1. Penalizes clipped shadows/highlights and extreme under/over exposure."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        arr = np.array(im)
    if arr.size == 0:
        return 0.0
    hist = cv2.calcHist([arr], [0], None, [256], [0, 256]).flatten()
    total = hist.sum()
    if total <= 0:
        return 0.0
    hist = hist / total
    shadows = float(hist[:15].sum())
    highlights = float(hist[240:].sum())
    mid = float(hist[60:200].sum())
    mean_brightness = float(arr.mean()) / 255.0
    # Ideal mean around 0.45-0.6; penalize extremes.
    brightness_penalty = abs(mean_brightness - 0.52) * 1.2
    clip_penalty = shadows * 1.5 + highlights * 1.8
    score = mid + (1.0 - brightness_penalty) - clip_penalty
    return float(max(0.0, min(1.0, score)))


def compute_quality_score(sharpness: float | None, exposure: float | None, width: int | None, height: int | None, is_blurry: bool) -> float:
    """Composite score 0-100."""
    # Sharpness: map typical range [20, 500+] to 0-1 with soft cap.
    s = 0.0 if sharpness is None else min(1.0, math.log1p(max(0.0, sharpness)) / math.log1p(500.0))
    e = 0.5 if exposure is None else max(0.0, min(1.0, exposure))
    res = 0.0
    if width and height:
        long_edge = max(width, height)
        res = min(1.0, long_edge / 4000.0)  # 4k long edge -> full credit
        if long_edge < 1200:
            res *= 0.35
    blur_penalty = 0.35 if is_blurry else 0.0
    score = (0.55 * s + 0.30 * e + 0.15 * res - blur_penalty) * 100.0
    return float(max(0.0, min(100.0, round(score, 2))))


class ClipEmbedder:
    """Lazy-loaded OpenCLIP embedder."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        self.model_name = model_name
        self.pretrained = pretrained
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import open_clip  # type: ignore
        import torch  # type: ignore

        self._device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(self.model_name, pretrained=self.pretrained)
        model.eval()
        model = model.to(self._device)
        self._model = model
        self._preprocess = preprocess
        self._torch = torch

    def embed_image(self, image_path: str) -> np.ndarray:
        self._ensure_loaded()
        assert self._model is not None
        with Image.open(image_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            tensor = self._preprocess(im).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            feat = self._model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0).detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def to_blob(vec: np.ndarray) -> bytes:
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def from_blob(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or a.size == 0 or b.size == 0:
        return -1.0
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return -1.0
    return float(np.dot(a, b) / denom)


def assign_clusters(
    photos: list[dict[str, Any]],
    *,
    similarity_threshold: float = 0.88,
    time_window_seconds: int = 120,
) -> list[dict[str, Any]]:
    """
    Assign cluster_id to photos based on CLIP embedding similarity + time proximity.
    Photos must have keys: uuid, taken_at, embedding (np.ndarray or None).
    Mutates and returns the list.
    """
    # Sort by time for deterministic clustering.
    def sort_key(p: dict[str, Any]):
        return (_parse_iso(p.get("taken_at")) or datetime.min, p.get("uuid") or "")

    photos_sorted = sorted(photos, key=sort_key)
    clusters: list[dict[str, Any]] = []  # {id, members:[photo], rep_embedding, rep_time}

    for photo in photos_sorted:
        emb = photo.get("embedding")
        ts = _parse_iso(photo.get("taken_at"))
        assigned = False
        if emb is not None and ts is not None:
            for cluster in clusters:
                rep_emb = cluster.get("rep_embedding")
                rep_time = cluster.get("rep_time")
                if rep_emb is None or rep_time is None:
                    continue
                dt = abs((ts - rep_time).total_seconds())
                if dt > time_window_seconds:
                    continue
                sim = cosine_similarity(emb, rep_emb)
                if sim >= similarity_threshold:
                    cluster["members"].append(photo)
                    photo["cluster_id"] = cluster["id"]
                    # Keep representative as the higher-quality one later; for now keep earliest.
                    assigned = True
                    break
        if not assigned:
            cid = f"stk_{uuid.uuid4().hex[:10]}"
            photo["cluster_id"] = cid
            clusters.append({
                "id": cid,
                "members": [photo],
                "rep_embedding": emb,
                "rep_time": ts,
            })

    # Mark winners per cluster (highest quality_score, fallback to sharpness).
    for cluster in clusters:
        members = cluster["members"]
        if not members:
            continue
        winner = max(members, key=lambda p: (p.get("quality_score") or 0.0, p.get("sharpness") or 0.0))
        for m in members:
            m["is_stack_winner"] = 1 if m.get("uuid") == winner.get("uuid") else 0
        cluster["winner_uuid"] = winner.get("uuid")

    # Return in original order but with cluster annotations.
    by_uuid = {p["uuid"]: p for p in photos_sorted}
    for p in photos:
        if p.get("uuid") in by_uuid:
            p.update({k: by_uuid[p["uuid"]].get(k) for k in ("cluster_id", "is_stack_winner")})
    return photos


def analyze_photo_file(image_path: str, *, blur_threshold: float = 80.0) -> dict[str, Any]:
    """Compute sharpness/exposure/quality for a local image file."""
    sharpness = compute_sharpness(image_path)
    exposure = compute_exposure_score(image_path)
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        width, height = im.size
    is_blurry = sharpness < blur_threshold
    quality = compute_quality_score(sharpness, exposure, width, height, is_blurry)
    orientation = "square"
    if width and height:
        ratio = width / height
        if ratio < 0.95:
            orientation = "portrait"
        elif ratio > 1.05:
            orientation = "landscape"
    return {
        "sharpness": round(sharpness, 3),
        "exposure_score": round(exposure, 4),
        "quality_score": quality,
        "is_blurry": is_blurry,
        "width": width,
        "height": height,
        "orientation": orientation,
    }
