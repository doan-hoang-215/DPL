"""
Standalone Hybrid CXR detector for VinDr-CXR style data.

Pipeline:
  0. DICOM/PNG preprocessing, WBF label fusion, 70/20/10 multilabel split.
  1. ResNet-BS bone suppression with low-frequency residual injection.
  2. DenseNet121 pretrained backbone, CXR checkpoint hook if supplied.
  3. HybridGNet/CheXmask lung-heart ROI prior, ROI-guided attention, Global Context.
  4. 3-cell BiFPN with DCN/MSPLC/FAHG refinement.
  5. Anchor-free decoupled detection head with QFL/IoU/DFL/centerness losses.

This file intentionally imports no local project Python modules.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import DenseNet121_Weights, densenet121
from torchvision.ops import DeformConv2d, batched_nms
from torchvision.ops import nms
try:
    from ans_module import ANS, GPA, register_ultralytics_custom_layers
except ImportError:
    class ANS(nn.Module):
        """Adaptive Noise Suppression: lightweight SE-style channel attention."""

        def __init__(self, reduction: int = 16):
            super().__init__()
            self.reduction = int(reduction)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = None

        def _build(self, channels: int, device: torch.device, dtype: torch.dtype) -> None:
            hidden = max(channels // max(self.reduction, 1), 8)
            self.fc = nn.Sequential(
                nn.Conv2d(channels, hidden, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, channels, 1),
                nn.Sigmoid(),
            ).to(device=device, dtype=dtype)

        def forward(self, x: Tensor) -> Tensor:
            if self.fc is None:
                self._build(int(x.shape[1]), x.device, x.dtype)
            return x * self.fc(self.pool(x))

    class GPA(nn.Module):
        """Global Perception Aggregation with bounded-token self-attention."""

        def __init__(self, num_heads: int = 4, max_tokens: int = 1024):
            super().__init__()
            self.num_heads = int(num_heads)
            self.max_tokens = int(max_tokens)
            self.norm = None
            self.attn = None
            self.proj = None

        def _build(self, channels: int, device: torch.device, dtype: torch.dtype) -> None:
            heads = max(1, min(self.num_heads, channels))
            while channels % heads != 0 and heads > 1:
                heads -= 1
            self.norm = nn.GroupNorm(1, channels).to(device=device, dtype=dtype)
            self.attn = nn.MultiheadAttention(channels, heads, batch_first=True).to(device=device, dtype=dtype)
            self.proj = nn.Conv2d(channels, channels, 1).to(device=device, dtype=dtype)

        def forward(self, x: Tensor) -> Tensor:
            if self.norm is None or self.attn is None or self.proj is None:
                self._build(int(x.shape[1]), x.device, x.dtype)
            b, c, h, w = x.shape
            z = self.norm(x)
            pooled_hw = None
            if h * w > self.max_tokens:
                side = max(1, int(self.max_tokens ** 0.5))
                pooled_hw = (h, w)
                z = F.adaptive_avg_pool2d(z, (side, side))
            zh, zw = z.shape[-2:]
            seq = z.flatten(2).transpose(1, 2)
            attn_out, _ = self.attn(seq, seq, seq)
            attn_out = attn_out.transpose(1, 2).reshape(b, c, zh, zw)
            if pooled_hw is not None:
                attn_out = F.interpolate(attn_out, size=pooled_hw, mode="bilinear", align_corners=False)
            return x + self.proj(attn_out)

    def register_ultralytics_custom_layers() -> None:
        import ultralytics.nn.tasks as tasks

        tasks.ANS = ANS
        tasks.GPA = GPA

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / ("data_jpg" if (PROJECT_ROOT / "data_jpg").exists() else "data")
NUM_CLASSES = 14
NO_FINDING_CLASS_ID = 14
CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis",
]
RARE_CLASSES = {1, 5, 6, 12, 13}
SMALL_CLASSES = {2, 8, 11, 12}
DIFFUSE_CLASSES = {0, 3, 4, 5, 6, 7, 10, 11, 13}
LABEL_MODE_IOU_BY_CLASS = {
    "default": 0.50,
    "small": 0.35,
    "rare": 0.40,
    "diffuse": 0.55,
    0: 0.55,
    3: 0.55,
    7: 0.55,
    10: 0.55,
    2: 0.35,
    8: 0.35,
    11: 0.40,
    12: 0.35,
}
EXPERT_SMALL_CLASSES = {1, 2, 8, 11, 12}
EXPERT_REGIONAL_CLASSES = {4, 5, 6, 7, 10, 11, 13, 12}
EXPERT_LARGE_CLASSES = {0, 3}
DEFAULT_BONE_REPO = PROJECT_ROOT / "runs" / "pretrained_external" / "CXR-bone-suppression"
ROOT_BONE_CKPT = PROJECT_ROOT / "trained_network_nonEqualised.tar"
RUNS_BONE_CKPT = DEFAULT_BONE_REPO / "trained_network_nonEqualised.tar"
DEFAULT_BONE_CKPT = ROOT_BONE_CKPT if ROOT_BONE_CKPT.exists() else RUNS_BONE_CKPT
DEFAULT_PREPARED_ROOT = PROJECT_ROOT / "runs" / "Hybrid_model_CXR_prepared"
DEFAULT_CHEXMASK_CSV = PROJECT_ROOT / "runs" / "pretrained_external" / "CheXmask" / "CheXmask.csv"
ROOT_CHEXMASK_CKPT = PROJECT_ROOT / "hybridgnet_v2_kl_skip.pt"
RUNS_CHEXMASK_CKPT = PROJECT_ROOT / "runs" / "pretrained_external" / "CheXmask-U" / "hybridgnet_v2_kl_skip.pt"
DEFAULT_CHEXMASK_CKPT = ROOT_CHEXMASK_CKPT if ROOT_CHEXMASK_CKPT.exists() else RUNS_CHEXMASK_CKPT
DEFAULT_EXTERNAL_PRETRAIN_DIR = PROJECT_ROOT / "runs" / "pretrained_external" / "detectors"
DEFAULT_YOLOV10L_CKPT = DEFAULT_EXTERNAL_PRETRAIN_DIR / "yolov10l.pt"
ROOT_YOLO11L_CKPT = PROJECT_ROOT / "yolo11l.pt"
RUNS_YOLO11L_CKPT = DEFAULT_EXTERNAL_PRETRAIN_DIR / "yolo11l.pt"
DEFAULT_YOLO11L_CKPT = ROOT_YOLO11L_CKPT if ROOT_YOLO11L_CKPT.exists() else RUNS_YOLO11L_CKPT
DEFAULT_RTDETRL_CKPT = DEFAULT_EXTERNAL_PRETRAIN_DIR / "rtdetr-l.pt"
DEFAULT_DEFORMABLE_DETR_DIR = DEFAULT_EXTERNAL_PRETRAIN_DIR / "deformable-detr"
DEFAULT_EXTERNAL_OUTPUT_DIR = PROJECT_ROOT / "runs" / "external_detectors"
DEFAULT_YOLOV10L_FINETUNED = DEFAULT_EXTERNAL_OUTPUT_DIR / "yolov10l_vindr" / "weights" / "best.pt"
DEFAULT_YOLOV10L_P2_FINETUNED = DEFAULT_EXTERNAL_OUTPUT_DIR / "yolov10l_p2_small_expert" / "weights" / "best.pt"
DEFAULT_YOLO11L_FINETUNED = DEFAULT_EXTERNAL_OUTPUT_DIR / "yolo11l_vindr" / "weights" / "best.pt"
DEFAULT_RTDETRL_FINETUNED = DEFAULT_EXTERNAL_OUTPUT_DIR / "rtdetr_l_vindr" / "weights" / "best.pt"
DEFAULT_DEFORMABLE_DETR_FINETUNED = DEFAULT_EXTERNAL_OUTPUT_DIR / "deformable_detr_vindr" / "best"
DEFAULT_FASTER_RCNN_FINETUNED = DEFAULT_EXTERNAL_OUTPUT_DIR / "fasterrcnn_fpn_vindr" / "best.pt"
DEFAULT_ENSEMBLE_CALIBRATION = PROJECT_ROOT / "runs" / "Hybrid_model_CXR_ensemble" / "ensemble_eval" / "calibration_defaults.json"
FREEZE_BACKBONE_EPOCHS = 3
LOG_EVERY_N_EPOCHS = 5
REGRESS_RANGES = [(0.0, 64.0), (64.0, 128.0), (128.0, float("inf"))]
NMS_IOU_BY_CLASS = {cls: 0.35 for cls in SMALL_CLASSES}
MAX_DET_BY_CLASS = {2: 8, 8: 10, 11: 8, 12: 5}
DEFAULT_SCORE_THRESH_BY_CLASS = {0: 0.10, 7: 0.10, 8: 0.08, 11: 0.10, 13: 0.10}
COPY_PASTE_PROB = 0.30
COPY_PASTE_MAX_LESIONS = 3
TRAIN_SCALE_CHOICES = (768, 896, 1024)
MULTISCALE_TRAIN_PROB = 0.30
SNAPSHOT_TOP_K = 3


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def resolve_device(requested: str, require_cuda: bool) -> torch.device:
    if requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif requested == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA was required but this Python environment cannot see a GPU.")
    return device


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def safe_print(*values, **kwargs) -> None:
    try:
        print(*values, **kwargs)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        safe_values = [
            str(value).encode(encoding, errors="replace").decode(encoding)
            for value in values
        ]
        print(*safe_values, **kwargs)


def report_load_state(module: nn.Module, state: Dict[str, Tensor], source: str, min_loaded_ratio: float = 0.50) -> None:
    model_state = module.state_dict()
    compatible = {
        key: value for key, value in state.items()
        if key in model_state and hasattr(value, "shape") and tuple(model_state[key].shape) == tuple(value.shape)
    }
    missing, unexpected = module.load_state_dict(compatible, strict=False)
    loaded = len(compatible)
    total = max(len(model_state), 1)
    ratio = loaded / total
    print(f"[Checkpoint] {source}")
    print(f"  Loaded:     {loaded}/{total} keys ({100.0 * ratio:.1f}%)")
    if missing:
        print(f"  Missing:    {len(missing)} keys - {missing[:5]}{'...' if len(missing) > 5 else ''}")
    extra = sorted(set(state) - set(compatible))
    if unexpected or extra:
        preview = list(unexpected)[:5] if unexpected else extra[:5]
        print(f"  Unexpected: {len(unexpected) + len(extra)} keys - {preview}{'...' if len(unexpected) + len(extra) > 5 else ''}")
    if ratio < min_loaded_ratio:
        raise RuntimeError(f"Checkpoint mismatch: only loaded {ratio:.1%} of {source}")


def resolve_checkpoint_path(path: Path) -> Path:
    """Accept either a direct checkpoint file or a folder containing exactly one.

    Handles the case where the checkpoint was placed as a directory (e.g. an
    extracted archive) instead of a single .pt/.pth/.tar file.
    """
    if path.is_file():
        return path
    if path.is_dir():
        candidates = sorted(path.glob("*.tar")) + sorted(path.glob("*.pt")) + sorted(path.glob("*.pth"))
        if len(candidates) == 1:
            print(f"[Checkpoint] {path} is a folder, using {candidates[0].name} found inside it")
            return candidates[0]
        if len(candidates) > 1:
            print(f"[Checkpoint] {path} is a folder with multiple checkpoints, using the first: {candidates[0].name}")
            return candidates[0]
    return path


def find_image(root: Path, image_id: str) -> Path:
    for folder in (root, root / "train", root / "train_jpg"):
        for ext in (".png", ".jpg", ".jpeg", ".dicom", ".dcm"):
            path = folder / f"{image_id}{ext}"
            if path.exists():
                return path
    raise FileNotFoundError(f"missing image for {image_id}")


def dicom_window(arr: np.ndarray, center: float = 40.0, width: float = 400.0) -> np.ndarray:
    lo, hi = center - width / 2.0, center + width / 2.0
    return ((np.clip(arr, lo, hi) - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def first_dicom_value(value, default: float) -> float:
    try:
        return float(np.asarray(value).reshape(-1)[0])
    except Exception:
        return float(default)


def read_cxr(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"corrupt image: {path}")
        return image.astype(np.float32) / 255.0
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError("Install pydicom to read DICOM input, or use data_jpg.") from exc
    ds = pydicom.dcmread(str(path), force=True)
    if not any(hasattr(ds, key) for key in ("PixelData", "FloatPixelData", "DoubleFloatPixelData")):
        raise ValueError(f"DICOM has no pixel data: {path}")
    try:
        from pydicom.pixel_data_handlers.util import apply_modality_lut
        pixel = ds.pixel_array.astype(np.float32)
        arr = apply_modality_lut(pixel, ds).astype(np.float32)
    except Exception as exc:
        try:
            arr = ds.pixel_array.astype(np.float32)
        except Exception as raw_exc:
            raise ValueError(f"failed to decode DICOM pixel data: {path} ({raw_exc})") from exc
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
        center = first_dicom_value(ds.WindowCenter, 40.0)
        width = max(first_dicom_value(ds.WindowWidth, 400.0), 1.0)
        return dicom_window(arr, center, width)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    return ((np.clip(arr, lo, hi) - lo) / max(float(hi - lo), 1e-6)).astype(np.float32)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    image8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image8).astype(np.float32) / 255.0


def letterbox(image: np.ndarray, size: int) -> Tuple[np.ndarray, Dict[str, float]]:
    h, w = image.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = np.zeros((size, size), dtype=np.float32)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, {"scale": scale, "left": left, "top": top, "orig_w": w, "orig_h": h}


def letterbox_meta_from_shape(h: int, w: int, size: int) -> Dict[str, float]:
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
    left, top = (size - nw) // 2, (size - nh) // 2
    return {"scale": scale, "left": left, "top": top, "orig_w": w, "orig_h": h}


def apply_letterbox_to_mask(mask: np.ndarray, meta: Dict[str, float], size: int) -> np.ndarray:
    if mask.ndim == 3:
        channels = [
            apply_letterbox_to_mask(mask[..., channel], meta, size)
            for channel in range(mask.shape[-1])
        ]
        return np.stack(channels, axis=-1).astype(np.float32)
    orig_w, orig_h = int(meta.get("orig_w", mask.shape[1])), int(meta.get("orig_h", mask.shape[0]))
    if mask.shape[:2] != (orig_h, orig_w):
        mask = cv2.resize(mask.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    h, w = mask.shape[:2]
    nw = max(int(round(w * meta["scale"])), 1)
    nh = max(int(round(h * meta["scale"])), 1)
    resized = cv2.resize(mask.astype(np.float32), (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((size, size), dtype=np.float32)
    top, left = int(meta["top"]), int(meta["left"])
    canvas[top:top + nh, left:left + nw] = resized[: min(nh, size - top), : min(nw, size - left)]
    return canvas


def to_anatomy_mask(mask: np.ndarray) -> np.ndarray:
    """Return HxWx3 mask: left-lung, right-lung, heart.

    Existing prepared masks are single-channel lung/heart unions; those are
    replicated to stay backward-compatible while letting CheXmask CSV carry
    organ-specific channels when available.
    """
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim == 2:
        return np.repeat(mask[..., None], 3, axis=2).astype(np.float32)
    if mask.ndim == 3 and mask.shape[-1] == 3:
        return mask.astype(np.float32)
    if mask.ndim == 3 and mask.shape[0] == 3:
        return np.transpose(mask, (1, 2, 0)).astype(np.float32)
    merged = mask.max(axis=-1) if mask.ndim == 3 else mask
    return np.repeat(merged[..., None], 3, axis=2).astype(np.float32)


def mask_to_tensor(mask: np.ndarray) -> Tensor:
    mask = to_anatomy_mask(mask)
    return torch.from_numpy(np.transpose(mask, (2, 0, 1))).float()


def transform_boxes(boxes: np.ndarray, meta: Dict[str, float], size: int, min_size: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    if boxes.size == 0:
        return boxes.reshape(0, 4).astype(np.float32), np.zeros((0,), dtype=bool)
    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] = out[:, [0, 2]] * meta["scale"] + meta["left"]
    out[:, [1, 3]] = out[:, [1, 3]] * meta["scale"] + meta["top"]
    out = np.clip(out, 0.0, float(size))
    valid = (out[:, 2] - out[:, 0] > min_size) & (out[:, 3] - out[:, 1] > min_size)
    return (out[valid] / float(size)).astype(np.float32), valid


def image_labels(group: pd.DataFrame) -> set[int]:
    labels = {int(v) for v in group.class_id if int(v) != NO_FINDING_CLASS_ID}
    return labels or {NO_FINDING_CLASS_ID}


def split_group_column(df: pd.DataFrame) -> str:
    for column in ("patient_id", "PatientID", "patient", "study_id", "StudyInstanceUID"):
        if column in df.columns:
            return column
    return "image_id"


def binary_stratified_split(df: pd.DataFrame, holdout_fraction: float, seed: int) -> Dict[str, List[str]]:
    split_col = split_group_column(df)
    image_groups = {str(image_id): group for image_id, group in df.groupby("image_id")}
    unit_to_images: Dict[str, List[str]] = defaultdict(list)
    for image_id, group in image_groups.items():
        unit = str(group[split_col].iloc[0]) if split_col in group.columns else image_id
        unit_to_images[unit].append(image_id)
    labels = {
        unit: set().union(*(image_labels(image_groups[image_id]) for image_id in image_ids))
        for unit, image_ids in unit_to_images.items()
    }
    class_totals = defaultdict(int)
    for values in labels.values():
        for cls in values:
            class_totals[cls] += 1
    holdout_need = {cls: count * holdout_fraction for cls, count in class_totals.items()}
    remaining = class_totals.copy()
    ids = list(unit_to_images)
    rng = random.Random(seed)
    rng.shuffle(ids)
    ids.sort(key=lambda image_id: min(class_totals[cls] for cls in labels[image_id]))
    target_holdout = int(round(len(ids) * holdout_fraction))
    train_ids, holdout_ids = [], []
    for position, image_id in enumerate(ids):
        slots_left = len(ids) - position
        holdout_slots = target_holdout - len(holdout_ids)
        if holdout_slots <= 0:
            choose_holdout = False
        elif holdout_slots >= slots_left:
            choose_holdout = True
        else:
            pressures = [max(holdout_need.get(cls, 0.0), 0.0) / max(remaining.get(cls, 1), 1) for cls in labels[image_id]]
            choose_holdout = rng.random() < max(pressures + [holdout_slots / slots_left])
        (holdout_ids if choose_holdout else train_ids).append(image_id)
        for cls in labels[image_id]:
            remaining[cls] -= 1
            if choose_holdout:
                holdout_need[cls] -= 1.0
    train_images = sorted(image_id for unit in train_ids for image_id in unit_to_images[unit])
    holdout_images = sorted(image_id for unit in holdout_ids for image_id in unit_to_images[unit])
    return {"train": train_images, "holdout": holdout_images}


def stratified_split(df: pd.DataFrame, val_fraction: float, test_fraction: float, seed: int) -> Dict[str, List[str]]:
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be positive and sum to < 1")
    first = binary_stratified_split(df, test_fraction, seed)
    remain = df[df.image_id.astype(str).isin(first["train"])]
    second = binary_stratified_split(remain, val_fraction / (1.0 - test_fraction), seed + 1)
    return {"train": second["train"], "val": second["holdout"], "test": first["holdout"]}


def label_fusion_iou(cls: int, default: float) -> float:
    cls = int(cls)
    if cls in LABEL_MODE_IOU_BY_CLASS:
        return float(LABEL_MODE_IOU_BY_CLASS[cls])
    if cls in SMALL_CLASSES:
        return float(LABEL_MODE_IOU_BY_CLASS.get("small", default))
    if cls in RARE_CLASSES:
        return float(LABEL_MODE_IOU_BY_CLASS.get("rare", default))
    if cls in DIFFUSE_CLASSES:
        return float(LABEL_MODE_IOU_BY_CLASS.get("diffuse", default))
    return float(LABEL_MODE_IOU_BY_CLASS.get("default", default))


def fuse_one_class_wbf(rows: pd.DataFrame, iou_thr: float) -> List[Dict]:
    boxes = rows[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32)
    if len(boxes) == 0:
        return []
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    order = np.argsort(areas)[::-1].tolist()
    clusters: List[List[int]] = []
    for idx in order:
        placed = False
        for cluster in clusters:
            fused = boxes[cluster].mean(axis=0, keepdims=True)
            if float(box_iou_np(boxes[idx:idx + 1], fused)[0, 0]) >= iou_thr:
                cluster.append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])
    fused_rows = []
    extra_columns = [c for c in rows.columns if c not in {"class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support"}]
    for cluster in clusters:
        fused_box = boxes[cluster].mean(axis=0)
        first = rows.iloc[int(cluster[0])]
        fused_rows.append({
            **{col: first[col] for col in extra_columns},
            "image_id": first.image_id,
            "class_name": first.class_name,
            "class_id": int(first.class_id),
            "rad_id": "WBF",
            "x_min": float(fused_box[0]),
            "y_min": float(fused_box[1]),
            "x_max": float(fused_box[2]),
            "y_max": float(fused_box[3]),
            "support": len(cluster),
        })
    return fused_rows


def estimate_radiologist_reliability(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Estimate per-radiologist/class reliability from pairwise same-class IoU.

    This is a lightweight BDC-inspired prior: keep WBF geometry, but replace
    equal annotator votes with data-driven reliability weights inferred from
    agreement with other radiologists. Full BDC is a probabilistic EM model;
    this conservative version is safe to combine with the existing WBF path.
    """
    reliability: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    abnormal = df[df.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    if "rad_id" not in abnormal.columns:
        return {}
    for (_, cls), group in abnormal.groupby(["image_id", "class_id"], sort=False):
        by_rad = {
            str(rad_id): rows[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32)
            for rad_id, rows in group.groupby("rad_id")
        }
        if len(by_rad) < 2:
            continue
        for rad_id, boxes in by_rad.items():
            peers = [peer_boxes for peer_id, peer_boxes in by_rad.items() if peer_id != rad_id]
            if not peers:
                continue
            peer_boxes = np.concatenate(peers, axis=0)
            ious = box_iou_np(boxes, peer_boxes)
            if ious.size:
                reliability[str(int(cls))][rad_id].append(float(ious.max(axis=1).mean()))
    out: Dict[str, Dict[str, float]] = {}
    for cls, rad_scores in reliability.items():
        out[cls] = {}
        for rad_id, scores in rad_scores.items():
            # Keep a non-zero floor so single-disagreement labels are not
            # erased; VinDr has valid single-rater subtle findings.
            out[cls][rad_id] = float(np.clip(np.mean(scores), 0.25, 1.0))
    return out


def fuse_one_class_bdc_wbf(rows: pd.DataFrame, iou_thr: float, reliability: Dict[str, Dict[str, float]]) -> List[Dict]:
    boxes = rows[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32)
    if len(boxes) == 0:
        return []
    cls = str(int(rows.class_id.iloc[0]))
    rad_ids = rows.rad_id.astype(str).tolist() if "rad_id" in rows.columns else ["unknown"] * len(rows)
    weights = np.asarray([reliability.get(cls, {}).get(rad_id, 0.5) for rad_id in rad_ids], dtype=np.float32)
    weights = np.clip(weights, 0.25, 1.0)
    order = np.argsort(weights)[::-1].tolist()
    clusters: List[List[int]] = []
    for idx in order:
        placed = False
        for cluster in clusters:
            fused = np.average(boxes[cluster], axis=0, weights=weights[cluster])[None]
            if float(box_iou_np(boxes[idx:idx + 1], fused)[0, 0]) >= iou_thr:
                cluster.append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])
    fused_rows = []
    extra_columns = [c for c in rows.columns if c not in {"class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support", "bdc_weight"}]
    for cluster in clusters:
        cluster_weights = weights[cluster]
        fused_box = np.average(boxes[cluster], axis=0, weights=cluster_weights)
        first = rows.iloc[int(cluster[0])]
        fused_rows.append({
            **{col: first[col] for col in extra_columns},
            "image_id": first.image_id,
            "class_name": first.class_name,
            "class_id": int(first.class_id),
            "rad_id": "BDC_WBF",
            "x_min": float(fused_box[0]),
            "y_min": float(fused_box[1]),
            "x_max": float(fused_box[2]),
            "y_max": float(fused_box[3]),
            "support": len(cluster),
            "bdc_weight": float(cluster_weights.mean()),
        })
    return fused_rows


def weighted_boxes_fusion_annotations(df: pd.DataFrame, iou_thr: float = 0.5) -> pd.DataFrame:
    """Fuse VinDr 3-rater boxes into one training target per image.

    Single-rater findings are intentionally kept as their own clusters. No
    finding images stay empty for detection, represented by one class-14 row.
    """
    output = []
    extra_columns = [c for c in df.columns if c not in {"class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support"}]
    for image_id, group in df.groupby("image_id", sort=False):
        abnormal = group[group.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
        if len(abnormal) == 0:
            first = group.iloc[0]
            output.append({
                **{col: first[col] for col in extra_columns},
                "image_id": image_id,
                "class_name": "No finding",
                "class_id": NO_FINDING_CLASS_ID,
                "rad_id": "WBF",
                "x_min": np.nan,
                "y_min": np.nan,
                "x_max": np.nan,
                "y_max": np.nan,
                "support": 0,
            })
            continue
        for _, class_rows in abnormal.groupby("class_id", sort=False):
            cls = int(class_rows.class_id.iloc[0])
            output.extend(fuse_one_class_wbf(class_rows, label_fusion_iou(cls, iou_thr)))
    columns = extra_columns + ["class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support"]
    return pd.DataFrame(output, columns=columns)


def bdc_weighted_boxes_fusion_annotations(df: pd.DataFrame, iou_thr: float = 0.5) -> pd.DataFrame:
    """WBF + BDC-inspired annotator reliability weighting for VinDr labels."""
    reliability = estimate_radiologist_reliability(df)
    output = []
    extra_columns = [c for c in df.columns if c not in {"class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support", "bdc_weight"}]
    for image_id, group in df.groupby("image_id", sort=False):
        abnormal = group[group.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
        if len(abnormal) == 0:
            first = group.iloc[0]
            output.append({
                **{col: first[col] for col in extra_columns},
                "image_id": image_id,
                "class_name": "No finding",
                "class_id": NO_FINDING_CLASS_ID,
                "rad_id": "BDC_WBF",
                "x_min": np.nan,
                "y_min": np.nan,
                "x_max": np.nan,
                "y_max": np.nan,
                "support": 0,
                "bdc_weight": 0.0,
            })
            continue
        for _, class_rows in abnormal.groupby("class_id", sort=False):
            cls = int(class_rows.class_id.iloc[0])
            output.extend(fuse_one_class_bdc_wbf(class_rows, label_fusion_iou(cls, iou_thr), reliability))
    columns = extra_columns + ["class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support", "bdc_weight"]
    return pd.DataFrame(output, columns=columns)


def repeated_label_annotations(df: pd.DataFrame) -> pd.DataFrame:
    """Keep each radiologist box as a training instance; collapse negative images to one empty row."""
    output = []
    for image_id, group in df.groupby("image_id", sort=False):
        abnormal = group[group.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"]).copy()
        if len(abnormal):
            abnormal["support"] = 1
            output.extend(abnormal.to_dict("records"))
        else:
            first = group.iloc[0]
            output.append({
                **{col: first[col] for col in group.columns if col not in {"class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support"}},
                "image_id": image_id,
                "class_name": "No finding",
                "class_id": NO_FINDING_CLASS_ID,
                "rad_id": "repeated",
                "x_min": np.nan,
                "y_min": np.nan,
                "x_max": np.nan,
                "y_max": np.nan,
                "support": 0,
            })
    base_columns = [c for c in df.columns if c not in {"support"}]
    columns = base_columns + ["support"]
    return pd.DataFrame(output).reindex(columns=columns)


def hybrid_label_annotations(df: pd.DataFrame, wbf_iou: float) -> pd.DataFrame:
    """Common/diffuse classes use BDC-WBF; small/rare classes keep each rater box."""
    small_rare = SMALL_CLASSES | RARE_CLASSES
    abnormal_all = df[df.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    common_mask = ~abnormal_all.class_id.isin(small_rare)
    no_finding_rows_raw = df[df.class_id == NO_FINDING_CLASS_ID]
    df_common = pd.concat([no_finding_rows_raw, abnormal_all[common_mask]], ignore_index=True)
    df_small = abnormal_all[~common_mask]

    fused_common = bdc_weighted_boxes_fusion_annotations(df_common, wbf_iou)
    fused_common_abnormal = fused_common[fused_common.class_id != NO_FINDING_CLASS_ID].copy()
    if "bdc_weight" in fused_common_abnormal.columns:
        fused_common_abnormal = fused_common_abnormal.drop(columns=["bdc_weight"])

    repeated_input = pd.concat([no_finding_rows_raw, df_small], ignore_index=True)
    repeated_small = repeated_label_annotations(repeated_input)
    repeated_small_abnormal = repeated_small[repeated_small.class_id != NO_FINDING_CLASS_ID].copy()

    combined_abnormal = pd.concat([fused_common_abnormal, repeated_small_abnormal], ignore_index=True)

    images_with_findings = set(combined_abnormal.image_id.astype(str).unique())
    no_finding_output = []
    extra_columns = [c for c in df.columns if c not in {"class_name", "class_id", "rad_id", "x_min", "y_min", "x_max", "y_max", "support"}]
    for image_id, group in df.groupby("image_id", sort=False):
        if str(image_id) in images_with_findings:
            continue
        first = group.iloc[0]
        no_finding_output.append({
            **{col: first[col] for col in extra_columns},
            "image_id": image_id,
            "class_name": "No finding",
            "class_id": NO_FINDING_CLASS_ID,
            "rad_id": "hybrid",
            "x_min": np.nan,
            "y_min": np.nan,
            "x_max": np.nan,
            "y_max": np.nan,
            "support": 0,
        })
    result = pd.concat([combined_abnormal, pd.DataFrame(no_finding_output)], ignore_index=True)
    base_columns = [c for c in df.columns if c not in {"support"}]
    return result.reindex(columns=base_columns + ["support"])


def build_training_annotations(df: pd.DataFrame, mode: str, wbf_iou: float) -> pd.DataFrame:
    if mode == "wbf":
        return weighted_boxes_fusion_annotations(df, wbf_iou)
    if mode == "bdc_wbf":
        return bdc_weighted_boxes_fusion_annotations(df, wbf_iou)
    if mode == "repeated":
        return repeated_label_annotations(df)
    if mode == "hybrid":
        return hybrid_label_annotations(df, wbf_iou)
    raise ValueError(f"unknown label mode: {mode}")


def box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-7, None)


def box_iou_torch(a: Tensor, b: Tensor) -> Tensor:
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]).clamp_min(0) * (a[:, 3] - a[:, 1]).clamp_min(0)
    area_b = (b[:, 2] - b[:, 0]).clamp_min(0) * (b[:, 3] - b[:, 1]).clamp_min(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp_min(1e-7)


def generalized_iou_aligned(pred: Tensor, target: Tensor) -> Tensor:
    lt = torch.maximum(pred[:, :2], target[:, :2])
    rb = torch.minimum(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[:, 0] * wh[:, 1]
    area_p = (pred[:, 2] - pred[:, 0]).clamp_min(0) * (pred[:, 3] - pred[:, 1]).clamp_min(0)
    area_t = (target[:, 2] - target[:, 0]).clamp_min(0) * (target[:, 3] - target[:, 1]).clamp_min(0)
    union = (area_p + area_t - inter).clamp_min(1e-7)
    iou = inter / union
    c_lt = torch.minimum(pred[:, :2], target[:, :2])
    c_rb = torch.maximum(pred[:, 2:], target[:, 2:])
    c_wh = (c_rb - c_lt).clamp_min(0)
    c_area = (c_wh[:, 0] * c_wh[:, 1]).clamp_min(1e-7)
    return iou - (c_area - union) / c_area


def ciou_aligned(pred: Tensor, target: Tensor) -> Tensor:
    iou = box_iou_torch(pred, target).diag()
    pc = (pred[:, :2] + pred[:, 2:]) * 0.5
    tc = (target[:, :2] + target[:, 2:]) * 0.5
    c_lt = torch.minimum(pred[:, :2], target[:, :2])
    c_rb = torch.maximum(pred[:, 2:], target[:, 2:])
    c2 = ((c_rb - c_lt).pow(2).sum(-1)).clamp_min(1e-7)
    rho2 = (pc - tc).pow(2).sum(-1)
    pw, ph = (pred[:, 2] - pred[:, 0]).clamp_min(1e-6), (pred[:, 3] - pred[:, 1]).clamp_min(1e-6)
    tw, th = (target[:, 2] - target[:, 0]).clamp_min(1e-6), (target[:, 3] - target[:, 1]).clamp_min(1e-6)
    v = (4.0 / math.pi ** 2) * (torch.atan(tw / th) - torch.atan(pw / ph)).pow(2)
    alpha = v / (1.0 - iou + v).clamp_min(1e-7)
    return iou - rho2 / c2 - alpha.detach() * v


def wise_iou_v3_loss(
    pred: Tensor,
    target: Tensor,
    gamma: Tensor,
    running_mean: Optional[Tensor] = None,
    momentum: float = 0.01,
    alpha: float = 1.9,
    delta: float = 3.0,
) -> Tensor:
    """Wise-IoU v3 non-monotonic focusing over class-mixed CIoU/GIoU."""
    giou_loss = (1.0 - generalized_iou_aligned(pred, target)).clamp(0.0, 4.0)
    ciou_loss = (1.0 - ciou_aligned(pred, target)).clamp(0.0, 4.0)
    base_loss = ((1.0 - gamma) * ciou_loss + gamma * giou_loss).clamp(0.0, 4.0)
    batch_mean = base_loss.detach().mean().clamp_min(1e-6)
    if running_mean is not None:
        with torch.no_grad():
            running_mean.mul_(1.0 - momentum).add_(batch_mean, alpha=momentum)
        mean_loss = running_mean.detach().clamp_min(1e-6)
    else:
        mean_loss = batch_mean
    beta = (base_loss.detach() / mean_loss).clamp(0.0, 10.0)
    divisor = delta * torch.pow(alpha, beta - delta)
    focus = beta / divisor.clamp_min(1e-6)
    return (focus * base_loss).mean()


def box_cxcywh(boxes: Tensor, eps: float = 1e-7) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    w = (boxes[:, 2] - boxes[:, 0]).clamp_min(eps)
    h = (boxes[:, 3] - boxes[:, 1]).clamp_min(eps)
    return cx, cy, w, h


def nwd_loss_aligned(
    pred: Tensor,
    target: Tensor,
    labels: Tensor,
    constant: float = 0.25,
    small_boost: float = 0.75,
    eps: float = 1e-7,
) -> Tensor:
    if pred.numel() == 0:
        return pred.sum() * 0.0
    pcx, pcy, pw, ph = box_cxcywh(pred, eps)
    tcx, tcy, tw, th = box_cxcywh(target, eps)
    w2 = (pcx - tcx).pow(2) + (pcy - tcy).pow(2) + ((pw - tw).pow(2) + (ph - th).pow(2)) / 12.0
    nwd = torch.exp(-torch.sqrt(w2.clamp_min(eps)) / max(float(constant), eps)).clamp(0.0, 1.0)
    small_tensor = torch.tensor(sorted(SMALL_CLASSES), device=labels.device, dtype=labels.dtype)
    is_small = (labels[:, None] == small_tensor[None]).any(dim=1).to(pred.dtype)
    weights = 1.0 + float(small_boost) * is_small
    loss = ((1.0 - nwd) * weights).mean()
    return torch.nan_to_num(loss, nan=0.0, posinf=4.0, neginf=0.0)


def no_finding_max_loss(cls: Tensor, cent: Tensor, targets: List[Dict[str, Tensor]], args) -> Tensor:
    no_finding_indices = [
        index for index, target in enumerate(targets)
        if len(target["labels"]) == 0
    ]
    if not no_finding_indices:
        return cls.sum() * 0.0
    scores = cls[no_finding_indices].sigmoid() * cent[no_finding_indices].sigmoid().unsqueeze(-1)
    if scores.numel() == 0:
        return cls.sum() * 0.0
    excess = (scores.amax(dim=(1, 2)) - float(args.nf_tau)).clamp_min(0.0)
    return torch.nan_to_num(excess.pow(2).mean(), nan=0.0, posinf=4.0, neginf=0.0)


def infer_lung_heart_mask(image: np.ndarray, size: int) -> np.ndarray:
    image8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    blur = cv2.GaussianBlur(image8, (9, 9), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8), iterations=2)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    h, w = mask.shape
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > h * w * 0.025]
    candidates = sorted(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:2]
    combined = np.isin(labels, candidates).astype(np.float32)
    if combined.sum() < h * w * 0.05:
        combined = np.zeros((h, w), np.float32)
        combined[int(0.08 * h):int(0.95 * h), int(0.08 * w):int(0.92 * w)] = 1.0
    mask = cv2.resize(combined, (size, size), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    return to_anatomy_mask(mask)


def decode_rle_mask(rle: object, height: int, width: int) -> np.ndarray:
    """Decode CheXmask/competition-style RLE into a binary mask."""
    if rle is None or (isinstance(rle, float) and np.isnan(rle)):
        return np.zeros((height, width), dtype=np.float32)
    text = str(rle).strip()
    if text == "" or text.lower() in {"nan", "none", "-1"}:
        return np.zeros((height, width), dtype=np.float32)
    values = np.asarray([int(v) for v in text.split()], dtype=np.int64)
    if len(values) % 2:
        raise ValueError(f"invalid RLE length: {len(values)}")
    starts = values[0::2] - 1
    lengths = values[1::2]
    flat = np.zeros(height * width, dtype=np.uint8)
    for start, length in zip(starts, lengths):
        start = max(int(start), 0)
        end = min(start + int(length), flat.size)
        flat[start:end] = 1
    return flat.reshape((width, height)).T.astype(np.float32)


def load_chexmask_csv(path: Path) -> Dict[str, np.ndarray]:
    """Load CheXmask CSV masks for train images.

    Supports both wide CSVs with one RLE column per organ and long CSVs with
    image_id/anatomy/rle rows. The returned mask is lung-left OR lung-right OR
    heart. Raw mask geometry is preserved; letterbox is applied later with
    the exact image letterbox metadata.
    """
    if not path or not path.exists():
        return {}
    df = pd.read_csv(path)
    columns_lower = {c.lower().strip(): c for c in df.columns}
    image_col = columns_lower.get("image_id") or columns_lower.get("imageid") or columns_lower.get("id")
    if image_col is None:
        raise ValueError(f"CheXmask CSV is missing image_id column: {path}")
    height_col = columns_lower.get("height") or columns_lower.get("h")
    width_col = columns_lower.get("width") or columns_lower.get("w")
    organ_terms = ("left lung", "right lung", "lung_left", "lung_right", "heart", "lung")
    masks: Dict[str, np.ndarray] = {}
    anatomy_col = columns_lower.get("anatomy") or columns_lower.get("class") or columns_lower.get("label") or columns_lower.get("mask_name")
    rle_col = columns_lower.get("rle") or columns_lower.get("encodedpixels") or columns_lower.get("encoded_pixels")
    def normalize_image_id(value: object) -> str:
        text = str(value)
        return Path(text).stem if Path(text).suffix else text

    if anatomy_col and rle_col:
        for image_id, group in df.groupby(image_col):
            height = int(group[height_col].iloc[0]) if height_col else 1024
            width = int(group[width_col].iloc[0]) if width_col else 1024
            merged = np.zeros((height, width), dtype=np.float32)
            for _, row in group.iterrows():
                anatomy = str(row[anatomy_col]).lower()
                if any(term in anatomy for term in organ_terms):
                    merged = np.maximum(merged, decode_rle_mask(row[rle_col], height, width))
            masks[normalize_image_id(image_id)] = merged.astype(np.float32)
        return masks
    rle_columns = [c for c in df.columns if any(term in c.lower().replace("_", " ") for term in organ_terms)]
    for _, row in df.iterrows():
        height = int(row[height_col]) if height_col else 1024
        width = int(row[width_col]) if width_col else 1024
        merged = np.zeros((height, width), dtype=np.float32)
        for col in rle_columns:
            merged = np.maximum(merged, decode_rle_mask(row[col], height, width))
        masks[normalize_image_id(row[image_col])] = merged.astype(np.float32)
    return masks


def anatomy_channel(name: object) -> Optional[int]:
    text = str(name).lower().replace("_", " ")
    if "left" in text and "lung" in text:
        return 0
    if "right" in text and "lung" in text:
        return 1
    if "heart" in text:
        return 2
    if "lung" in text:
        return 0
    return None


def load_chexmask_records(path: Optional[Path]) -> Dict[str, Tuple[int, int, List[Tuple[int, object]]]]:
    """Read CheXmask RLE CSV without decoding every mask into memory."""
    if not path or not path.exists():
        return {}
    df = pd.read_csv(path)
    columns_lower = {c.lower().strip(): c for c in df.columns}
    image_col = columns_lower.get("image_id") or columns_lower.get("imageid") or columns_lower.get("id")
    if image_col is None:
        raise ValueError(f"CheXmask CSV is missing image_id column: {path}")
    height_col = columns_lower.get("height") or columns_lower.get("h")
    width_col = columns_lower.get("width") or columns_lower.get("w")
    anatomy_col = columns_lower.get("anatomy") or columns_lower.get("class") or columns_lower.get("label") or columns_lower.get("mask_name")
    rle_col = columns_lower.get("rle") or columns_lower.get("encodedpixels") or columns_lower.get("encoded_pixels")
    organ_terms = ("left lung", "right lung", "lung_left", "lung_right", "heart", "lung")

    def normalize_image_id(value: object) -> str:
        text = str(value)
        return Path(text).stem if Path(text).suffix else text

    records: Dict[str, Tuple[int, int, List[Tuple[int, object]]]] = {}
    if anatomy_col and rle_col:
        for image_id, group in df.groupby(image_col):
            height = int(group[height_col].iloc[0]) if height_col else 1024
            width = int(group[width_col].iloc[0]) if width_col else 1024
            rles = []
            for _, row in group.iterrows():
                channel = anatomy_channel(row[anatomy_col])
                if channel is not None:
                    rles.append((channel, row[rle_col]))
            records[normalize_image_id(image_id)] = (height, width, rles)
        return records

    rle_columns = [c for c in df.columns if anatomy_channel(c) is not None or any(term in c.lower().replace("_", " ") for term in organ_terms)]
    for _, row in df.iterrows():
        height = int(row[height_col]) if height_col else 1024
        width = int(row[width_col]) if width_col else 1024
        records[normalize_image_id(row[image_col])] = (
            height,
            width,
            [(anatomy_channel(col) if anatomy_channel(col) is not None else 0, row[col]) for col in rle_columns],
        )
    return records


def decode_chexmask_record(record: Tuple[int, int, List[Tuple[int, object]]]) -> np.ndarray:
    height, width, rles = record
    channels = np.zeros((height, width, 3), dtype=np.float32)
    for item in rles:
        if isinstance(item, tuple) and len(item) == 2:
            channel, rle = item
        else:
            channel, rle = 0, item
        channel = int(np.clip(channel, 0, 2))
        decoded = decode_rle_mask(rle, height, width)
        channels[..., channel] = np.maximum(channels[..., channel], decoded)
    if channels[..., 1].sum() == 0 and channels[..., 0].sum() > 0:
        # Wide CSVs sometimes provide a generic lung mask only. Keep backward
        # compatibility by sharing it between left/right channels.
        channels[..., 1] = channels[..., 0]
    return channels


class VinDrHybridDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        split_ids: Sequence[str],
        annotations: pd.DataFrame,
        image_size: int,
        train: bool,
        use_clahe: bool = False,
        chexmask_records: Optional[Dict[str, Tuple[int, int, List[object]]]] = None,
        use_albumentations: bool = False,
        mosaic_prob: float = 0.0,
    ):
        self.data_root = data_root
        self.ids = list(split_ids)
        self._id_to_index = {str(img_id): i for i, img_id in enumerate(self.ids)}
        self.image_size = image_size
        self.train = train
        self.use_clahe = use_clahe
        self.chexmask_records = chexmask_records or {}
        self.mosaic_prob = mosaic_prob if train else 0.0
        self.groups = {str(image_id): group for image_id, group in annotations.groupby("image_id")}
        self.small_lesion_ids = []
        if train:
            for image_id in self.ids:
                group = self.groups.get(str(image_id), pd.DataFrame())
                labels = set(group.class_id.dropna().astype(int).tolist()) if len(group) else set()
                if labels & SMALL_CLASSES:
                    self.small_lesion_ids.append(str(image_id))
        self.albu = None
        if train and use_albumentations:
            try:
                import albumentations as A
                self.albu = A.Compose(
                    [
                        A.HorizontalFlip(p=0.5),
                        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                        A.GaussNoise(var_limit=(0.001, 0.005), p=0.25),
                        A.GridDistortion(distort_limit=0.05, p=0.25),
                        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.25),
                    ],
                    bbox_params=A.BboxParams(format="albumentations", label_fields=["class_labels"], min_visibility=0.05),
                )
            except Exception as exc:
                print(f"Albumentations unavailable, using lightweight CXR augmentation: {exc}")

    def __len__(self) -> int:
        return len(self.ids)

    def load_base_sample(self, index: int):
        image_id = self.ids[index]
        image = read_cxr(find_image(self.data_root, image_id))
        if self.use_clahe:
            image = apply_clahe(image)
        image, meta = letterbox(image, self.image_size)
        mask_path = self.data_root / "masks" / f"{image_id}.png"
        anatomy_mask_path = self.data_root / "masks_anatomy" / f"{image_id}.npy"
        if image_id in self.chexmask_records:
            mask = apply_letterbox_to_mask(decode_chexmask_record(self.chexmask_records[image_id]), meta, self.image_size)
        elif anatomy_mask_path.exists():
            mask = np.load(anatomy_mask_path).astype(np.float32)
            if mask.shape[:2] != (self.image_size, self.image_size):
                mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        elif mask_path.exists():
            mask = read_cxr(mask_path)
            if mask.shape[:2] == (self.image_size, self.image_size):
                mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            else:
                mask = apply_letterbox_to_mask(mask, meta, self.image_size)
            mask = (mask > 0.5).astype(np.float32)
        else:
            mask = infer_lung_heart_mask(image, self.image_size)
        mask = to_anatomy_mask(mask)
        group = self.groups.get(image_id, pd.DataFrame())
        abnormal = group[group.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
        boxes_raw = abnormal[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32) if len(abnormal) else np.zeros((0, 4), np.float32)
        labels_raw = abnormal["class_id"].to_numpy(np.int64) if len(abnormal) else np.zeros((0,), np.int64)
        boxes, valid_mask = transform_boxes(boxes_raw, meta, self.image_size)
        labels = labels_raw[valid_mask]
        return image_id, image, mask, boxes, labels

    def load_mosaic_sample(self, index: int):
        indices = [index] + random.choices(range(len(self.ids)), k=3)
        half = self.image_size // 2
        image_canvas = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        mask_canvas = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)
        out_boxes, out_labels = [], []
        offsets = [(0, 0), (half, 0), (0, half), (half, half)]
        image_id = self.ids[index]
        for idx, (ox, oy) in zip(indices, offsets):
            _, image, mask, boxes, labels = self.load_base_sample(idx)
            image_canvas[oy:oy + half, ox:ox + half] = cv2.resize(image, (half, half), interpolation=cv2.INTER_AREA)
            mask_canvas[oy:oy + half, ox:ox + half] = to_anatomy_mask(cv2.resize(mask, (half, half), interpolation=cv2.INTER_NEAREST))
            if len(boxes):
                scaled = boxes.copy()
                scaled[:, [0, 2]] = scaled[:, [0, 2]] * 0.5 + ox / float(self.image_size)
                scaled[:, [1, 3]] = scaled[:, [1, 3]] * 0.5 + oy / float(self.image_size)
                out_boxes.append(scaled)
                out_labels.append(labels)
        boxes = np.concatenate(out_boxes, axis=0).astype(np.float32) if out_boxes else np.zeros((0, 4), np.float32)
        labels = np.concatenate(out_labels, axis=0).astype(np.int64) if out_labels else np.zeros((0,), np.int64)
        return image_id, image_canvas, mask_canvas, boxes, labels

    def apply_small_copy_paste(self, image: np.ndarray, mask: np.ndarray, boxes: np.ndarray, labels: np.ndarray):
        if not self.train or not self.small_lesion_ids or random.random() >= COPY_PASTE_PROB:
            return image, mask, boxes, labels
        anatomy = to_anatomy_mask(mask)
        lung = ((anatomy[..., 0] > 0.5) | (anatomy[..., 1] > 0.5))
        heart = anatomy[..., 2] > 0.5
        valid_area = lung & (~heart)
        ys, xs = np.where(valid_area)
        if len(xs) == 0:
            return image, mask, boxes, labels
        pasted_boxes, pasted_labels = [], []
        for _ in range(random.randint(1, COPY_PASTE_MAX_LESIONS)):
            donor_id = random.choice(self.small_lesion_ids)
            donor_index = self._id_to_index.get(donor_id)
            if donor_index is None:
                continue
            try:
                _, donor_image, _, donor_boxes, donor_labels = self.load_base_sample(donor_index)
            except Exception:
                continue
            small_idx = [i for i, label in enumerate(donor_labels.tolist()) if int(label) in SMALL_CLASSES]
            if not small_idx:
                continue
            pick = random.choice(small_idx)
            box = donor_boxes[pick]
            x1, y1, x2, y2 = (box * float(self.image_size)).astype(int)
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, self.image_size), min(y2, self.image_size)
            if x2 <= x1 + 2 or y2 <= y1 + 2:
                continue
            patch = donor_image[y1:y2, x1:x2]
            ph, pw = patch.shape[:2]
            center_idx = random.randrange(len(xs))
            cx, cy = int(xs[center_idx]), int(ys[center_idx])
            nx1 = int(np.clip(cx - pw // 2, 0, self.image_size - pw))
            ny1 = int(np.clip(cy - ph // 2, 0, self.image_size - ph))
            nx2, ny2 = nx1 + pw, ny1 + ph
            if valid_area[ny1:ny2, nx1:nx2].mean() < 0.80:
                continue
            alpha = np.ones((ph, pw), dtype=np.float32)
            feather = max(5, min(10, ph // 4, pw // 4))
            if feather > 1 and ph > 2 * feather and pw > 2 * feather:
                edge = np.zeros_like(alpha)
                edge[feather:-feather, feather:-feather] = 1.0
                alpha = cv2.GaussianBlur(edge, (0, 0), feather / 2.0)
                alpha = alpha / max(float(alpha.max()), 1e-6)
            image[ny1:ny2, nx1:nx2] = (
                image[ny1:ny2, nx1:nx2] * (1.0 - alpha) + patch * alpha
            ).astype(np.float32)
            pasted_boxes.append(np.asarray([nx1, ny1, nx2, ny2], dtype=np.float32) / float(self.image_size))
            pasted_labels.append(int(donor_labels[pick]))
        if pasted_boxes:
            boxes = np.concatenate([boxes, np.stack(pasted_boxes).astype(np.float32)], axis=0)
            labels = np.concatenate([labels, np.asarray(pasted_labels, dtype=np.int64)], axis=0)
        return image, mask, boxes, labels

    def __getitem__(self, index: int):
        if self.mosaic_prob > 0.0 and random.random() < self.mosaic_prob and len(self.ids) >= 4:
            image_id, image, mask, boxes, labels = self.load_mosaic_sample(index)
        else:
            image_id, image, mask, boxes, labels = self.load_base_sample(index)
        if self.albu is not None:
            transformed = self.albu(
                image=image,
                mask=mask,
                bboxes=boxes.tolist(),
                class_labels=labels.tolist(),
            )
            image = transformed["image"].astype(np.float32)
            mask = (transformed["mask"] > 0.5).astype(np.float32)
            boxes = np.asarray(transformed["bboxes"], dtype=np.float32).reshape(-1, 4)
            labels = np.asarray(transformed["class_labels"], dtype=np.int64)
        elif self.train and random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
            if len(boxes):
                x1 = 1.0 - boxes[:, 2].copy()
                x2 = 1.0 - boxes[:, 0].copy()
                boxes[:, 0], boxes[:, 2] = x1, x2
        if self.train:
            gamma = random.uniform(0.9, 1.1)
            image = np.clip(image ** gamma, 0.0, 1.0)
            image, mask, boxes, labels = self.apply_small_copy_paste(image, mask, boxes, labels)
        tensor = torch.from_numpy(image).float().unsqueeze(0)
        mask_tensor = mask_to_tensor(mask)
        target = {
            "boxes": torch.from_numpy(boxes).float(),
            "labels": torch.from_numpy(labels).long(),
            "image_id": image_id,
        }
        return tensor, mask_tensor, target


def collate_fn(batch):
    images = torch.stack([item[0] for item in batch]).contiguous()
    masks = torch.stack([item[1] for item in batch]).contiguous()
    targets = [item[2] for item in batch]
    return images, masks, targets


def list_unlabeled_images(root: Path, max_images: Optional[int] = None) -> List[Path]:
    if not root or not root.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".dicom", ".dcm"}
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in exts)
    if max_images:
        paths = paths[: int(max_images)]
    return paths


class UnlabeledCXRDataset(Dataset):
    """Weak/strong photometric views for Unbiased/Soft Teacher style SSL.

    Geometry is kept identical between teacher and student views, so teacher
    pseudo boxes can be used directly as student targets without box warping.
    """

    def __init__(self, root: Path, image_size: int, max_images: Optional[int] = None, use_clahe: bool = False):
        self.paths = list_unlabeled_images(root, max_images)
        self.image_size = image_size
        self.use_clahe = use_clahe
        if not self.paths:
            raise FileNotFoundError(f"no unlabeled CXR images found under {root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = read_cxr(path)
        if self.use_clahe:
            image = apply_clahe(image)
        image, _ = letterbox(image, self.image_size)
        mask = infer_lung_heart_mask(image, self.image_size)

        weak = image.astype(np.float32)
        strong = weak.copy()
        gamma = random.uniform(0.75, 1.30)
        strong = np.clip(strong ** gamma, 0.0, 1.0)
        if random.random() < 0.35:
            strong = apply_clahe(strong)
        if random.random() < 0.30:
            strong = cv2.GaussianBlur(strong, (3, 3), 0)
        if random.random() < 0.30:
            noise = np.random.normal(0.0, 0.015, size=strong.shape).astype(np.float32)
            strong = np.clip(strong + noise, 0.0, 1.0)
        return (
            torch.from_numpy(weak).float().unsqueeze(0),
            mask_to_tensor(mask),
            torch.from_numpy(strong).float().unsqueeze(0),
            mask_to_tensor(mask),
            path.stem,
        )


def unlabeled_collate_fn(batch):
    weak_images = torch.stack([item[0] for item in batch]).contiguous()
    weak_masks = torch.stack([item[1] for item in batch]).contiguous()
    strong_images = torch.stack([item[2] for item in batch]).contiguous()
    strong_masks = torch.stack([item[3] for item in batch]).contiguous()
    image_ids = [item[4] for item in batch]
    return weak_images, weak_masks, strong_images, strong_masks, image_ids


class RajaramanResBlock(nn.Module):
    def __init__(self, channels: int = 64, scaling: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=True)
        self.scaling = scaling

    def forward(self, x: Tensor) -> Tensor:
        residual = self.conv2(self.act(self.conv1(x)))
        return x + residual * self.scaling


class RajaramanResNetBS(nn.Module):
    """ResNet-BS image-to-image model from danielnflam/CXR-bone-suppression."""

    def __init__(self, num_filters: int = 64, num_resblocks: int = 16, scaling: float = 0.1):
        super().__init__()
        self.conv0 = nn.Conv2d(1, num_filters, 3, stride=1, padding=1)
        self.resModules = nn.ModuleList([RajaramanResBlock(num_filters, scaling) for _ in range(num_resblocks)])
        self.conv_2ndBeforeLast = nn.Conv2d(num_filters, num_filters, 3, stride=1, padding=1)
        self.conv_output = nn.Conv2d(num_filters, 1, 3, stride=1, padding=1)
        self.sigmoid_act = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        branch = self.conv0(x)
        main = branch
        for block in self.resModules:
            main = block(main)
        main = self.conv_2ndBeforeLast(main)
        return self.sigmoid_act(self.conv_output(main + branch))


class BoneSuppressionNet(nn.Module):
    """Rajaraman ResNet-BS with low-frequency residual injection.

    ResNet-BS is trained at 256x256. The full-resolution CXR is preserved by
    estimating only the smooth bone component at 256, upsampling that component,
    and subtracting it from the original image.
    """

    def __init__(self):
        super().__init__()
        self.net = RajaramanResNetBS()
        self.enabled = False

    def load_optional(self, path: str, device: torch.device) -> None:
        ckpt_path = resolve_checkpoint_path(Path(path) if path else DEFAULT_BONE_CKPT)
        if not ckpt_path.exists() or not ckpt_path.is_file():
            print(f"ResNet-BS checkpoint not found, bone suppression disabled: {ckpt_path}")
            return
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
        report_load_state(self.net, state, str(ckpt_path), min_loaded_ratio=0.90)
        self.enabled = True
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)
        print(f"loaded ResNet-BS bone suppression: {ckpt_path}")

    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled:
            return x
        low = F.interpolate(x, size=(256, 256), mode="area")
        suppressed_low = self.net(low)
        bone_low = low - suppressed_low
        bone = F.interpolate(bone_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return torch.clamp(x - bone, 0.0, 1.0)


class LungHeartSegmentationNet(nn.Module):
    """HybridGNet/CheXmask anatomy prior for lungs + heart.

    CheXmask is the mask database. For train images the preferred path is to
    decode its released RLE CSV masks offline. For new images, use a compatible
    anatomy model checkpoint; otherwise the public torchxrayvision PSPNet CXR
    anatomy model is used as a frozen fallback.
    """

    def __init__(self, enabled: bool = True, chexmask_ckpt: str = ""):
        super().__init__()
        self.enabled = False
        self.model = None
        self.backend = "none"
        if enabled:
            if chexmask_ckpt:
                try:
                    import segmentation_models_pytorch as smp
                    self.model = smp.Unet(
                        encoder_name="efficientnet-b4",
                        encoder_weights=None,
                        in_channels=1,
                        classes=3,
                    )
                    resolved_ckpt = resolve_checkpoint_path(Path(chexmask_ckpt))
                    ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
                    state = ckpt.get("state_dict", ckpt.get("model", ckpt))
                    state = {k.replace("module.", ""): v for k, v in state.items()}
                    report_load_state(self.model, state, chexmask_ckpt, min_loaded_ratio=0.50)
                    self.backend = "compatible_unet"
                    self.enabled = True
                    print(f"loaded compatible lung-heart segmentation checkpoint: {chexmask_ckpt}")
                except Exception as exc:
                    print(f"segmentation checkpoint unavailable, falling back to PSPNet anatomy prior: {exc}")
            if self.model is None:
                try:
                    from torchxrayvision.baseline_models import chestx_det
                    self.model = chestx_det.PSPNet()
                    self.backend = "torchxrayvision_pspnet"
                    self.enabled = True
                except Exception as exc:
                    print(f"CXR anatomy prior unavailable, using dataset heuristic mask: {exc}")
        if self.model is not None:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: Tensor, fallback_mask: Tensor) -> Tensor:
        if not self.enabled or self.model is None:
            return fallback_mask
        if self.backend == "compatible_unet":
            resized = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
            probs = torch.sigmoid(self.model(resized))
            if probs.shape[1] >= 3:
                mask = probs[:, :3]
            else:
                mask = probs.amax(dim=1, keepdim=True).repeat(1, 3, 1, 1)
            return F.interpolate(mask, size=x.shape[-2:], mode="nearest").clamp(0.0, 1.0)
        native = x * 2048.0 - 1024.0
        logits = self.model(native)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.sigmoid(logits)
        # torchxrayvision PSPNet targets: 4 Left Lung, 5 Right Lung, 8 Heart.
        mask = probs[:, [4, 5, 8]]
        return F.interpolate(mask, size=x.shape[-2:], mode="nearest").clamp(0.0, 1.0)


class FAHG(nn.Module):
    """Frequency-Adaptive Hybrid Gate.

    Lightweight FFT-domain gate: compare low-frequency reconstruction with the
    residual high-frequency component, then learn a channel gate from both.
    This complements spatial modules such as ROI attention.
    """

    def __init__(self, channels: int, reduction: int = 16, low_ratio: float = 0.25):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.low_ratio = float(low_ratio)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
        )
        self.scale = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] < 8 or x.shape[-2] < 8:
            return x
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            freq = torch.fft.rfft2(xf, norm="ortho")
            h, wf = freq.shape[-2:]
            keep_h = max(int(h * self.low_ratio), 1)
            keep_w = max(int(wf * self.low_ratio), 1)
            mask = torch.zeros((h, wf), dtype=freq.dtype, device=freq.device)
            mask[:keep_h, :keep_w] = 1
            low = torch.fft.irfft2(freq * mask, s=xf.shape[-2:], norm="ortho")
            high = xf - low
            stats = torch.cat([
                low.abs().mean(dim=(2, 3), keepdim=True),
                high.abs().mean(dim=(2, 3), keepdim=True),
            ], dim=1)
        gate = torch.sigmoid(self.gate(stats.to(dtype=x.dtype)))
        lambda_weight = self.scale.tanh().to(dtype=x.dtype)
        self.last_lambda = lambda_weight.detach()
        return x * (1.0 + lambda_weight * gate)


class MSPLC(nn.Module):
    """Multi-Scale Parallel Large Convolution for wider CXR receptive field."""

    def __init__(self, channels: int):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(channels, channels, 7, padding=9, dilation=3, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            ),
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.scale = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        y = self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))
        return x + self.scale.tanh().to(dtype=x.dtype) * y


class ROIAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.20))
        self.anatomy_fuse = nn.Conv2d(3, 1, 1, bias=False)
        with torch.no_grad():
            self.anatomy_fuse.weight.fill_(1.0 / 3.0)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")
        if mask.shape[1] == 3:
            mask = torch.sigmoid(self.anatomy_fuse(mask))
        elif mask.shape[1] > 1:
            mask = mask.mean(dim=1, keepdim=True)
        return x * (1.0 + self.alpha.clamp(0.0, 2.0) * mask)


class GlobalContext(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        mid = max(channels // 4, 32)
        self.attn = nn.Conv2d(channels, 1, 1)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.LayerNorm([mid, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        attn = self.attn(x).flatten(2).softmax(-1)
        context = (x.flatten(2) * attn).sum(-1).view(b, c, 1, 1)
        return x + self.transform(context)


class DeformableRefine(nn.Module):
    """DCNv2-style refinement with learned offsets and modulation mask."""

    def __init__(self, channels: int):
        super().__init__()
        self.offset = nn.Conv2d(channels, 18, 3, padding=1)
        self.mask = nn.Conv2d(channels, 9, 3, padding=1)
        self.dcn = DeformConv2d(channels, channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.mask.weight)
        nn.init.zeros_(self.mask.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.dcn(x, self.offset(x), torch.sigmoid(self.mask(x)))))


class DenseNet121CXRBackbone(nn.Module):
    def __init__(self, pretrained: bool = True, cxr_pretrained: bool = True, cxr_ckpt: str = ""):
        super().__init__()
        model = None
        self.input_scale = "unit"
        if cxr_pretrained:
            try:
                import torchxrayvision as xrv
                model = xrv.models.DenseNet(weights="densenet121-res224-all").features
                self.input_scale = "torchxrayvision"
            except Exception as exc:
                print(f"CXR-pretrained DenseNet unavailable, falling back to torchvision weights: {exc}")
        if model is None:
            weights = DenseNet121_Weights.DEFAULT if pretrained else None
            model = densenet121(weights=weights).features
        if model.conv0.in_channels != 1:
            old = model.conv0
            new = nn.Conv2d(
                1, old.out_channels, old.kernel_size, old.stride,
                old.padding, bias=old.bias is not None,
            )
            with torch.no_grad():
                new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
                if old.bias is not None:
                    new.bias.copy_(old.bias)
            model.conv0 = new
        self.stem = nn.Sequential(model.conv0, model.norm0, model.relu0, model.pool0)
        self.db1 = model.denseblock1
        self.tr1 = model.transition1
        self.db2 = model.denseblock2
        self.tr2 = model.transition2
        self.db3 = model.denseblock3
        self.tr3 = model.transition3
        self.db4 = model.denseblock4
        self.norm5 = model.norm5
        self.deep_dcn = DeformableRefine(1024)
        if cxr_ckpt:
            state = torch.load(cxr_ckpt, map_location="cpu", weights_only=False)
            state = state.get("model", state)
            report_load_state(self, state, cxr_ckpt, min_loaded_ratio=0.50)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.input_scale == "torchxrayvision":
            x = x * 2048.0 - 1024.0
        x = self.stem(x)
        p2 = self.db1(x)  # stride 4, fine detail for small-lesion SFF fusion into P3
        x = self.tr1(p2)
        p3 = self.db2(x)
        x = self.tr2(p3)
        p4 = self.db3(x)
        x = self.tr3(p4)
        p5 = self.deep_dcn(F.relu(self.norm5(self.db4(x)), inplace=True))
        return p2, p3, p4, p5


class WeightedFusion(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(inputs, dtype=torch.float32))

    def forward(self, tensors: Sequence[Tensor]) -> Tensor:
        weights = self.weights.clamp_min(1e-4)
        return sum(w * x for w, x in zip(weights, tensors)) / (weights.sum() + 1e-4)


class SmallFeatureFusion(nn.Module):
    """Inject finer-grained (stride-4) backbone detail into P3 before the BiFPN.

    Small VinDr-CXR lesion classes (Nodule/Mass, Calcification, Pneumothorax,
    Pleural thickening) lose detail by stride 8. This mirrors the SFF connector
    validated on VinDr-CXR by YOLO-CXR: downsample the stride-4 feature once to
    match P3's stride-8 resolution and fuse it in, instead of adding a whole
    extra pyramid level (lower risk, same intent)."""

    def __init__(self, fine_channels: int, channels: int):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(fine_channels, channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.fuse = WeightedFusion(2)
        self.refine = SeparableConvBlock(channels)

    def forward(self, fine: Tensor, p3: Tensor) -> Tensor:
        fine_down = self.project(fine)
        if fine_down.shape[-2:] != p3.shape[-2:]:
            fine_down = F.interpolate(fine_down, size=p3.shape[-2:], mode="nearest")
        return self.refine(self.fuse([p3, fine_down]))


class SeparableConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class BiFPNCell(nn.Module):
    def __init__(self, channels: int, final_attention: bool = False, use_msplc: bool = True, use_fahg: bool = True):
        super().__init__()
        self.final_attention = final_attention
        self.p4_td_fuse = WeightedFusion(2)
        self.p3_td_fuse = WeightedFusion(2)
        self.p4_out_fuse = WeightedFusion(3)
        self.p5_out_fuse = WeightedFusion(2)
        self.p4_td_conv = SeparableConvBlock(channels)
        self.p3_out_conv = SeparableConvBlock(channels)
        self.p4_out_conv = SeparableConvBlock(channels)
        self.p5_out_conv = SeparableConvBlock(channels)
        self.p3_dcn = DeformableRefine(channels) if final_attention else nn.Identity()
        self.p3_msplc = MSPLC(channels) if use_msplc and final_attention else nn.Identity()
        self.p4_msplc = MSPLC(channels) if use_msplc and final_attention else nn.Identity()
        self.p5_msplc = MSPLC(channels) if use_msplc and final_attention else nn.Identity()
        self.p3_fahg = FAHG(channels) if use_fahg and final_attention else nn.Identity()
        self.p5_fahg = FAHG(channels) if use_fahg and final_attention else nn.Identity()

    def forward(self, p3: Tensor, p4: Tensor, p5: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        self.last_fusion_weights = {
            "p4_td": self.p4_td_fuse.weights.softmax(-1).detach(),
            "p3_td": self.p3_td_fuse.weights.softmax(-1).detach(),
            "p4_out": self.p4_out_fuse.weights.softmax(-1).detach(),
            "p5_out": self.p5_out_fuse.weights.softmax(-1).detach(),
        }
        p5_up = F.interpolate(p5, size=p4.shape[-2:], mode="nearest")
        p4_td = self.p4_td_conv(self.p4_td_fuse([p4, p5_up]))
        p4_up = F.interpolate(p4_td, size=p3.shape[-2:], mode="nearest")
        p3_out = self.p3_out_conv(self.p3_td_fuse([p3, p4_up]))
        p3_down = F.max_pool2d(p3_out, 2)
        p4_out = self.p4_out_conv(self.p4_out_fuse([p4, p4_td, p3_down]))
        p4_down = F.max_pool2d(p4_out, 2)
        p5_out = self.p5_out_conv(self.p5_out_fuse([p5, p4_down]))
        p3_out = self.p3_fahg(self.p3_msplc(self.p3_dcn(p3_out)))
        p4_out = self.p4_msplc(p4_out)
        p5_out = self.p5_fahg(self.p5_msplc(p5_out))
        return p3_out, p4_out, p5_out


class FeatureEnhancer(nn.Module):
    def __init__(self, channels: int = 256, use_fahg: bool = True, use_msplc: bool = True):
        super().__init__()
        self.lateral3 = nn.Conv2d(512, channels, 1)
        self.lateral4 = nn.Conv2d(1024, channels, 1)
        self.lateral5 = nn.Conv2d(1024, channels, 1)
        self.sff3 = SmallFeatureFusion(256, channels)
        self.roi3 = ROIAttention()
        self.roi4 = ROIAttention()
        self.gc5 = GlobalContext(channels)
        self.fahg3 = FAHG(channels) if use_fahg else nn.Identity()
        self.fahg5 = FAHG(channels) if use_fahg else nn.Identity()
        self.msplc3 = MSPLC(channels) if use_msplc else nn.Identity()
        self.msplc4 = MSPLC(channels) if use_msplc else nn.Identity()
        self.msplc5 = MSPLC(channels) if use_msplc else nn.Identity()
        self.bifpn = nn.ModuleList([
            BiFPNCell(channels, final_attention=False, use_msplc=False, use_fahg=False),
            BiFPNCell(channels, final_attention=False, use_msplc=False, use_fahg=False),
            BiFPNCell(channels, final_attention=True, use_msplc=use_msplc, use_fahg=use_fahg),
        ])

    def forward(self, feats: Tuple[Tensor, Tensor, Tensor, Tensor], mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        p2, p3, p4, p5 = feats
        p3 = self.sff3(p2, self.lateral3(p3))
        p3 = self.msplc3(self.fahg3(self.roi3(p3, mask)))
        p4 = self.msplc4(self.roi4(self.lateral4(p4), mask))
        p5_proj = self.lateral5(p5)
        p5 = self.msplc5(self.fahg5(self.gc5(p5_proj)))
        for cell in self.bifpn:
            p3, p4, p5 = cell(p3, p4, p5)
        return p3, p4, p5


class AnchorFreeHead(nn.Module):
    def __init__(self, channels: int, num_classes: int, reg_max: int, use_label_gcn: bool = True, label_adj: Optional[Sequence[Sequence[float]]] = None):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.use_label_gcn = use_label_gcn
        self.cls_tower = nn.Sequential(
            SeparableConvBlock(channels),
            SeparableConvBlock(channels),
        )
        self.reg_tower = nn.Sequential(
            SeparableConvBlock(channels),
            SeparableConvBlock(channels),
        )
        self.cent_tower = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.cls = nn.Conv2d(channels, num_classes, 1)
        self.dist = nn.Conv2d(channels, 4 * reg_max, 1)
        self.cent = nn.Conv2d(64, 1, 1)
        adj = torch.eye(num_classes, dtype=torch.float32)
        if label_adj is not None:
            adj = torch.tensor(label_adj, dtype=torch.float32)
            if tuple(adj.shape) != (num_classes, num_classes):
                raise ValueError(f"label adjacency must be {num_classes}x{num_classes}, got {tuple(adj.shape)}")
        adj = adj.clamp_min(0.0)
        adj = adj / adj.sum(dim=1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("label_adj", adj)
        self.label_gcn_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.init_bias()

    def init_bias(self) -> None:
        prior = 0.01
        nn.init.constant_(self.cls.bias, math.log(prior / (1.0 - prior)))
        nn.init.zeros_(self.cent.bias)
        nn.init.constant_(self.dist.bias, 0.0)

    def forward(self, features: Sequence[Tensor]) -> List[Dict[str, Tensor]]:
        outputs = []
        for feature in features:
            cls_feat = self.cls_tower(feature)
            reg_feat = self.reg_tower(feature)
            logits = self.cls(cls_feat)
            if self.use_label_gcn:
                propagated = torch.einsum("ij,bjhw->bihw", self.label_adj.to(logits.dtype), logits)
                logits = logits + self.label_gcn_scale.tanh().to(logits.dtype) * propagated
            outputs.append({
                "cls": logits,
                "dist": self.dist(reg_feat),
                "cent": self.cent(self.cent_tower(feature)),
            })
        return outputs


class ImageLevelAuxHead(nn.Module):
    """Small multi-label CXR classifier sharing the detector feature pyramid.

    This is intentionally lightweight: it adds a global diagnostic constraint
    without adding another backbone or a heavy transformer branch.
    """

    def __init__(self, channels: int, num_classes: int, dropout: float = 0.20):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * 3, num_classes)
        nn.init.constant_(self.classifier.bias, math.log(0.05 / 0.95))

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        pooled = [F.adaptive_avg_pool2d(feature, 1).flatten(1) for feature in features]
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


class HybridCXRDetector(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.input_preprocessed = args.input_preprocessed
        self.bone = BoneSuppressionNet()
        self.segmenter = LungHeartSegmentationNet(enabled=args.pretrained_seg and not args.input_preprocessed, chexmask_ckpt=args.chexmask_ckpt)
        self.backbone = DenseNet121CXRBackbone(
            pretrained=not args.no_pretrained,
            cxr_pretrained=args.cxr_pretrained,
            cxr_ckpt=args.backbone_ckpt,
        )
        self.enhancer = FeatureEnhancer(args.hidden_dim, use_fahg=args.use_fahg, use_msplc=args.use_msplc)
        self.head = AnchorFreeHead(args.hidden_dim, NUM_CLASSES, args.reg_max, args.use_label_gcn, getattr(args, "label_cooccurrence_adj", None))
        self.aux_cls = ImageLevelAuxHead(args.hidden_dim, NUM_CLASSES + 1, args.aux_cls_dropout) if args.use_aux_cls else None

    def load_optional_pretrains(self, args, device: torch.device) -> None:
        if not self.input_preprocessed:
            self.bone.load_optional(args.bone_ckpt, device)

    def forward(self, images: Tensor, masks: Tensor) -> List[Dict[str, Tensor]]:
        if not self.input_preprocessed:
            images = self.bone(images)
            masks = self.segmenter(images, masks)
        features = self.enhancer(self.backbone(images), masks)
        outputs = self.head(features)
        if self.aux_cls is not None and outputs:
            outputs[0]["image_cls"] = self.aux_cls(features)
        return outputs


@dataclass
class LossStats:
    class_weight: Tensor
    gamma: Tensor
    kappa: Tensor


def compute_loss_stats(
    fused_df: pd.DataFrame,
    train_ids: Sequence[str],
    device: torch.device,
    beta: float = 0.999,
    raw_df: Optional[pd.DataFrame] = None,
) -> LossStats:
    train = fused_df[fused_df.image_id.astype(str).isin(set(train_ids))]
    abnormal = train[train.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    counts = abnormal.class_id.astype(int).value_counts()
    weights = []
    areas = []
    for cls in range(NUM_CLASSES):
        n = max(int(counts.get(cls, 0)), 1)
        weights.append((1.0 - beta) / (1.0 - beta ** n))
        rows = abnormal[abnormal.class_id.astype(int) == cls]
        if len(rows):
            area = ((rows.x_max - rows.x_min).clip(lower=1) * (rows.y_max - rows.y_min).clip(lower=1)).median()
        else:
            area = 1.0
        areas.append(float(area))
    weights = np.asarray(weights, np.float32)
    weights = weights * NUM_CLASSES / max(weights.sum(), 1e-6)
    log_area = np.log(np.asarray(areas, np.float32).clip(1.0))
    gamma = (log_area - log_area.min()) / max(float(log_area.max() - log_area.min()), 1e-6)
    kappa = np.ones(NUM_CLASSES, dtype=np.float32)
    raw_abnormal = abnormal
    if raw_df is not None:
        raw_train = raw_df[raw_df.image_id.astype(str).isin(set(train_ids))]
        raw_abnormal = raw_train[raw_train.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    if "rad_id" in raw_abnormal.columns:
        for cls in range(NUM_CLASSES):
            variances = []
            cls_rows = raw_abnormal[raw_abnormal.class_id.astype(int) == cls]
            for _, group in cls_rows.groupby("image_id"):
                by_rad = {
                    str(rad_id): rows[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32)
                    for rad_id, rows in group.groupby("rad_id")
                }
                if len(by_rad) < 2:
                    continue
                rater_ids = sorted(by_rad)
                pairwise_agreement = []
                for i, rater_a in enumerate(rater_ids):
                    for rater_b in rater_ids[i + 1:]:
                        iou_matrix = box_iou_np(by_rad[rater_a], by_rad[rater_b])
                        if iou_matrix.size:
                            pairwise_agreement.append(float(iou_matrix.max()))
                if len(pairwise_agreement) >= 2:
                    variances.append(float(max(np.var(pairwise_agreement), 0.01)))
            if variances:
                kappa[cls] = float(np.exp(-2.0 * np.mean(variances)))
    kappa = np.clip(kappa, 0.35, 1.0)
    return LossStats(
        class_weight=torch.tensor(weights, device=device),
        gamma=torch.tensor(gamma, device=device),
        kappa=torch.tensor(kappa, device=device),
    )


def compute_label_cooccurrence_adj(df: pd.DataFrame, train_ids: Sequence[str], smoothing: float = 0.05) -> List[List[float]]:
    """Image-level label graph for CheXGCN-style classification coupling."""
    train = df[df.image_id.astype(str).isin(set(train_ids))]
    adj = np.eye(NUM_CLASSES, dtype=np.float32)
    counts = np.zeros(NUM_CLASSES, dtype=np.float32)
    for _, group in train.groupby("image_id", sort=False):
        labels = sorted({
            int(cls) for cls in group.class_id.dropna().astype(int).tolist()
            if int(cls) != NO_FINDING_CLASS_ID
        })
        for cls in labels:
            counts[cls] += 1.0
        for src in labels:
            for dst in labels:
                if src != dst:
                    adj[src, dst] += 1.0
    for cls in range(NUM_CLASSES):
        if counts[cls] > 0:
            adj[cls] = adj[cls] / max(adj[cls].sum(), 1e-6)
        else:
            adj[cls, cls] = 1.0
    adj = (1.0 - smoothing) * adj + smoothing * np.eye(NUM_CLASSES, dtype=np.float32)
    adj = adj / np.clip(adj.sum(axis=1, keepdims=True), 1e-6, None)
    return adj.astype(np.float32).tolist()


def compute_rare_eval_exclude_classes(raw_df: pd.DataFrame, min_images: int) -> set:
    abnormal = raw_df[raw_df.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    counts = abnormal.groupby("class_id")["image_id"].nunique()
    return {int(c) for c, n in counts.items() if n < min_images}


def make_locations(size: int, strides: Sequence[int], device: torch.device) -> List[Tensor]:
    locations = []
    for stride in strides:
        h = w = size // stride
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        xy = torch.stack(((x.float() + 0.5) * stride, (y.float() + 0.5) * stride), dim=-1)
        locations.append(xy.reshape(-1, 2))
    return locations


def flatten_outputs(outputs: List[Dict[str, Tensor]], reg_max: int, size: int, strides: Sequence[int]):
    cls_all, dist_all, cent_all, boxes_all = [], [], [], []
    device = outputs[0]["cls"].device
    locations = make_locations(size, strides, device)
    project = torch.arange(reg_max, device=device, dtype=torch.float32)
    for out, stride, loc in zip(outputs, strides, locations):
        b, c, h, w = out["cls"].shape
        cls = out["cls"].permute(0, 2, 3, 1).reshape(b, -1, c)
        cent = out["cent"].permute(0, 2, 3, 1).reshape(b, -1)
        dist_logits = out["dist"].view(b, 4, reg_max, h, w).permute(0, 3, 4, 1, 2).reshape(b, -1, 4, reg_max)
        distances = (dist_logits.softmax(-1) * project).sum(-1) * float(stride)
        xy = loc[None]
        boxes = torch.stack((
            xy[..., 0] - distances[..., 0],
            xy[..., 1] - distances[..., 1],
            xy[..., 0] + distances[..., 2],
            xy[..., 1] + distances[..., 3],
        ), dim=-1) / float(size)
        cls_all.append(cls)
        cent_all.append(cent)
        dist_all.append(dist_logits)
        boxes_all.append(boxes.clamp(0.0, 1.0))
    return torch.cat(cls_all, 1), torch.cat(dist_all, 1), torch.cat(cent_all, 1), torch.cat(boxes_all, 1)


def assign_targets(
    targets: List[Dict[str, Tensor]],
    pred_logits: Tensor,
    pred_boxes: Tensor,
    size: int,
    strides: Sequence[int],
    device: torch.device,
):
    locations = make_locations(size, strides, device)
    flat_locations = torch.cat(locations, 0)
    flat_strides = torch.cat([
        torch.full((len(loc),), float(stride), device=device)
        for loc, stride in zip(locations, strides)
    ])
    flat_levels = torch.cat([
        torch.full((len(loc),), int(level), dtype=torch.long, device=device)
        for level, loc in enumerate(locations)
    ])
    center_radius = 2.5
    iou_weight = 3.0
    batch_indices, pos_indices, labels, boxes, distances = [], [], [], [], []
    for b, target in enumerate(targets):
        target_boxes = target["boxes"].to(device).float()
        target_labels = target["labels"].to(device).long()
        if len(target_boxes) == 0:
            continue
        pixel_boxes = target_boxes * float(size)
        tentative: Dict[int, Tuple[float, int, Tensor, Tensor]] = {}
        for box, label, norm_box in zip(pixel_boxes, target_labels, target_boxes):
            center = (box[:2] + box[2:]) * 0.5
            ltrb_all = torch.stack([
                flat_locations[:, 0] - box[0],
                flat_locations[:, 1] - box[1],
                box[2] - flat_locations[:, 0],
                box[3] - flat_locations[:, 1],
            ], dim=1)
            inside_box = ltrb_all.min(1).values > 0
            radius = flat_strides * 2.5
            center_prior = (flat_locations - center).abs().amax(1) <= radius
            candidate = inside_box | center_prior
            if not candidate.any():
                candidate[(flat_locations - center).pow(2).sum(1).argmin()] = True
            candidate_idx = torch.where(candidate)[0]
            if len(candidate_idx):
                candidate_ltrb = ltrb_all[candidate_idx]
                candidate_max_regress = candidate_ltrb.max(dim=1).values
                candidate_levels = flat_levels[candidate_idx].clamp_max(len(REGRESS_RANGES) - 1)
                lower = torch.tensor([REGRESS_RANGES[int(level.item())][0] for level in candidate_levels], device=device, dtype=candidate_max_regress.dtype)
                upper = torch.tensor([REGRESS_RANGES[int(level.item())][1] for level in candidate_levels], device=device, dtype=candidate_max_regress.dtype)
                range_keep = (candidate_max_regress >= lower) & (candidate_max_regress < upper)
                if range_keep.any():
                    candidate_idx = candidate_idx[range_keep]
            candidate_boxes = pred_boxes[b, candidate_idx]
            ious = box_iou_torch(candidate_boxes, norm_box[None]).squeeze(1).clamp(0.0, 1.0)
            cls_prob = pred_logits[b, candidate_idx, int(label)].sigmoid().clamp(1e-6, 1.0)
            center_region = (flat_locations[candidate_idx] - center).abs().amax(1) <= flat_strides[candidate_idx] * center_radius
            center_prior_cost = (~center_region).float() * 1e4
            # Manual BCE on probabilities (not logits) in fp32: F.binary_cross_entropy is
            # disallowed under autocast in recent PyTorch, and both inputs here are already
            # probabilities so binary_cross_entropy_with_logits does not apply directly.
            p = cls_prob.sqrt().clamp(1e-6, 1.0 - 1e-6).float()
            t = ious.clamp(1e-6, 1.0 - 1e-6).float()
            pairwise_cls_cost = -(t * torch.log(p) + (1.0 - t) * torch.log1p(-p))
            cost = pairwise_cls_cost + iou_weight * (1.0 - ious) + center_prior_cost
            top_k_limit = 15 if int(label.item()) in (SMALL_CLASSES | RARE_CLASSES) else 10
            top_k = min(top_k_limit, len(candidate_idx))
            dynamic_k = max(int(ious.topk(top_k).values.sum().item()), 1)
            selected_local = cost.topk(min(dynamic_k, len(cost)), largest=False).indices
            for local_index in selected_local.tolist():
                index = int(candidate_idx[local_index].item())
                value = float(cost[local_index].item())
                if index not in tentative or value < tentative[index][0]:
                    tentative[index] = (value, int(label.item()), norm_box, ltrb_all[index])
        for index, (_, label, norm_box, ltrb) in tentative.items():
            ltrb = ltrb.clamp_min(0.5)
            batch_indices.append(b)
            pos_indices.append(index)
            labels.append(label)
            boxes.append(norm_box)
            distances.append(ltrb)
    if not pos_indices:
        empty_long = torch.empty(0, dtype=torch.long, device=device)
        empty_box = torch.empty(0, 4, dtype=torch.float32, device=device)
        return empty_long, empty_long, empty_long, empty_box, empty_box
    return (
        torch.tensor(batch_indices, dtype=torch.long, device=device),
        torch.tensor(pos_indices, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
        torch.stack(boxes).to(device),
        torch.stack(distances).to(device),
    )


def quality_focal_loss(logits: Tensor, target: Tensor, class_weight: Tensor, gamma: float = 2.0) -> Tensor:
    prob = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    focal = (target - prob).abs().pow(gamma)
    weights = torch.ones_like(logits)
    weights = weights * class_weight.view(1, 1, -1)
    denom = (target > 0).sum().clamp_min(1.0)
    return (weights * focal * bce).sum() / denom


def distillation_cls_loss(student_outputs: List[Dict[str, Tensor]], teacher_outputs: List[Dict[str, Tensor]], temperature: float) -> Tensor:
    """Logit distillation from a frozen Hybrid teacher into the current model."""
    if not teacher_outputs:
        return student_outputs[0]["cls"].sum() * 0.0
    losses = []
    temp = max(float(temperature), 1e-3)
    for student, teacher in zip(student_outputs, teacher_outputs):
        s = student["cls"].float() / temp
        t = teacher["cls"].float().detach() / temp
        losses.append(F.binary_cross_entropy_with_logits(s, t.sigmoid(), reduction="mean") * (temp ** 2))
    return torch.stack(losses).mean() if losses else student_outputs[0]["cls"].sum() * 0.0


def pseudo_targets_from_predictions(
    predictions: List[Dict[str, np.ndarray]],
    image_ids: Sequence[str],
    args,
) -> List[Dict[str, Tensor]]:
    targets = []
    rare_small = RARE_CLASSES | SMALL_CLASSES
    for pred, image_id in zip(predictions, image_ids):
        boxes = pred["boxes"]
        scores = pred["scores"]
        labels = pred["labels"]
        if len(scores):
            keep = []
            for idx, (score, label) in enumerate(zip(scores, labels)):
                threshold = args.pseudo_score_thresh_rare if int(label) in rare_small else args.pseudo_score_thresh
                if float(score) >= threshold:
                    keep.append(idx)
            keep = np.asarray(keep, dtype=np.int64)
        else:
            keep = np.zeros((0,), dtype=np.int64)
        if len(keep) > args.pseudo_max_boxes:
            order = np.argsort(scores[keep])[::-1][: args.pseudo_max_boxes]
            keep = keep[order]
        targets.append({
            "boxes": torch.from_numpy(boxes[keep].astype(np.float32)) if len(keep) else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.from_numpy(labels[keep].astype(np.int64)) if len(keep) else torch.zeros((0,), dtype=torch.long),
            "image_id": str(image_id),
        })
    return targets


def build_unlabeled_loader(args):
    if not args.unlabeled_root:
        return None
    root = Path(args.unlabeled_root)
    if not root.exists():
        message = "[WARNING] semi-supervised bị tắt vì --unlabeled-root không tồn tại:"
        safe_print(message, root)
        return None
    dataset = UnlabeledCXRDataset(root, args.image_size, args.max_unlabeled_images, use_clahe=args.use_clahe)
    kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory and torch.cuda.is_available(),
        "collate_fn": unlabeled_collate_fn,
        "drop_last": True,
    }
    if args.num_workers > 0 and args.persistent_workers:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, batch_size=args.unlabeled_batch_size, shuffle=True, **kwargs)
    print(f"[SemiSupervised] unlabeled images={len(dataset)} batch={args.unlabeled_batch_size} burn_in={args.semi_burn_in_epochs}")
    return loader


def distribution_focal_loss(dist_logits: Tensor, target_dist: Tensor, strides: Sequence[int], pos_indices: Tensor, reg_max: int, kappa: Tensor, labels: Tensor, size: int) -> Tensor:
    if len(pos_indices) == 0:
        return dist_logits.sum() * 0.0
    level_sizes = [(size // s) * (size // s) for s in strides]
    boundaries = np.cumsum([0] + level_sizes).tolist()
    stride_by_pos = torch.empty_like(target_dist)
    for level, stride in enumerate(strides):
        mask = (pos_indices >= boundaries[level]) & (pos_indices < boundaries[level + 1])
        stride_by_pos[mask] = float(stride)
    target = (target_dist / stride_by_pos).clamp(0, reg_max - 1.0 - 1e-4)
    left = target.floor().long()
    right = (left + 1).clamp_max(reg_max - 1)
    wl = right.float() - target
    wr = target - left.float()
    logits = dist_logits.reshape(-1, reg_max)
    left_loss = F.cross_entropy(logits, left.reshape(-1), reduction="none").view(-1, 4)
    right_loss = F.cross_entropy(logits, right.reshape(-1), reduction="none").view(-1, 4)
    loss = (left_loss * wl + right_loss * wr).mean(1)
    return (loss * kappa[labels]).mean()


class HybridLoss(nn.Module):
    def __init__(self, args, stats: LossStats):
        super().__init__()
        self.args = args
        self.stats = stats
        self.register_buffer("wise_iou_mean", torch.tensor(1.0, device=stats.class_weight.device))

    def forward(self, outputs: List[Dict[str, Tensor]], targets: List[Dict[str, Tensor]], epoch: int = -1) -> Dict[str, Tensor]:
        cls, dist, cent, boxes = flatten_outputs(outputs, self.args.reg_max, self.args.image_size, self.args.strides)
        cls = cls.float()
        dist = dist.float()
        cent = cent.float()
        boxes = boxes.float()
        b_idx, p_idx, labels, target_boxes, target_dist = assign_targets(
            targets, cls.detach(), boxes.detach(), self.args.image_size, self.args.strides, cls.device,
        )
        if epoch >= 0 and epoch % LOG_EVERY_N_EPOCHS == 0:
            for class_id in sorted(SMALL_CLASSES | RARE_CLASSES):
                count = int((labels == class_id).sum().item()) if len(labels) else 0
                safe_print(f"  [PosCount] class={class_id}: {count}")
        cls_target = torch.zeros_like(cls, dtype=torch.float32)
        cent_target = torch.zeros_like(cent, dtype=torch.float32)
        if len(p_idx):
            pred_boxes = boxes[b_idx, p_idx]
            iou = box_iou_torch(pred_boxes, target_boxes).diag().detach().clamp(0.0, 1.0).to(torch.float32)
            quality = iou.clamp_min(self.args.min_quality_target)
            cls_target[b_idx, p_idx, labels] = quality
            cent_target[b_idx, p_idx] = quality
            gamma = self.stats.gamma[labels]
            wiou_loss = wise_iou_v3_loss(pred_boxes, target_boxes, gamma, self.wise_iou_mean)
            nwd_loss = nwd_loss_aligned(
                pred_boxes,
                target_boxes,
                labels=labels,
                constant=self.args.nwd_constant,
                small_boost=self.args.nwd_small_boost,
            )
            iou_loss = (
                wiou_loss
                + self.args.lambda_nwd * nwd_loss
            )
            pos_dist = dist[b_idx, p_idx]
            dfl = distribution_focal_loss(pos_dist, target_dist, self.args.strides, p_idx, self.args.reg_max, self.stats.kappa, labels, self.args.image_size)
            cent_bce = F.binary_cross_entropy_with_logits(cent[b_idx, p_idx], cent_target[b_idx, p_idx], reduction="none")
            cent_focal = (cent[b_idx, p_idx].sigmoid() - cent_target[b_idx, p_idx]).abs().pow(2.0)
            cent_loss = (cent_bce * cent_focal * self.stats.class_weight[labels]).mean()
            with torch.no_grad():
                pos_mask = torch.zeros(cls.shape[0], cls.shape[1], dtype=torch.bool, device=cls.device)
                pos_mask[b_idx, p_idx] = True
                neg_candidate_scores = cls.sigmoid().amax(dim=-1)
                neg_candidate_scores = neg_candidate_scores.masked_fill(pos_mask, -1.0)
                num_neg = min(int(len(p_idx) * self.args.neg_cent_ratio), neg_candidate_scores.numel())
                if num_neg > 0:
                    flat_scores = neg_candidate_scores.reshape(-1)
                    neg_flat_idx = flat_scores.topk(num_neg).indices
                    neg_b_idx = torch.div(neg_flat_idx, cls.shape[1], rounding_mode="floor")
                    neg_p_idx = neg_flat_idx % cls.shape[1]
            if num_neg > 0:
                cent_neg_target = torch.zeros(num_neg, device=cls.device)
                cent_neg_loss = F.binary_cross_entropy_with_logits(cent[neg_b_idx, neg_p_idx], cent_neg_target)
            else:
                cent_neg_loss = cent.sum() * 0.0
        else:
            wiou_loss = boxes.sum() * 0.0
            nwd_loss = boxes.sum() * 0.0
            iou_loss = boxes.sum() * 0.0
            dfl = dist.sum() * 0.0
            cent_loss = F.binary_cross_entropy_with_logits(cent, cent_target)
            cent_neg_loss = cent.sum() * 0.0
        cls_loss = quality_focal_loss(cls, cls_target, self.stats.class_weight)
        nf_loss = no_finding_max_loss(cls, cent, targets, self.args) if self.args.lambda_nf > 0 else cls.sum() * 0.0
        total = (
            self.args.lambda_cls * cls_loss
            + self.args.lambda_box * iou_loss
            + self.args.lambda_dfl * dfl
            + self.args.lambda_cent * cent_loss
            + self.args.lambda_nf * nf_loss
        )
        total = total + self.args.lambda_cent_neg * cent_neg_loss
        image_logits = outputs[0].get("image_cls") if outputs else None
        if image_logits is not None and self.args.lambda_aux_cls > 0:
            image_target = torch.zeros_like(image_logits, dtype=torch.float32)
            for batch_index, target in enumerate(targets):
                labels_in_image = target["labels"].to(image_logits.device).long()
                labels_in_image = labels_in_image[(labels_in_image >= 0) & (labels_in_image <= NO_FINDING_CLASS_ID)]
                if len(labels_in_image):
                    image_target[batch_index, labels_in_image.unique()] = 1.0
                else:
                    image_target[batch_index, NO_FINDING_CLASS_ID] = 1.0
            aux_bce = F.binary_cross_entropy_with_logits(image_logits.float(), image_target, reduction="none")
            aux_weights = torch.cat([
                self.stats.class_weight,
                self.stats.class_weight.new_tensor([1.0]),
            ]).view(1, -1)
            aux_loss = (aux_bce * aux_weights).mean()
            total = total + self.args.lambda_aux_cls * aux_loss
        else:
            aux_loss = cls.sum() * 0.0
        total = torch.nan_to_num(total, nan=0.0, posinf=1e4, neginf=0.0)
        return {
            "loss": total,
            "loss_cls": cls_loss.detach(),
            "loss_box": iou_loss.detach(),
            "loss_wiou": wiou_loss.detach(),
            "loss_nwd": nwd_loss.detach(),
            "loss_nf": nf_loss.detach(),
            "loss_box_total": iou_loss.detach(),
            "loss_dfl": dfl.detach(),
            "loss_cent": cent_loss.detach(),
            "loss_cent_neg": cent_neg_loss.detach(),
            "loss_aux_cls": aux_loss.detach(),
        }


class ModelEMA:
    """EMA with a warmup ramp: decay starts near 0 (fast tracking) and rises
    asymptotically toward the target decay as training progresses, instead of
    using a fixed high decay from step 0 (which makes EMA lag and then wobble
    once the raw model starts to plateau)."""

    def __init__(self, model: nn.Module, decay: float, warmup_steps: int = 2000):
        self.decay = decay
        self.warmup_steps = max(int(warmup_steps), 1)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    def current_decay(self) -> float:
        return self.decay * (1.0 - math.exp(-self.updates / self.warmup_steps))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.current_decay()
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if torch.is_floating_point(ema_value):
                ema_value.mul_(d).add_(model_value, alpha=1.0 - d)
            else:
                ema_value.copy_(model_value)

    def state_dict(self) -> Dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.module.state_dict().items()}

    def load_state_dict(self, state: Dict[str, Tensor], device: torch.device) -> None:
        self.module.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=False)


def freeze_backbone(model: nn.Module, freeze: bool) -> None:
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return
    for param in backbone.parameters():
        param.requires_grad_(not freeze)
    print(f"[BackboneFreeze] freeze={freeze} backbone_trainable={not freeze}")


def build_optimizer(model: nn.Module, args) -> torch.optim.Optimizer:
    backbone_params, other_params = [], []
    for name, param in model.named_parameters():
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            other_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.1, "weight_decay": args.weight_decay, "name": "backbone"},
            {"params": other_params, "lr": args.lr, "weight_decay": args.weight_decay, "name": "head"},
        ],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


class LossTracker:
    def __init__(self):
        self.history = defaultdict(list)

    def update(self, loss_dict: Dict[str, Tensor]) -> None:
        for key, value in loss_dict.items():
            if key == "loss" or key.startswith("_") or not torch.is_tensor(value):
                continue
            if value.numel() == 1:
                self.history[key].append(float(value.detach().cpu()))

    def report(self, epoch: int) -> None:
        keys = [
            ("loss_cls", "loss_cls"),
            ("loss_box", "loss_box"),
            ("loss_wiou", "loss_wiou"),
            ("loss_nwd", "loss_nwd"),
            ("loss_nf", "loss_nf"),
            ("loss_cent_neg", "loss_cent_neg"),
            ("loss_aux_cls", "loss_aux"),
        ]
        safe_print(f"[LossTracker] epoch={epoch} mean(last50) vs mean(prev50)")
        for key, label in keys:
            values = self.history.get(key, [])
            if not values:
                continue
            recent = values[-50:]
            previous = values[-100:-50]
            recent_mean = float(np.mean(recent))
            if previous:
                previous_mean = float(np.mean(previous))
                delta = recent_mean - previous_mean
                trend = "↓" if delta < -1e-4 else ("↑" if delta > 1e-4 else "→")
                safe_print(f"  {label:14s} prev50={previous_mean:.6f} last50={recent_mean:.6f} trend={trend}")
            else:
                safe_print(f"  {label:14s} prev50=NA last50={recent_mean:.6f} trend=→")
        self.history.clear()


def log_block_gates(model: nn.Module, epoch: int) -> None:
    safe_print(f"[BlockGates] epoch={epoch}")
    for name, module in model.named_modules():
        if isinstance(module, FAHG) and hasattr(module, "last_lambda"):
            value = module.last_lambda.detach().float().cpu()
            safe_print(f"  FAHG {name}: lambda={float(value.reshape(-1)[0]):.6f}")
        elif isinstance(module, BiFPNCell) and hasattr(module, "last_fusion_weights"):
            summary = {
                key: [round(float(v), 4) for v in value.detach().float().cpu().reshape(-1)]
                for key, value in module.last_fusion_weights.items()
            }
            safe_print(f"  BiFPNCell {name}: fusion_weights={summary}")


def apply_batch_multiscale(
    images: Tensor,
    masks: Tensor,
    targets: List[Dict[str, Tensor]],
    args,
    device: torch.device,
) -> Tuple[Tensor, Tensor, List[Dict[str, Tensor]], int]:
    base_size = int(args.image_size)
    if device.type != "cuda" or getattr(args, "smoke", False):
        return images, masks, targets, base_size
    if random.random() >= MULTISCALE_TRAIN_PROB:
        return images, masks, targets, base_size
    candidates = [size for size in TRAIN_SCALE_CHOICES if size % max(args.strides) == 0]
    if not candidates:
        return images, masks, targets, base_size
    size = int(random.choice(candidates))
    if size == base_size:
        return images, masks, targets, size
    if size >= 1024 and images.shape[0] > 3:
        # 1024^2 is the only scale likely to OOM on 16-24GB cards with this
        # backbone, so process only the first few samples for that batch.
        images = images[:3]
        masks = masks[:3]
        targets = targets[:3]
    images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
    masks = F.interpolate(masks, size=(size, size), mode="nearest")
    return images, masks, targets, size


@torch.no_grad()
def decode_predictions(outputs: List[Dict[str, Tensor]], args, conf: float) -> List[Dict[str, np.ndarray]]:
    cls, _, cent, boxes = flatten_outputs(outputs, args.reg_max, args.image_size, args.strides)
    image_logits = outputs[0].get("image_cls") if outputs else None
    scores_per_class = cls.sigmoid() * cent.sigmoid().unsqueeze(-1)
    if image_logits is not None and getattr(args, "use_image_gate", True):
        image_prob = image_logits[:, :NUM_CLASSES].sigmoid().clamp(1e-4, 1.0)
        gate = image_prob.pow(float(args.image_gate_power)).unsqueeze(1)
        scores_per_class = scores_per_class * gate
    results = []
    for b in range(cls.shape[0]):
        scores_flat = scores_per_class[b].reshape(-1)
        keep = scores_flat >= conf
        kept_flat = torch.where(keep)[0]
        scores = scores_flat[kept_flat]
        labels = (kept_flat % NUM_CLASSES).long()
        anchor_idx = torch.div(kept_flat, NUM_CLASSES, rounding_mode="floor")
        bboxes = boxes[b, anchor_idx]
        if len(scores) > args.pre_nms_topk:
            topk = scores.topk(args.pre_nms_topk).indices
            bboxes = bboxes[topk]
            scores = scores[topk]
            labels = labels[topk]
        if len(scores) and not args.soft_nms:
            kept_by_class = []
            for c in labels.unique():
                idx = torch.where(labels == c)[0]
                cls_kept = nms(bboxes[idx], scores[idx], class_nms_iou(args, int(c.item())))
                limit = MAX_DET_BY_CLASS.get(int(c.item()), len(cls_kept))
                if len(cls_kept) > limit:
                    order = scores[idx][cls_kept].argsort(descending=True)[:limit]
                    cls_kept = cls_kept[order]
                kept_by_class.append(idx[cls_kept])
            kept = torch.cat(kept_by_class) if kept_by_class else torch.empty(0, dtype=torch.long, device=bboxes.device)
            if len(kept):
                kept = kept[scores[kept].argsort(descending=True)[: args.max_det]]
            out_boxes = bboxes[kept].detach().cpu().numpy().astype(np.float32)
            out_scores = scores[kept].detach().cpu().numpy().astype(np.float32)
            out_labels = labels[kept].detach().cpu().numpy().astype(np.int64)
            for cls in np.unique(out_labels):
                idx = out_labels == cls
                out_scores[idx] = apply_temperature_to_scores(
                    out_scores[idx],
                    classwise_value(getattr(args, "per_class_temperatures", {}), int(cls), 1.0),
                )
            final_keep = np.asarray([
                score >= classwise_value(getattr(args, "per_class_thresholds", {}), int(label), args.final_score_thresh)
                for score, label in zip(out_scores, out_labels)
            ], dtype=bool)
            results.append({"boxes": out_boxes[final_keep], "scores": out_scores[final_keep], "labels": out_labels[final_keep]})
            continue
        final_boxes, final_scores, final_labels = [], [], []
        for c in labels.unique():
            idx = labels == c
            if args.soft_nms:
                kept = soft_nms(bboxes[idx], scores[idx], class_nms_iou(args, int(c.item())), args.score_thresh, args.soft_nms_sigma, args.max_det)
            else:
                kept = nms(bboxes[idx], scores[idx], class_nms_iou(args, int(c.item())))[: args.max_det]
            limit = MAX_DET_BY_CLASS.get(int(c.item()), len(kept))
            if len(kept) > limit:
                order = scores[idx][kept].argsort(descending=True)[:limit]
                kept = kept[order]
            final_boxes.append(bboxes[idx][kept])
            final_scores.append(scores[idx][kept])
            final_labels.append(labels[idx][kept])
        if final_boxes:
            out_boxes = torch.cat(final_boxes).detach().cpu().numpy().astype(np.float32)
            out_scores = torch.cat(final_scores).detach().cpu().numpy().astype(np.float32)
            out_labels = torch.cat(final_labels).detach().cpu().numpy().astype(np.int64)
            for cls in np.unique(out_labels):
                idx = out_labels == cls
                out_scores[idx] = apply_temperature_to_scores(
                    out_scores[idx],
                    classwise_value(getattr(args, "per_class_temperatures", {}), int(cls), 1.0),
                )
            order = np.argsort(out_scores)[::-1][: args.max_det]
            final_keep = np.asarray([
                score >= classwise_value(getattr(args, "per_class_thresholds", {}), int(label), args.final_score_thresh)
                for score, label in zip(out_scores[order], out_labels[order])
            ], dtype=bool)
            results.append({"boxes": out_boxes[order][final_keep], "scores": out_scores[order][final_keep], "labels": out_labels[order][final_keep]})
        else:
            results.append({"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)})
    return results


@torch.no_grad()
def predict_with_tta(model: nn.Module, images: Tensor, masks: Tensor, args) -> List[Dict[str, np.ndarray]]:
    preds = decode_predictions(model(images, masks), args, args.score_thresh)
    if not args.tta:
        return preds
    flip_preds = decode_predictions(model(torch.flip(images, dims=[3]), torch.flip(masks, dims=[3])), args, args.score_thresh)
    merged = []
    for base, flipped in zip(preds, flip_preds):
        boxes = [base["boxes"]]
        scores = [base["scores"]]
        labels = [base["labels"]]
        if len(flipped["boxes"]):
            flip_boxes = flipped["boxes"].copy()
            x1 = 1.0 - flip_boxes[:, 2].copy()
            x2 = 1.0 - flip_boxes[:, 0].copy()
            flip_boxes[:, 0], flip_boxes[:, 2] = x1, x2
            boxes.append(flip_boxes)
            scores.append(flipped["scores"])
            labels.append(flipped["labels"])
        all_boxes = np.concatenate(boxes, axis=0) if boxes else np.zeros((0, 4), np.float32)
        all_scores = np.concatenate(scores, axis=0) if scores else np.zeros(0, np.float32)
        all_labels = np.concatenate(labels, axis=0) if labels else np.zeros(0, np.int64)
        if len(all_scores):
            merged.append(fuse_prediction_boxes(all_boxes, all_scores, all_labels, args.tta_wbf_iou, args.max_det))
        else:
            merged.append({"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)})
    return merged


def classwise_value(value, cls: int, default: float) -> float:
    if isinstance(value, dict):
        return float(value.get(str(cls), value.get(cls, default)))
    return float(value)


def class_nms_iou(args, cls: int) -> float:
    return float(NMS_IOU_BY_CLASS.get(int(cls), args.nms_iou))


def fuse_prediction_boxes(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_thr, max_det: int) -> Dict[str, np.ndarray]:
    fused_boxes, fused_scores, fused_labels = [], [], []
    for cls in np.unique(labels):
        idxs = np.where(labels == cls)[0]
        order = idxs[np.argsort(scores[idxs])[::-1]]
        clusters: List[List[int]] = []
        cls_iou_thr = classwise_value(iou_thr, int(cls), 0.55)
        for idx in order.tolist():
            placed = False
            for cluster in clusters:
                reference = np.average(boxes[cluster], axis=0, weights=scores[cluster])
                if float(box_iou_np(boxes[idx:idx + 1], reference[None])[0, 0]) >= cls_iou_thr:
                    cluster.append(idx)
                    placed = True
                    break
            if not placed:
                clusters.append([idx])
        for cluster in clusters:
            weight = np.clip(scores[cluster], 1e-6, None)
            fused_boxes.append(np.average(boxes[cluster], axis=0, weights=weight))
            fused_scores.append(float(np.mean(scores[cluster])))
            fused_labels.append(int(cls))
    if not fused_scores:
        return {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)}
    fused_boxes_np = np.asarray(fused_boxes, dtype=np.float32)
    fused_scores_np = np.asarray(fused_scores, dtype=np.float32)
    fused_labels_np = np.asarray(fused_labels, dtype=np.int64)
    order = np.argsort(fused_scores_np)[::-1][:max_det]
    return {"boxes": fused_boxes_np[order], "scores": fused_scores_np[order], "labels": fused_labels_np[order]}


def average_precision(tp: np.ndarray, fp: np.ndarray, total_gt: int) -> float:
    if total_gt == 0:
        return float("nan")
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = np.concatenate(([0.0], tp / max(total_gt, 1), [1.0]))
    precision = np.concatenate(([0.0], tp / np.maximum(tp + fp, 1e-9), [0.0]))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    changes = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def apply_temperature_to_scores(scores: np.ndarray, temperature: float) -> np.ndarray:
    if len(scores) == 0:
        return scores
    temp = max(float(temperature), 1e-6)
    clipped = np.clip(scores.astype(np.float32), 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    return sigmoid_np(logits / temp).astype(np.float32)


def filter_predictions_by_calibration(predictions: Dict, thresholds: Dict[str, float], temperatures: Optional[Dict[str, float]] = None) -> Dict:
    out = {}
    temperatures = temperatures or {}
    for image_id, pred in predictions.items():
        boxes, scores, labels = pred["boxes"], pred["scores"].copy(), pred["labels"]
        keep = np.ones(len(scores), dtype=bool)
        for cls in range(NUM_CLASSES):
            idx = labels == cls
            if not np.any(idx):
                continue
            key = str(cls)
            scores[idx] = apply_temperature_to_scores(scores[idx], temperatures.get(key, 1.0))
            keep[idx] = scores[idx] >= float(thresholds.get(key, 0.01))
        out[image_id] = {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}
    return out


def f1_at_iou_for_class(predictions: Dict, ground_truth: Dict, cls: int, iou_thr: float = 0.50) -> float:
    candidates, gt_total = [], 0
    matched = defaultdict(set)
    for image_id, gt in ground_truth.items():
        gt_idx = np.where(gt["labels"] == cls)[0]
        gt_total += len(gt_idx)
        pred = predictions.get(image_id, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0)})
        for idx in np.where(pred["labels"] == cls)[0]:
            candidates.append((float(pred["scores"][idx]), image_id, pred["boxes"][idx], gt_idx))
    candidates.sort(key=lambda x: x[0], reverse=True)
    tp, fp = 0, 0
    for _, image_id, box, gt_idx in candidates:
        hit = False
        if len(gt_idx):
            gt_boxes = ground_truth[image_id]["boxes"][gt_idx]
            ious = box_iou_np(np.asarray(box)[None], gt_boxes)[0]
            best = int(np.argmax(ious))
            gt_original = int(gt_idx[best])
            if ious[best] >= iou_thr and gt_original not in matched[image_id]:
                matched[image_id].add(gt_original)
                hit = True
        tp += int(hit)
        fp += int(not hit)
    fn = max(gt_total - tp, 0)
    return (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-9)


def tune_validation_calibration(predictions: Dict, ground_truth: Dict, args) -> Dict:
    threshold_grid = [0.005, 0.008, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25]
    temperature_grid = [0.75, 1.0, 1.25, 1.5, 2.0]
    thresholds, temperatures, wbf_iou = {}, {}, {}
    for cls in range(NUM_CLASSES):
        best = (-1.0, args.final_score_thresh, 1.0)
        for temp in temperature_grid:
            for thr in threshold_grid:
                filtered = filter_predictions_by_calibration(predictions, {str(cls): thr}, {str(cls): temp})
                score = f1_at_iou_for_class(filtered, ground_truth, cls, 0.50)
                if score > best[0]:
                    best = (score, thr, temp)
        thresholds[str(cls)] = float(best[1])
        temperatures[str(cls)] = float(best[2])
        wbf_iou[str(cls)] = float(NMS_IOU_BY_CLASS.get(cls, classwise_value(getattr(args, "tta_wbf_iou", {}), cls, 0.55)))
    calibrated = filter_predictions_by_calibration(predictions, thresholds, temperatures)
    map50, _ = evaluate_ap_at_iou(calibrated, ground_truth, 0.50)
    map40, _ = evaluate_ap_at_iou(calibrated, ground_truth, 0.40)
    coco_maps = [evaluate_ap_at_iou(calibrated, ground_truth, x / 100.0)[0] for x in range(50, 100, 5)]
    return {
        "thresholds": thresholds,
        "temperatures": temperatures,
        "wbf_iou": wbf_iou,
        "mAP40": map40,
        "mAP50": map50,
        "mAP50_95": float(np.mean(coco_maps)) if coco_maps else 0.0,
    }


def collect_hard_negative_ids(predictions: Dict, ground_truth: Dict, limit: int = 512) -> List[str]:
    rows = []
    for image_id, pred in predictions.items():
        gt = ground_truth.get(image_id, {"boxes": np.zeros((0, 4)), "labels": np.zeros(0)})
        fp_score = 0.0
        for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
            gt_idx = np.where(gt["labels"] == label)[0]
            best_iou = 0.0
            if len(gt_idx):
                best_iou = float(box_iou_np(np.asarray(box)[None], gt["boxes"][gt_idx])[0].max())
            if best_iou < 0.40:
                fp_score += float(score)
        if fp_score > 0:
            rows.append((fp_score, str(image_id)))
    rows.sort(reverse=True)
    return [image_id for _, image_id in rows[:limit]]


def collect_hard_negative_classes(predictions: Dict, ground_truth: Dict) -> List[int]:
    class_fp = defaultdict(float)
    for image_id, pred in predictions.items():
        gt = ground_truth.get(image_id, {"boxes": np.zeros((0, 4)), "labels": np.zeros(0)})
        for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
            gt_idx = np.where(gt["labels"] == label)[0]
            best_iou = 0.0
            if len(gt_idx):
                best_iou = float(box_iou_np(np.asarray(box)[None], gt["boxes"][gt_idx])[0].max())
            if best_iou < 0.40:
                class_fp[int(label)] += float(score)
    ranked = sorted(class_fp.items(), key=lambda item: item[1], reverse=True)
    return [int(cls) for cls, _ in ranked[:5]]


def soft_nms(boxes: Tensor, scores: Tensor, iou_thr: float, score_thr: float, sigma: float = 0.5, max_det: int = 200) -> Tensor:
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    boxes_work = boxes.clone()
    scores_work = scores.clone()
    indices = torch.arange(boxes.shape[0], device=boxes.device)
    keep = []
    while boxes_work.numel() and len(keep) < max_det:
        best = int(torch.argmax(scores_work).item())
        best_score = scores_work[best]
        if best_score < score_thr:
            break
        keep.append(indices[best])
        best_box = boxes_work[best:best + 1]
        remain = torch.arange(boxes_work.shape[0], device=boxes.device) != best
        boxes_work = boxes_work[remain]
        scores_work = scores_work[remain]
        indices = indices[remain]
        if boxes_work.numel() == 0:
            break
        ious = box_iou_torch(boxes_work, best_box).squeeze(1)
        scores_work = scores_work * torch.exp(-(ious * ious) / sigma)
    return torch.stack(keep) if keep else torch.empty(0, dtype=torch.long, device=boxes.device)


def evaluate_ap_at_iou(predictions: Dict, ground_truth: Dict, iou_thr: float) -> Tuple[float, Dict[str, Dict]]:
    per_class = {}
    for cls in range(NUM_CLASSES):
        candidates, gt_total = [], 0
        matched = defaultdict(set)
        for image_id, gt in ground_truth.items():
            gt_idx = np.where(gt["labels"] == cls)[0]
            gt_total += len(gt_idx)
            pred = predictions.get(image_id, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0)})
            pred_idx = np.where(pred["labels"] == cls)[0]
            for i in pred_idx:
                candidates.append((float(pred["scores"][i]), image_id, pred["boxes"][i], gt_idx))
        candidates.sort(key=lambda x: x[0], reverse=True)
        tp, fp = [], []
        for _, image_id, box, gt_idx in candidates:
            ok = 0
            if len(gt_idx):
                gt_boxes = ground_truth[image_id]["boxes"][gt_idx]
                ious = box_iou_np(np.asarray(box)[None], gt_boxes)[0]
                best = int(np.argmax(ious))
                gt_original = int(gt_idx[best])
                if ious[best] >= iou_thr and gt_original not in matched[image_id]:
                    matched[image_id].add(gt_original)
                    ok = 1
            tp.append(ok)
            fp.append(1 - ok)
        per_class[str(cls)] = {
            "class_name": CLASS_NAMES[cls],
            "ap": average_precision(np.asarray(tp), np.asarray(fp), gt_total),
            "gt": gt_total,
            "pred": len(candidates),
        }
    valid = [v["ap"] for v in per_class.values() if not math.isnan(v["ap"])]
    return float(np.mean(valid)) if valid else 0.0, per_class


def mean_ap_excluding(per_class: Dict[str, Dict], exclude: set) -> float:
    valid = [v["ap"] for k, v in per_class.items() if int(k) not in exclude and not math.isnan(v["ap"])]
    return float(np.mean(valid)) if valid else 0.0


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, args, device: torch.device, max_steps: int = 0) -> Dict:
    model.eval()
    predictions, ground_truth = {}, {}
    pred_count, score_sum, score_max = 0, 0.0, 0.0
    for step, (images, masks, targets) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            preds = predict_with_tta(model, images, masks, args)
        for pred, target in zip(preds, targets):
            image_id = target["image_id"]
            predictions[image_id] = pred
            pred_count += int(len(pred["scores"]))
            if len(pred["scores"]):
                score_sum += float(pred["scores"].sum())
                score_max = max(score_max, float(pred["scores"].max()))
            ground_truth[image_id] = {
                "boxes": target["boxes"].numpy().astype(np.float32),
                "labels": target["labels"].numpy().astype(np.int64),
            }
    map40, per_class40 = evaluate_ap_at_iou(predictions, ground_truth, 0.40)
    rare_exclude = set(getattr(args, "rare_eval_exclude_classes", set()))
    map40_no_rare = mean_ap_excluding(per_class40, rare_exclude)
    map50, per_class50 = evaluate_ap_at_iou(predictions, ground_truth, 0.50)
    map50_no_rare = mean_ap_excluding(per_class50, rare_exclude)
    coco_thresholds = [x / 100.0 for x in range(50, 100, 5)]
    coco_results = [evaluate_ap_at_iou(predictions, ground_truth, thr) for thr in coco_thresholds]
    coco_maps = [m for m, _ in coco_results]
    coco_maps_no_rare = [mean_ap_excluding(pc, rare_exclude) for _, pc in coco_results]
    per_class = {}
    for cls in range(NUM_CLASSES):
        key = str(cls)
        per_class[key] = {
            "class_name": CLASS_NAMES[cls],
            "ap40": per_class40[key]["ap"],
            "ap50": per_class50[key]["ap"],
            "gt": per_class50[key]["gt"],
            "pred": per_class50[key]["pred"],
        }
    small_ap50 = {
        str(cls): per_class[str(cls)]["ap50"]
        for cls in sorted(SMALL_CLASSES)
        if not math.isnan(per_class[str(cls)]["ap50"])
    }
    small_ap50 = {
        str(cls): per_class[str(cls)]["ap50"]
        for cls in sorted(SMALL_CLASSES)
        if not math.isnan(per_class[str(cls)]["ap50"])
    }
    images_seen = max(len(ground_truth), 1)
    avg_preds = pred_count / images_seen
    avg_score = score_sum / max(pred_count, 1)
    print(f"eval debug: images={len(ground_truth)} preds={pred_count} avg_preds={avg_preds:.2f} avg_score={avg_score:.4f} max_score={score_max:.4f}")
    result = {
        "mAP40": map40,
        "mAP50": map50,
        "mAP50_95": float(np.mean(coco_maps)) if coco_maps else 0.0,
        "mAP40_no_rare": map40_no_rare,
        "mAP50_no_rare": map50_no_rare,
        "mAP50_95_no_rare": float(np.mean(coco_maps_no_rare)) if coco_maps_no_rare else 0.0,
        "excluded_classes": sorted(rare_exclude),
        "small_mAP50": float(np.mean(list(small_ap50.values()))) if small_ap50 else 0.0,
        "small_class_AP50": small_ap50,
        "pred_count": pred_count,
        "avg_preds_per_image": avg_preds,
        "avg_score": avg_score,
        "max_score": score_max,
        "per_class": per_class,
    }
    if getattr(args, "auto_calibrate", False) and len(ground_truth):
        calibration = tune_validation_calibration(predictions, ground_truth, args)
        result["auto_calibration"] = calibration
        if calibration["mAP50"] >= result["mAP50"]:
            result["calibrated_mAP40"] = calibration["mAP40"]
            result["calibrated_mAP50"] = calibration["mAP50"]
            result["calibrated_mAP50_95"] = calibration["mAP50_95"]
    if getattr(args, "hard_negative_mining", False):
        result["hard_negative_ids"] = collect_hard_negative_ids(predictions, ground_truth, args.hard_negative_limit)
        result["hard_negative_classes"] = collect_hard_negative_classes(predictions, ground_truth)
    return result


def load_model_for_eval(checkpoint_path: Path, args, device: torch.device) -> nn.Module:
    """Build a fresh model from current args and load a trained checkpoint into it.

    Prefers the EMA weights saved in the checkpoint (what evaluate() and
    best.pt selection were based on during training) and falls back to the
    raw model weights if no EMA snapshot was saved.
    """
    model = HybridCXRDetector(args).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ema_state = ckpt.get("ema")
    state = ema_state if ema_state is not None else ckpt["model"]
    report_load_state(model, state, str(checkpoint_path), min_loaded_ratio=0.90)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    return model


@torch.no_grad()
def ensemble_evaluate(model_paths: Sequence[Path], loader: DataLoader, args, device: torch.device, max_steps: int = 0) -> Dict:
    """Cross-model ensemble: run every checkpoint (each optionally with its own
    flip-TTA) on the same batch, then WBF-fuse all of their boxes together per
    image before scoring mAP. This is the single highest-leverage lever in the
    VinDr-CXR literature for pushing mAP past what any one model reaches alone
    (every top Kaggle VinBigData solution is a multi-model WBF ensemble, not a
    single network)."""
    print(f"[Ensemble] loading {len(model_paths)} checkpoints: {[str(p) for p in model_paths]}")
    models = [load_model_for_eval(Path(p), args, device) for p in model_paths]
    predictions, ground_truth = {}, {}
    pred_count, score_sum, score_max = 0, 0.0, 0.0
    for step, (images, masks, targets) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if args.channels_last and device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        per_model_preds = []
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            for model in models:
                per_model_preds.append(predict_with_tta(model, images, masks, args))
        for i, target in enumerate(targets):
            image_id = target["image_id"]
            boxes_list = [p[i]["boxes"] for p in per_model_preds if len(p[i]["boxes"])]
            scores_list = [p[i]["scores"] for p in per_model_preds if len(p[i]["scores"])]
            labels_list = [p[i]["labels"] for p in per_model_preds if len(p[i]["labels"])]
            if scores_list:
                all_boxes = np.concatenate(boxes_list, axis=0)
                all_scores = np.concatenate(scores_list, axis=0)
                all_labels = np.concatenate(labels_list, axis=0)
                pred = fuse_prediction_boxes(all_boxes, all_scores, all_labels, args.tta_wbf_iou, args.max_det)
            else:
                pred = {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)}
            predictions[image_id] = pred
            pred_count += int(len(pred["scores"]))
            if len(pred["scores"]):
                score_sum += float(pred["scores"].sum())
                score_max = max(score_max, float(pred["scores"].max()))
            ground_truth[image_id] = {
                "boxes": target["boxes"].numpy().astype(np.float32),
                "labels": target["labels"].numpy().astype(np.int64),
            }
    map40, per_class40 = evaluate_ap_at_iou(predictions, ground_truth, 0.40)
    rare_exclude = set(getattr(args, "rare_eval_exclude_classes", set()))
    map40_no_rare = mean_ap_excluding(per_class40, rare_exclude)
    map50, per_class50 = evaluate_ap_at_iou(predictions, ground_truth, 0.50)
    map50_no_rare = mean_ap_excluding(per_class50, rare_exclude)
    coco_thresholds = [x / 100.0 for x in range(50, 100, 5)]
    coco_results = [evaluate_ap_at_iou(predictions, ground_truth, thr) for thr in coco_thresholds]
    coco_maps = [m for m, _ in coco_results]
    coco_maps_no_rare = [mean_ap_excluding(pc, rare_exclude) for _, pc in coco_results]
    per_class = {}
    for cls in range(NUM_CLASSES):
        key = str(cls)
        per_class[key] = {
            "class_name": CLASS_NAMES[cls],
            "ap40": per_class40[key]["ap"],
            "ap50": per_class50[key]["ap"],
            "gt": per_class50[key]["gt"],
            "pred": per_class50[key]["pred"],
        }
    small_ap50 = {
        str(cls): per_class[str(cls)]["ap50"]
        for cls in sorted(SMALL_CLASSES)
        if not math.isnan(per_class[str(cls)]["ap50"])
    }
    images_seen = max(len(ground_truth), 1)
    print(f"[Ensemble] eval debug: images={images_seen} preds={pred_count} avg_preds={pred_count/images_seen:.2f} "
          f"avg_score={score_sum/max(pred_count,1):.4f} max_score={score_max:.4f}")
    return {
        "mAP40": map40,
        "mAP50": map50,
        "mAP50_95": float(np.mean(coco_maps)) if coco_maps else 0.0,
        "mAP40_no_rare": map40_no_rare,
        "mAP50_no_rare": map50_no_rare,
        "mAP50_95_no_rare": float(np.mean(coco_maps_no_rare)) if coco_maps_no_rare else 0.0,
        "excluded_classes": sorted(rare_exclude),
        "small_mAP50": float(np.mean(list(small_ap50.values()))) if small_ap50 else 0.0,
        "small_class_AP50": small_ap50,
        "pred_count": pred_count,
        "checkpoints": [str(p) for p in model_paths],
        "per_class": per_class,
    }


def existing_path(path_like: object) -> Optional[Path]:
    if not path_like:
        return None
    path = Path(path_like)
    return path if path.exists() else None


def load_external_predictors(args, device: torch.device) -> List[Tuple[str, object, object]]:
    """Load fine-tuned external detectors for mixed WBF.

    Raw COCO checkpoints are intentionally not accepted here: they have the
    wrong 80-class label space. These paths must point to VinDr-fine-tuned
    outputs created by --stage train-external.
    """
    predictors: List[Tuple[str, object, object]] = []
    yolo_path = existing_path(args.external_ensemble_yolo)
    yolo11_path = existing_path(getattr(args, "external_ensemble_yolo11", None))
    rtdetr_path = existing_path(args.external_ensemble_rtdetr)
    deformable_path = existing_path(args.external_ensemble_deformable)
    fasterrcnn_path = existing_path(args.external_ensemble_fasterrcnn)

    if yolo_path or yolo11_path or rtdetr_path:
        try:
            from ultralytics import YOLO, RTDETR
            if yolo_path:
                predictors.append(("ultralytics_yolov10l", YOLO(str(yolo_path)), yolo_path))
            if yolo11_path:
                predictors.append(("ultralytics_yolo11l", YOLO(str(yolo11_path)), yolo11_path))
            if rtdetr_path:
                predictors.append(("ultralytics_rtdetr", RTDETR(str(rtdetr_path)), rtdetr_path))
        except Exception as exc:
            print(f"[ExternalEnsemble] skipping Ultralytics detectors: {exc}")

    if deformable_path:
        try:
            from transformers import AutoImageProcessor, DeformableDetrForObjectDetection
            processor = AutoImageProcessor.from_pretrained(str(deformable_path))
            model = DeformableDetrForObjectDetection.from_pretrained(str(deformable_path)).to(device)
            model.eval()
            predictors.append(("deformable_detr", model, processor))
        except Exception as exc:
            print(f"[ExternalEnsemble] skipping Deformable DETR: {exc}")

    if fasterrcnn_path:
        try:
            model = build_fasterrcnn_external_model(args, pretrained=False).to(device)
            ckpt = torch.load(fasterrcnn_path, map_location=device, weights_only=False)
            state = ckpt.get("model", ckpt)
            report_load_state(model, state, str(fasterrcnn_path), min_loaded_ratio=0.85)
            model.eval()
            predictors.append(("fasterrcnn_fpn", model, fasterrcnn_path))
        except Exception as exc:
            print(f"[ExternalEnsemble] skipping Faster R-CNN FPN: {exc}")

    if predictors:
        print(f"[ExternalEnsemble] loaded {[name for name, _, _ in predictors]}")
    return predictors


def load_ensemble_calibration(args) -> Dict:
    config = {
        "model_weights": {},
        "temperatures": {},
        "thresholds": {},
        "wbf_iou": {},
    }
    path = args.ensemble_calibration
    if path and Path(path).exists():
        loaded = read_json(Path(path), {})
        for key in config:
            if isinstance(loaded.get(key), dict):
                config[key].update(loaded[key])
    for cls in range(NUM_CLASSES):
        key = str(cls)
        config["thresholds"].setdefault(key, args.external_score_thresh)
        config["wbf_iou"].setdefault(key, args.tta_wbf_iou)
    return config


def write_default_ensemble_calibration(path: Path, hybrid_count: int) -> None:
    if path.exists():
        return
    thresholds = {}
    wbf_iou = {}
    for cls in range(NUM_CLASSES):
        thresholds[str(cls)] = 0.0008 if cls in RARE_CLASSES or cls in SMALL_CLASSES else 0.0015
        wbf_iou[str(cls)] = 0.50 if cls in SMALL_CLASSES else 0.55
    model_weights = {
        **{f"hybrid_{idx}": 1.0 for idx in range(hybrid_count)},
        "ultralytics_yolov10l": 0.95,
        "ultralytics_yolo11l": 0.95,
        "ultralytics_rtdetr": 1.0,
        "deformable_detr": 1.0,
        "fasterrcnn_fpn": 0.9,
    }
    temperatures = {
        name: {"default": 1.15}
        for name in model_weights
    }
    write_json(path, {
        "note": "Default CXR calibration prior. Replace with validation-fitted values when available.",
        "model_weights": model_weights,
        "temperatures": temperatures,
        "thresholds": thresholds,
        "wbf_iou": wbf_iou,
    })


def calibrate_predictions(preds: List[Dict[str, np.ndarray]], model_name: str, calibration: Dict) -> List[Dict[str, np.ndarray]]:
    model_weight = float(calibration.get("model_weights", {}).get(model_name, 1.0))
    temperatures = calibration.get("temperatures", {}).get(model_name, {})
    thresholds = calibration.get("thresholds", {})
    calibrated = []
    for pred in preds:
        boxes, scores, labels = pred["boxes"], pred["scores"].copy(), pred["labels"]
        keep = np.ones(len(scores), dtype=bool)
        for idx, label in enumerate(labels):
            key = str(int(label))
            temp = float(temperatures.get(key, temperatures.get("default", 1.0)))
            if temp > 0:
                score = float(np.clip(scores[idx], 1e-6, 1.0 - 1e-6))
                logit = math.log(score / (1.0 - score))
                scores[idx] = 1.0 / (1.0 + math.exp(-logit / temp))
            scores[idx] *= model_weight
            keep[idx] = scores[idx] >= float(thresholds.get(key, 0.001))
        calibrated.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
    return calibrated


@torch.no_grad()
def predict_ultralytics_batch(model, targets: List[Dict], args, device: torch.device, raw_images: Optional[List[np.ndarray]] = None) -> List[Dict[str, np.ndarray]]:
    source = raw_images if raw_images is not None else [str(find_image(args.data_root, target["image_id"])) for target in targets]
    results = model.predict(
        source=source,
        imgsz=args.image_size,
        conf=args.external_score_thresh,
        iou=args.nms_iou,
        max_det=args.max_det,
        device=0 if device.type == "cuda" else "cpu",
        verbose=False,
    )
    preds = []
    for result in results:
        if result.boxes is None or len(result.boxes) == 0:
            preds.append({"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)})
            continue
        boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        h, w = result.orig_shape[:2]
        boxes[:, [0, 2]] /= max(float(w), 1.0)
        boxes[:, [1, 3]] /= max(float(h), 1.0)
        scores = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
        labels = result.boxes.cls.detach().cpu().numpy().astype(np.int64)
        keep = (labels >= 0) & (labels < NUM_CLASSES) & (scores >= args.external_score_thresh)
        preds.append({"boxes": np.clip(boxes[keep], 0.0, 1.0), "scores": scores[keep], "labels": labels[keep]})
    return preds


def resolve_raw_data_root(args) -> Path:
    root = Path(getattr(args, "raw_data_root", PROJECT_ROOT / "data"))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if root.exists():
        return root
    manifest = read_json(Path(args.data_root) / "prepare_manifest.json", {})
    manifest_source = manifest.get("source")
    if manifest_source:
        source_root = Path(manifest_source)
        if not source_root.is_absolute():
            source_root = PROJECT_ROOT / source_root
        if source_root.exists():
            print(f"[SAHI] using raw source from prepare_manifest.json: {source_root}")
            return source_root
    print(f"[SAHI] WARNING: raw data root not found: {root}; falling back to prepared data_root={args.data_root}")
    return args.data_root


def load_ultralytics_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    gray = read_cxr(path)
    image8 = (np.clip(gray, 0.0, 1.0) * 255).astype(np.uint8)
    return cv2.cvtColor(image8, cv2.COLOR_GRAY2BGR)


def slice_starts(length: int, slice_size: int, overlap: float) -> List[int]:
    if length <= slice_size:
        return [0]
    step = max(1, int(round(slice_size * (1.0 - overlap))))
    starts = list(range(0, max(length - slice_size + 1, 1), step))
    last = max(length - slice_size, 0)
    if starts[-1] != last:
        starts.append(last)
    return starts


@torch.no_grad()
def predict_sahi_batch(model, targets: List[Dict], args, device: torch.device, slice_size: int, overlap: float) -> List[Dict[str, np.ndarray]]:
    raw_root = resolve_raw_data_root(args)
    slice_size = max(int(slice_size), 128)
    overlap = float(np.clip(overlap, 0.0, 0.8))
    preds = []
    for target in targets:
        image_path = find_image(raw_root, target["image_id"])
        image = load_ultralytics_image(image_path)
        h, w = image.shape[:2]
        meta = letterbox_meta_from_shape(h, w, args.image_size)
        crop_size = min(slice_size, max(h, w))
        y_starts = slice_starts(h, min(crop_size, h), overlap)
        x_starts = slice_starts(w, min(crop_size, w), overlap)
        crops, offsets = [], []
        for y0 in y_starts:
            for x0 in x_starts:
                y1 = min(y0 + crop_size, h)
                x1 = min(x0 + crop_size, w)
                crops.append(image[y0:y1, x0:x1])
                offsets.append((x0, y0))
        results = model.predict(
            source=crops,
            imgsz=args.image_size,
            conf=args.external_score_thresh,
            iou=args.nms_iou,
            max_det=args.max_det,
            device=0 if device.type == "cuda" else "cpu",
            verbose=False,
        )
        boxes_all, scores_all, labels_all = [], [], []
        for result, (x0, y0) in zip(results, offsets):
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            boxes[:, [0, 2]] += float(x0)
            boxes[:, [1, 3]] += float(y0)
            scores = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
            labels = result.boxes.cls.detach().cpu().numpy().astype(np.int64)
            keep = (labels >= 0) & (labels < NUM_CLASSES) & (scores >= args.external_score_thresh)
            if np.any(keep):
                letterboxed, valid = transform_boxes(boxes[keep], meta, args.image_size)
                if np.any(valid):
                    boxes_all.append(letterboxed)
                    scores_all.append(scores[keep][valid])
                    labels_all.append(labels[keep][valid])
        if not scores_all:
            preds.append({"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)})
            continue
        preds.append(fuse_prediction_boxes(
            np.concatenate(boxes_all, axis=0),
            np.concatenate(scores_all, axis=0),
            np.concatenate(labels_all, axis=0),
            args.sahi_fuse_iou,
            args.max_det,
        ))
    return preds


@torch.no_grad()
def predict_deformable_detr_batch(model, processor, images: Tensor, args, device: torch.device) -> List[Dict[str, np.ndarray]]:
    images_np = (images[:, 0].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    rgb = [np.repeat(image[..., None], 3, axis=2) for image in images_np]
    encoded = processor(images=rgb, return_tensors="pt")
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
        outputs = model(**encoded)
    target_sizes = torch.full((len(rgb), 2), args.image_size, dtype=torch.long, device=device)
    processed = processor.post_process_object_detection(
        outputs,
        threshold=args.external_score_thresh,
        target_sizes=target_sizes,
    )
    preds = []
    for item in processed:
        boxes = item["boxes"].detach().cpu().numpy().astype(np.float32) / float(args.image_size)
        scores = item["scores"].detach().cpu().numpy().astype(np.float32)
        labels = item["labels"].detach().cpu().numpy().astype(np.int64)
        keep = (labels >= 0) & (labels < NUM_CLASSES) & (scores >= args.external_score_thresh)
        order = np.argsort(scores[keep])[::-1][: args.max_det] if np.any(keep) else []
        preds.append({
            "boxes": np.clip(boxes[keep][order], 0.0, 1.0).astype(np.float32),
            "scores": scores[keep][order].astype(np.float32),
            "labels": labels[keep][order].astype(np.int64),
        })
    return preds


@torch.no_grad()
def predict_fasterrcnn_batch(model: nn.Module, images: Tensor, args, device: torch.device) -> List[Dict[str, np.ndarray]]:
    batch = images.to(device, non_blocking=True).float()
    batch = batch.repeat(1, 3, 1, 1)
    outputs = model([img for img in batch])
    preds = []
    for out in outputs:
        boxes = out["boxes"].detach().cpu().numpy().astype(np.float32) / float(args.image_size)
        scores = out["scores"].detach().cpu().numpy().astype(np.float32)
        labels = out["labels"].detach().cpu().numpy().astype(np.int64) - 1
        keep = (labels >= 0) & (labels < NUM_CLASSES) & (scores >= args.external_score_thresh)
        order = np.argsort(scores[keep])[::-1][: args.max_det] if np.any(keep) else []
        preds.append({
            "boxes": np.clip(boxes[keep][order], 0.0, 1.0).astype(np.float32),
            "scores": scores[keep][order].astype(np.float32),
            "labels": labels[keep][order].astype(np.int64),
        })
    return preds


@torch.no_grad()
def mixed_ensemble_evaluate(
    hybrid_paths: Sequence[Path],
    loader: DataLoader,
    args,
    device: torch.device,
    max_steps: int = 0,
) -> Dict:
    """WBF over Hybrid checkpoints + fine-tuned YOLOv10-L/RT-DETR-L/Deformable DETR."""
    hybrid_models = [load_model_for_eval(Path(p), args, device) for p in hybrid_paths]
    external_predictors = load_external_predictors(args, device)
    calibration = load_ensemble_calibration(args)
    if not hybrid_models and not external_predictors:
        raise ValueError("mixed ensemble needs at least one Hybrid checkpoint or one fine-tuned external detector")
    predictions, ground_truth = {}, {}
    pred_count, score_sum, score_max = 0, 0.0, 0.0
    for step, (images, masks, targets) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        images_gpu = images.to(device, non_blocking=True)
        masks_gpu = masks.to(device, non_blocking=True)
        if args.channels_last and device.type == "cuda":
            images_gpu = images_gpu.to(memory_format=torch.channels_last)

        per_model_preds = []
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            for model_idx, model in enumerate(hybrid_models):
                name = f"hybrid_{model_idx}"
                per_model_preds.append(calibrate_predictions(predict_with_tta(model, images_gpu, masks_gpu, args), name, calibration))
        for kind, model, aux in external_predictors:
            if kind.startswith("ultralytics"):
                per_model_preds.append(calibrate_predictions(predict_ultralytics_batch(model, targets, args, device), kind, calibration))
            elif kind == "deformable_detr":
                per_model_preds.append(calibrate_predictions(predict_deformable_detr_batch(model, aux, images, args, device), kind, calibration))
            elif kind == "fasterrcnn_fpn":
                per_model_preds.append(calibrate_predictions(predict_fasterrcnn_batch(model, images, args, device), kind, calibration))

        for i, target in enumerate(targets):
            image_id = target["image_id"]
            boxes_list = [p[i]["boxes"] for p in per_model_preds if len(p[i]["boxes"])]
            scores_list = [p[i]["scores"] for p in per_model_preds if len(p[i]["scores"])]
            labels_list = [p[i]["labels"] for p in per_model_preds if len(p[i]["labels"])]
            if scores_list:
                pred = fuse_prediction_boxes(
                    np.concatenate(boxes_list, axis=0),
                    np.concatenate(scores_list, axis=0),
                    np.concatenate(labels_list, axis=0),
                    calibration.get("wbf_iou", args.tta_wbf_iou),
                    args.max_det,
                )
            else:
                pred = {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)}
            predictions[image_id] = pred
            pred_count += int(len(pred["scores"]))
            if len(pred["scores"]):
                score_sum += float(pred["scores"].sum())
                score_max = max(score_max, float(pred["scores"].max()))
            ground_truth[image_id] = {
                "boxes": target["boxes"].numpy().astype(np.float32),
                "labels": target["labels"].numpy().astype(np.int64),
            }

    map40, per_class40 = evaluate_ap_at_iou(predictions, ground_truth, 0.40)
    rare_exclude = set(getattr(args, "rare_eval_exclude_classes", set()))
    map40_no_rare = mean_ap_excluding(per_class40, rare_exclude)
    map50, per_class50 = evaluate_ap_at_iou(predictions, ground_truth, 0.50)
    map50_no_rare = mean_ap_excluding(per_class50, rare_exclude)
    coco_results = [evaluate_ap_at_iou(predictions, ground_truth, x / 100.0) for x in range(50, 100, 5)]
    coco_maps = [m for m, _ in coco_results]
    coco_maps_no_rare = [mean_ap_excluding(pc, rare_exclude) for _, pc in coco_results]
    per_class = {
        str(cls): {
            "class_name": CLASS_NAMES[cls],
            "ap40": per_class40[str(cls)]["ap"],
            "ap50": per_class50[str(cls)]["ap"],
            "gt": per_class50[str(cls)]["gt"],
            "pred": per_class50[str(cls)]["pred"],
        }
        for cls in range(NUM_CLASSES)
    }
    small_ap50 = {
        str(cls): per_class[str(cls)]["ap50"]
        for cls in sorted(SMALL_CLASSES)
        if not math.isnan(per_class[str(cls)]["ap50"])
    }
    images_seen = max(len(ground_truth), 1)
    print(f"[MixedEnsemble] eval debug: images={images_seen} preds={pred_count} avg_preds={pred_count/images_seen:.2f} "
          f"avg_score={score_sum/max(pred_count,1):.4f} max_score={score_max:.4f}")
    return {
        "mAP40": map40,
        "mAP50": map50,
        "mAP50_95": float(np.mean(coco_maps)) if coco_maps else 0.0,
        "mAP40_no_rare": map40_no_rare,
        "mAP50_no_rare": map50_no_rare,
        "mAP50_95_no_rare": float(np.mean(coco_maps_no_rare)) if coco_maps_no_rare else 0.0,
        "excluded_classes": sorted(rare_exclude),
        "small_mAP50": float(np.mean(list(small_ap50.values()))) if small_ap50 else 0.0,
        "small_class_AP50": small_ap50,
        "pred_count": pred_count,
        "hybrid_checkpoints": [str(p) for p in hybrid_paths],
        "external_checkpoints": {
            "yolov10l": str(args.external_ensemble_yolo) if args.external_ensemble_yolo else "",
            "yolo11l": str(getattr(args, "external_ensemble_yolo11", "")) if getattr(args, "external_ensemble_yolo11", None) else "",
            "rtdetr_l": str(args.external_ensemble_rtdetr) if args.external_ensemble_rtdetr else "",
            "deformable_detr": str(args.external_ensemble_deformable) if args.external_ensemble_deformable else "",
            "fasterrcnn_fpn": str(args.external_ensemble_fasterrcnn) if args.external_ensemble_fasterrcnn else "",
        },
        "calibration": calibration,
        "per_class": per_class,
    }


def run_ensemble_eval(args) -> None:
    """--stage ensemble-eval: fuse N already-trained checkpoints with WBF and
    report val/test mAP. Train each member first with --stage train using a
    different --seed and --output-dir per member, then point
    --ensemble-checkpoints at each member's best.pt."""
    external_paths = [
        existing_path(args.external_ensemble_yolo),
        existing_path(getattr(args, "external_ensemble_yolo11", None)),
        existing_path(args.external_ensemble_rtdetr),
        existing_path(args.external_ensemble_deformable),
        existing_path(args.external_ensemble_fasterrcnn),
    ]
    if not args.ensemble_checkpoints and not any(external_paths):
        raise ValueError("--ensemble-checkpoints or at least one --external-ensemble-* fine-tuned checkpoint is required.")
    device = resolve_device(args.device, args.require_cuda)
    if (args.data_root / "masks").exists():
        args.input_preprocessed = True
    raw_df = pd.read_csv(args.data_root / "train.csv")
    manifest = read_json(args.data_root / "prepare_manifest.json", {})
    df = raw_df.copy() if manifest else build_training_annotations(raw_df, args.label_mode, args.wbf_iou)
    rare_eval_df = raw_df
    if manifest.get("source") and Path(manifest["source"], "train.csv").exists():
        rare_eval_df = pd.read_csv(Path(manifest["source"]) / "train.csv")
    args.rare_eval_exclude_classes = compute_rare_eval_exclude_classes(rare_eval_df, args.rare_eval_min_images)
    print(f"[RareEval] excluding classes from secondary mAP: {sorted(args.rare_eval_exclude_classes)} "
          f"(threshold={args.rare_eval_min_images} images)")
    splits_path = args.data_root / "splits.json"
    if not splits_path.exists():
        raise FileNotFoundError(f"missing prepared split file: {splits_path}. Run --stage prepare first.")
    splits = read_json(splits_path, {})
    chexmask_records = load_chexmask_records(args.chexmask_csv) if args.chexmask_csv and not (args.data_root / "masks").exists() else {}
    eval_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory and torch.cuda.is_available(),
        "collate_fn": collate_fn,
    }
    val_ds = VinDrHybridDataset(args.data_root, splits["val"], df, args.image_size, train=False, use_clahe=args.use_clahe, chexmask_records=chexmask_records)
    test_ds = VinDrHybridDataset(args.data_root, splits["test"], df, args.image_size, train=False, use_clahe=args.use_clahe, chexmask_records=chexmask_records)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **eval_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **eval_kwargs)
    if any(external_paths) and args.ensemble_calibration and not Path(args.ensemble_calibration).exists():
        write_default_ensemble_calibration(Path(args.ensemble_calibration), len(args.ensemble_checkpoints))
    args.tta = True  # ensemble + TTA together is the standard combination for the strongest reported numbers
    if any(external_paths):
        val_metrics = mixed_ensemble_evaluate(args.ensemble_checkpoints, val_loader, args, device, args.map_steps)
    else:
        val_metrics = ensemble_evaluate(args.ensemble_checkpoints, val_loader, args, device, args.map_steps)
    print(f"[Ensemble] val  mAP40={val_metrics['mAP40']:.4f} mAP50={val_metrics['mAP50']:.4f} small_mAP50={val_metrics.get('small_mAP50', 0.0):.4f} mAP50_95={val_metrics['mAP50_95']:.4f}")
    print(f"[Ensemble] no_rare val  mAP40={val_metrics['mAP40_no_rare']:.4f} mAP50={val_metrics['mAP50_no_rare']:.4f} mAP50_95={val_metrics['mAP50_95_no_rare']:.4f} (excluded={val_metrics['excluded_classes']})")
    write_json(args.output_dir / "ensemble_val_metrics.json", val_metrics)
    if any(external_paths):
        test_metrics = mixed_ensemble_evaluate(args.ensemble_checkpoints, test_loader, args, device, args.map_steps)
    else:
        test_metrics = ensemble_evaluate(args.ensemble_checkpoints, test_loader, args, device, args.map_steps)
    print(f"[Ensemble] test mAP40={test_metrics['mAP40']:.4f} mAP50={test_metrics['mAP50']:.4f} small_mAP50={test_metrics.get('small_mAP50', 0.0):.4f} mAP50_95={test_metrics['mAP50_95']:.4f}")
    print(f"[Ensemble] no_rare test mAP40={test_metrics['mAP40_no_rare']:.4f} mAP50={test_metrics['mAP50_no_rare']:.4f} mAP50_95={test_metrics['mAP50_95_no_rare']:.4f} (excluded={test_metrics['excluded_classes']})")
    write_json(args.output_dir / "ensemble_test_metrics.json", test_metrics)


def evaluate_predictions_dict(predictions: Dict, ground_truth: Dict, args) -> Dict:
    pred_count = sum(int(len(pred["scores"])) for pred in predictions.values())
    score_sum = sum(float(pred["scores"].sum()) for pred in predictions.values() if len(pred["scores"]))
    score_max = max([float(pred["scores"].max()) for pred in predictions.values() if len(pred["scores"])] + [0.0])
    map40, per_class40 = evaluate_ap_at_iou(predictions, ground_truth, 0.40)
    rare_exclude = set(getattr(args, "rare_eval_exclude_classes", set()))
    map40_no_rare = mean_ap_excluding(per_class40, rare_exclude)
    map50, per_class50 = evaluate_ap_at_iou(predictions, ground_truth, 0.50)
    map50_no_rare = mean_ap_excluding(per_class50, rare_exclude)
    coco_results = [evaluate_ap_at_iou(predictions, ground_truth, x / 100.0) for x in range(50, 100, 5)]
    coco_maps = [m for m, _ in coco_results]
    coco_maps_no_rare = [mean_ap_excluding(pc, rare_exclude) for _, pc in coco_results]
    per_class = {
        str(cls): {
            "class_name": CLASS_NAMES[cls],
            "ap40": per_class40[str(cls)]["ap"],
            "ap50": per_class50[str(cls)]["ap"],
            "gt": per_class50[str(cls)]["gt"],
            "pred": per_class50[str(cls)]["pred"],
        }
        for cls in range(NUM_CLASSES)
    }
    small_ap50 = {
        str(cls): per_class[str(cls)]["ap50"]
        for cls in sorted(SMALL_CLASSES)
        if not math.isnan(per_class[str(cls)]["ap50"])
    }
    return {
        "mAP40": map40,
        "mAP50": map50,
        "mAP50_95": float(np.mean(coco_maps)) if coco_maps else 0.0,
        "mAP40_no_rare": map40_no_rare,
        "mAP50_no_rare": map50_no_rare,
        "mAP50_95_no_rare": float(np.mean(coco_maps_no_rare)) if coco_maps_no_rare else 0.0,
        "excluded_classes": sorted(rare_exclude),
        "small_mAP50": float(np.mean(list(small_ap50.values()))) if small_ap50 else 0.0,
        "small_class_AP50": small_ap50,
        "pred_count": pred_count,
        "avg_preds_per_image": pred_count / max(len(ground_truth), 1),
        "avg_score": score_sum / max(pred_count, 1),
        "max_score": score_max,
        "per_class": per_class,
    }


def expert_checkpoint_paths(args) -> Dict[str, Path]:
    base = Path(getattr(args, "external_output_dir", DEFAULT_EXTERNAL_OUTPUT_DIR))
    yolo = base / "yolov10l_vindr" / "weights" / "best.pt"
    p2 = base / "yolov10l_p2_small_expert" / "weights" / "best.pt"
    rtdetr = base / "rtdetr_l_vindr" / "weights" / "best.pt"
    small_candidates = (p2, yolo, DEFAULT_YOLOV10L_P2_FINETUNED, DEFAULT_YOLOV10L_FINETUNED)
    small = next((path for path in small_candidates if path.exists()), p2)
    regional = rtdetr if rtdetr.exists() else DEFAULT_RTDETRL_FINETUNED
    large = yolo if yolo.exists() else DEFAULT_YOLOV10L_FINETUNED
    return {
        "small_yolov10": small,
        "regional_rtdetr": regional,
        "large_yolo": large,
    }


def load_expert_models(args):
    from ultralytics import YOLO, RTDETR
    register_ultralytics_custom_layers()
    paths = expert_checkpoint_paths(args)
    missing = {name: path for name, path in paths.items() if not path.exists()}
    if missing:
        raise FileNotFoundError(f"missing expert checkpoints: {missing}")
    return {
        "small_yolov10": YOLO(str(paths["small_yolov10"])),
        "regional_rtdetr": RTDETR(str(paths["regional_rtdetr"])),
        "large_yolo": YOLO(str(paths["large_yolo"])),
    }, paths


def write_ensemble_predictions_csv(path: Path, predictions: Dict[str, Dict[str, np.ndarray]]) -> None:
    rows = []
    for image_id, pred in predictions.items():
        for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
            rows.append({
                "image_id": image_id,
                "class_id": int(label),
                "class_name": CLASS_NAMES[int(label)],
                "score": float(score),
                "x_min": float(box[0]),
                "y_min": float(box[1]),
                "x_max": float(box[2]),
                "y_max": float(box[3]),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


@torch.no_grad()
def run_ensemble_experts(args) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device, args.require_cuda)
    if (args.data_root / "masks").exists():
        args.input_preprocessed = True
    raw_df = pd.read_csv(args.data_root / "train.csv")
    manifest = read_json(args.data_root / "prepare_manifest.json", {})
    rare_eval_df = raw_df
    if manifest.get("source") and Path(manifest["source"], "train.csv").exists():
        rare_eval_df = pd.read_csv(Path(manifest["source"]) / "train.csv")
    args.rare_eval_exclude_classes = compute_rare_eval_exclude_classes(rare_eval_df, args.rare_eval_min_images)
    print(f"[RareEval] excluding classes from secondary mAP: {sorted(args.rare_eval_exclude_classes)} "
          f"(threshold={args.rare_eval_min_images} images)")
    splits = read_json(args.data_root / "splits.json", {})
    if not splits:
        raise FileNotFoundError(f"missing prepared split file: {args.data_root / 'splits.json'}")
    val_ds = VinDrHybridDataset(args.data_root, splits["val"], raw_df, args.image_size, train=False, use_clahe=args.use_clahe)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
    class_map = read_json(PROJECT_ROOT / "expert_class_map.json", {})
    class_to_experts: Dict[int, List[str]] = defaultdict(list)
    for expert_name, classes in class_map.items():
        for cls in classes:
            class_to_experts[int(cls)].append(expert_name)
    models, paths = load_expert_models(args)
    print(f"[ExpertEnsemble] checkpoints={ {name: str(path) for name, path in paths.items()} }")
    if args.use_sahi:
        print(f"[SAHI] enabled for small_yolov10 only: raw_root={resolve_raw_data_root(args)} "
              f"slice={args.sahi_slice_size} overlap={args.sahi_overlap} fuse_iou={args.sahi_fuse_iou}")

    expert_predictions = {name: {} for name in models}
    ground_truth = {}
    val_targets_by_id: Dict[str, Dict[str, Tensor]] = {}
    # Pass 1: predict each expert once and cache raw predictions. Pass 2 below
    # reuses these cached predictions for AP-weighted class-wise fusion.
    for step, (images, masks, targets) in enumerate(val_loader):
        if args.map_steps and step >= args.map_steps:
            break
        raw_images = [load_ultralytics_image(find_image(args.data_root, target["image_id"])) for target in targets]
        batch_preds = {}
        for expert_name, model in models.items():
            if args.use_sahi and expert_name == "small_yolov10":
                batch_preds[expert_name] = predict_sahi_batch(
                    model, targets, args, device, args.sahi_slice_size, args.sahi_overlap
                )
            else:
                batch_preds[expert_name] = predict_ultralytics_batch(model, targets, args, device, raw_images)
        for idx, target in enumerate(targets):
            image_id = target["image_id"]
            val_targets_by_id[image_id] = target
            ground_truth[image_id] = {
                "boxes": target["boxes"].numpy().astype(np.float32),
                "labels": target["labels"].numpy().astype(np.int64),
            }
            for name in models:
                expert_predictions[name][image_id] = batch_preds[name][idx]

    expert_ap = {}
    for name, preds in expert_predictions.items():
        _, per_class50 = evaluate_ap_at_iou(preds, ground_truth, 0.50)
        expert_ap[name] = {
            str(cls): {
                "class_name": CLASS_NAMES[cls],
                "ap50": per_class50[str(cls)]["ap"],
                "gt": per_class50[str(cls)]["gt"],
                "pred": per_class50[str(cls)]["pred"],
            }
            for cls in range(NUM_CLASSES)
        }
    selected_experts_by_class: Dict[int, List[str]] = {}
    for cls in range(NUM_CLASSES):
        candidates = class_to_experts.get(cls, list(models.keys()))
        scored = []
        for expert_name in candidates:
            value = float(expert_ap[expert_name][str(cls)]["ap50"])
            if not math.isnan(value):
                scored.append((expert_name, value))
        if not scored:
            selected_experts_by_class[cls] = ["large_yolo"] if "large_yolo" in models else list(models.keys())[:1]
            continue
        best_name, best_ap = max(scored, key=lambda item: item[1])
        keep_floor = max(best_ap * float(args.expert_ap_keep_ratio), best_ap - float(args.expert_ap_keep_delta))
        selected = [name for name, value in scored if value >= keep_floor and value >= float(args.expert_ap_min)]
        selected_experts_by_class[cls] = selected or [best_name]
    safe_print("[ExpertRouting] selected experts by class:")
    for cls in range(NUM_CLASSES):
        safe_print(f"  class={cls:02d} {CLASS_NAMES[cls]} -> {selected_experts_by_class[cls]}")
    ensemble_predictions = {}
    for image_id in val_targets_by_id:
        fused_boxes, fused_scores, fused_labels = [], [], []
        for cls in range(NUM_CLASSES):
            boxes_list, scores_list, labels_list = [], [], []
            selected_experts = selected_experts_by_class.get(cls, [])
            for expert_name in selected_experts:
                pred = expert_predictions[expert_name][image_id]
                keep = pred["labels"] == cls
                if np.any(keep):
                    weight = expert_ap[expert_name][str(cls)]["ap50"]
                    if math.isnan(weight):
                        weight = 1.0
                    weight = 1.0 if len(selected_experts) == 1 else max(float(weight), 0.05)
                    boxes_list.append(pred["boxes"][keep])
                    scores_list.append(pred["scores"][keep] * weight)
                    labels_list.append(pred["labels"][keep])
            if not scores_list:
                continue
            fused = fuse_prediction_boxes(
                np.concatenate(boxes_list, axis=0),
                np.concatenate(scores_list, axis=0),
                np.concatenate(labels_list, axis=0),
                args.tta_wbf_iou,
                args.max_det,
            )
            fused_boxes.append(fused["boxes"])
            fused_scores.append(fused["scores"])
            fused_labels.append(fused["labels"])
        if fused_scores:
            boxes = np.concatenate(fused_boxes, axis=0)
            scores = np.concatenate(fused_scores, axis=0)
            labels = np.concatenate(fused_labels, axis=0)
            order = np.argsort(scores)[::-1][: args.max_det]
            ensemble_predictions[image_id] = {"boxes": boxes[order], "scores": scores[order], "labels": labels[order]}
        else:
            ensemble_predictions[image_id] = {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int64)}
    safe_print("\n[ExpertHealthCheck] so sánh AP50 từng expert với AP50 tốt nhất trong 3 expert, "
               "trên đúng tập class nó được giao:")
    for expert_name, assigned_classes in class_map.items():
        weak_classes = []
        for cls in assigned_classes:
            cls = int(cls)
            this_ap = expert_ap[expert_name][str(cls)]["ap50"]
            other_scores = [
                expert_ap[other][str(cls)]["ap50"]
                for other in expert_ap
                if other != expert_name and not math.isnan(expert_ap[other][str(cls)]["ap50"])
            ]
            if math.isnan(this_ap) or not other_scores:
                continue
            best_other = max(other_scores)
            if this_ap < best_other * 0.7:
                weak_classes.append((cls, CLASS_NAMES[cls], this_ap, best_other))
        if weak_classes:
            safe_print(f"  [CẢNH BÁO] {expert_name} yếu hơn hẳn trên chính class nó phụ trách:")
            for cls, name, this_ap, best_other in weak_classes:
                safe_print(f"    class={cls} ({name}): {expert_name}={this_ap:.4f} "
                           f"vs tốt nhất còn lại={best_other:.4f}")
            safe_print(f"    -> cân nhắc bỏ {expert_name} khỏi các class trên trong expert_class_map.json, "
                       f"dùng expert mạnh hơn thay thế")
    metrics = evaluate_predictions_dict(ensemble_predictions, ground_truth, args)
    raw_metrics = metrics
    raw_predictions = ensemble_predictions
    calibration = None
    if getattr(args, "auto_calibrate", False):
        calibration = tune_validation_calibration(raw_predictions, ground_truth, args)
        calibrated_predictions = filter_predictions_by_calibration(
            raw_predictions,
            calibration["thresholds"],
            calibration["temperatures"],
        )
        calibrated_metrics = evaluate_predictions_dict(calibrated_predictions, ground_truth, args)
        calibrated_metrics["calibrated_mAP50"] = calibration["mAP50"]
        calibrated_metrics["calibrated_mAP50_95"] = calibration["mAP50_95"]
        if calibrated_metrics["mAP50"] >= raw_metrics["mAP50"]:
            safe_print(f"[ExpertCalibrate] using tuned thresholds: raw_mAP50={raw_metrics['mAP50']:.4f} "
                       f"calibrated_mAP50={calibrated_metrics['mAP50']:.4f}")
            ensemble_predictions = calibrated_predictions
            metrics = calibrated_metrics
            args.per_class_thresholds = calibration["thresholds"]
            args.per_class_temperatures = calibration["temperatures"]
            args.tta_wbf_iou = calibration["wbf_iou"]
        else:
            safe_print(f"[ExpertCalibrate] rejected tuned thresholds: raw_mAP50={raw_metrics['mAP50']:.4f} "
                       f"calibrated_mAP50={calibrated_metrics['mAP50']:.4f}")
    write_json(args.output_dir / "expert_per_class_ap.json", expert_ap)
    write_json(args.output_dir / "expert_selected_by_class.json", {
        str(cls): selected_experts_by_class[cls] for cls in range(NUM_CLASSES)
    })
    if calibration is not None:
        write_json(args.output_dir / "expert_calibration.json", calibration)
        write_json(args.output_dir / "ensemble_val_metrics_raw.json", raw_metrics)
    write_json(args.output_dir / "ensemble_val_metrics.json", metrics)
    write_ensemble_predictions_csv(args.output_dir / "ensemble_predictions.csv", ensemble_predictions)
    print("class_id class_name small_yolov10_AP50 regional_rtdetr_AP50 large_yolo_AP50 ensemble_AP50")
    for cls in range(NUM_CLASSES):
        print(
            f"{cls:2d} {CLASS_NAMES[cls]:22s} "
            f"{expert_ap['small_yolov10'][str(cls)]['ap50']:.4f} "
            f"{expert_ap['regional_rtdetr'][str(cls)]['ap50']:.4f} "
            f"{expert_ap['large_yolo'][str(cls)]['ap50']:.4f} "
            f"{metrics['per_class'][str(cls)]['ap50']:.4f}"
        )
    print(f"[ExpertEnsemble] val mAP40={metrics['mAP40']:.4f} mAP50={metrics['mAP50']:.4f} "
          f"small_mAP50={metrics.get('small_mAP50', 0.0):.4f} mAP50_95={metrics['mAP50_95']:.4f}")
    print(f"[ExpertEnsemble] no_rare mAP40={metrics['mAP40_no_rare']:.4f} mAP50={metrics['mAP50_no_rare']:.4f} "
          f"mAP50_95={metrics['mAP50_95_no_rare']:.4f} (excluded={metrics['excluded_classes']})")


def run_train_ensemble(args) -> None:
    """Train several independent members, then WBF-ensemble their best checkpoints.

    This stage is intentionally explicit instead of replacing normal --stage train:
    it is the strongest report-oriented path, but it costs roughly N times a
    single run where N=len(--ensemble-seeds).
    """
    root = args.ensemble_root
    root.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = []
    base_data_root = args.data_root
    for member_index, seed in enumerate(args.ensemble_seeds):
        member_args = copy.deepcopy(args)
        member_args.stage = "train"
        member_args.seed = int(seed)
        member_resolution = int(args.ensemble_image_sizes[member_index % len(args.ensemble_image_sizes)])
        member_args.image_size = member_resolution
        member_args.output_dir = root / f"seed_{seed}_img{member_resolution}"
        member_args.prepared_root = root / f"prepared_img{member_resolution}"
        member_args.data_root = base_data_root
        if member_resolution >= 1024:
            member_args.batch_size = min(member_args.batch_size, args.batch_size_1024)
        elif member_resolution >= 896:
            member_args.batch_size = min(member_args.batch_size, args.batch_size_896)
        elif member_resolution >= 768:
            member_args.batch_size = min(member_args.batch_size, args.batch_size_768)
        print(f"[TrainEnsemble] training seed={seed} image_size={member_resolution} batch={member_args.batch_size} -> {member_args.output_dir}")
        train(member_args)
        checkpoint = member_args.output_dir / "best.pt"
        if not checkpoint.exists():
            checkpoint = member_args.output_dir / "last.pt"
        checkpoint_paths.append(checkpoint)

    eval_resolution = max(int(v) for v in args.ensemble_image_sizes)
    eval_prepared_root = root / f"prepared_img{eval_resolution}"
    eval_data_root = eval_prepared_root if (eval_prepared_root / "train.csv").exists() else (args.prepared_root if (args.prepared_root / "train.csv").exists() else base_data_root)
    if args.include_external_ensemble:
        existing_external = [
            existing_path(args.external_ensemble_yolo),
            existing_path(getattr(args, "external_ensemble_yolo11", None)),
            existing_path(args.external_ensemble_rtdetr),
            existing_path(args.external_ensemble_deformable),
            existing_path(args.external_ensemble_fasterrcnn),
        ]
        if args.reuse_external_finetuned and all(existing_external):
            print(f"[TrainEnsemble] reusing existing fine-tuned external detectors: {[str(p) for p in existing_external if p]}")
        else:
            external_args = copy.deepcopy(args)
            external_args.stage = "train-external"
            external_args.data_root = eval_data_root
            external_args.image_size = eval_resolution
            if eval_resolution >= 1024:
                external_args.external_batch_size = min(external_args.external_batch_size, args.external_batch_size_896)
            elif eval_resolution >= 896:
                external_args.external_batch_size = min(external_args.external_batch_size, args.external_batch_size_896)
            elif eval_resolution >= 768:
                external_args.external_batch_size = min(external_args.external_batch_size, args.external_batch_size_768)
            external_args.output_dir = root / "external_pretrained_logs"
            print("[TrainEnsemble] fine-tuning external ensemble members: YOLOv10-L, RT-DETR-L, Deformable DETR, Faster R-CNN FPN")
            run_train_external(external_args)
        args.external_ensemble_yolo = args.external_ensemble_yolo or DEFAULT_YOLOV10L_FINETUNED
        args.external_ensemble_yolo11 = getattr(args, "external_ensemble_yolo11", None) or DEFAULT_YOLO11L_FINETUNED
        args.external_ensemble_rtdetr = args.external_ensemble_rtdetr or DEFAULT_RTDETRL_FINETUNED
        args.external_ensemble_deformable = args.external_ensemble_deformable or DEFAULT_DEFORMABLE_DETR_FINETUNED
        args.external_ensemble_fasterrcnn = args.external_ensemble_fasterrcnn or DEFAULT_FASTER_RCNN_FINETUNED

    eval_args = copy.deepcopy(args)
    eval_args.stage = "ensemble-eval"
    eval_args.output_dir = root / "ensemble_eval"
    eval_args.ensemble_checkpoints = checkpoint_paths
    eval_args.data_root = eval_data_root
    eval_args.image_size = eval_resolution
    eval_args.ensemble_calibration = root / "ensemble_eval" / "calibration_defaults.json"
    write_default_ensemble_calibration(eval_args.ensemble_calibration, len(checkpoint_paths))
    print(f"[TrainEnsemble] running WBF ensemble over Hybrid={ [str(p) for p in checkpoint_paths] } "
          f"external={[str(p) for p in [existing_path(eval_args.external_ensemble_yolo), existing_path(getattr(eval_args, 'external_ensemble_yolo11', None)), existing_path(eval_args.external_ensemble_rtdetr), existing_path(eval_args.external_ensemble_deformable), existing_path(eval_args.external_ensemble_fasterrcnn)] if p]}")
    run_ensemble_eval(eval_args)


def draw_box(image: np.ndarray, box: np.ndarray, label: str, color: Tuple[int, int, int]) -> None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (box * np.array([w, h, w, h], dtype=np.float32)).astype(int)
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w - 1), min(y2, h - 1)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, label, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


@torch.no_grad()
def visualize_predictions(model: nn.Module, loader: DataLoader, args, device: torch.device, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved = 0
    for images, masks, targets in loader:
        images_gpu = images.to(device, non_blocking=True)
        masks_gpu = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            preds = predict_with_tta(model, images_gpu, masks_gpu, args)
        for image, mask, target, pred in zip(images, masks, targets, preds):
            base = (image[0].numpy().clip(0, 1) * 255).astype(np.uint8)
            canvas = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
            mask_np = (mask[0].numpy() > 0.5).astype(np.uint8)
            canvas[mask_np > 0] = (0.8 * canvas[mask_np > 0] + 0.2 * np.array([255, 160, 0])).astype(np.uint8)
            for box, label in zip(target["boxes"].numpy(), target["labels"].numpy()):
                draw_box(canvas, box, f"GT {CLASS_NAMES[int(label)]}", (0, 220, 0))
            for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
                draw_box(canvas, box, f"P {CLASS_NAMES[int(label)]} {score:.2f}", (0, 0, 255))
            cv2.imencode(".png", canvas)[1].tofile(str(out_dir / f"{target['image_id']}.png"))
            saved += 1
            if saved >= args.visual_count:
                return


def build_loaders(args, splits: Dict[str, List[str]], df: pd.DataFrame):
    chexmask_records = load_chexmask_records(args.chexmask_csv) if args.chexmask_csv and not (args.data_root / "masks").exists() else {}
    train_ds = VinDrHybridDataset(
        args.data_root, splits["train"], df, args.image_size, train=True,
        use_clahe=args.use_clahe, chexmask_records=chexmask_records, use_albumentations=args.albumentations,
        mosaic_prob=args.mosaic_prob,
    )
    val_ds = VinDrHybridDataset(args.data_root, splits["val"], df, args.image_size, train=False, use_clahe=args.use_clahe, chexmask_records=chexmask_records)
    test_ds = VinDrHybridDataset(args.data_root, splits["test"], df, args.image_size, train=False, use_clahe=args.use_clahe, chexmask_records=chexmask_records)
    image_to_labels = {str(image_id): image_labels(g) for image_id, g in df.groupby("image_id")}
    train_label_sets = [image_to_labels.get(str(image_id), {NO_FINDING_CLASS_ID}) for image_id in train_ds.ids]
    class_image_counts = defaultdict(int)
    for labels in train_label_sets:
        for cls in labels:
            class_image_counts[int(cls)] += 1
    abnormal_counts = [class_image_counts.get(cls, 0) for cls in range(NUM_CLASSES)]
    max_abnormal_count = max(abnormal_counts + [1])
    weights = []
    hard_negative_ids = set(getattr(args, "hard_negative_ids", []) or [])
    hard_negative_classes = set(int(cls) for cls in (getattr(args, "hard_negative_classes", []) or []))
    for image_id, labels in zip(train_ds.ids, train_label_sets):
        labels = {int(cls) for cls in labels}
        if labels == {NO_FINDING_CLASS_ID}:
            weight = args.no_finding_sample_weight
        else:
            inv_freq = []
            for cls in labels:
                count = max(class_image_counts.get(cls, 1), 1)
                inv_freq.append(math.sqrt(max_abnormal_count / count))
            balance = min(max(inv_freq + [1.0]), args.max_class_sample_weight)
            multilabel = 1.0 + args.multilabel_sample_boost * math.log2(max(len(labels), 1))
            weight = balance * multilabel
            if labels & RARE_CLASSES:
                weight = max(weight, args.rare_sample_weight)
            if labels & SMALL_CLASSES:
                weight = max(weight, args.small_sample_weight)
            if labels & RARE_CLASSES & SMALL_CLASSES:
                weight = max(weight, args.rare_small_sample_weight)
            weight = min(weight, args.max_sample_weight)
        if args.hard_negative_mining and str(image_id) in hard_negative_ids:
            weight = min(weight * args.hard_negative_weight, args.max_sample_weight)
        if args.hard_negative_mining and labels != {NO_FINDING_CLASS_ID} and labels & hard_negative_classes:
            weight = min(weight * args.hard_negative_class_weight, args.max_sample_weight)
        weights.append(float(weight))
    sampler_stats = {
        "no_finding_images": int(sum(1 for labels in train_label_sets if labels == {NO_FINDING_CLASS_ID})),
        "abnormal_images": int(sum(1 for labels in train_label_sets if labels != {NO_FINDING_CLASS_ID})),
        "multi_class_abnormal_images": int(sum(1 for labels in train_label_sets if labels != {NO_FINDING_CLASS_ID} and len(labels) > 1)),
        "class_image_counts": {str(cls): int(class_image_counts.get(cls, 0)) for cls in range(NUM_CLASSES + 1)},
        "sample_weight": {
            "min": float(np.min(weights)) if weights else 0.0,
            "mean": float(np.mean(weights)) if weights else 0.0,
            "max": float(np.max(weights)) if weights else 0.0,
        },
    }
    write_json(args.output_dir / "sampler_stats.json", sampler_stats)
    print(
        "sampler: "
        f"normal={sampler_stats['no_finding_images']} "
        f"abnormal={sampler_stats['abnormal_images']} "
        f"multi_class={sampler_stats['multi_class_abnormal_images']} "
        f"weight_min={sampler_stats['sample_weight']['min']:.2f} "
        f"weight_mean={sampler_stats['sample_weight']['mean']:.2f} "
        f"weight_max={sampler_stats['sample_weight']['max']:.2f}"
    )
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory and torch.cuda.is_available(),
        "collate_fn": collate_fn,
    }
    if args.num_workers > 0 and args.persistent_workers:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True, **kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **kwargs)
    return train_loader, val_loader, test_loader


def save_checkpoint(path: Path, model: nn.Module, optimizer, scaler, epoch: int, best_map: float, args, ema_state: Optional[Dict[str, Tensor]] = None, ema_updates: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_map": best_map,
        "args": vars(args),
        "ema": {k: v.detach().cpu() for k, v in ema_state.items()} if ema_state is not None else None,
        "ema_updates": int(ema_updates),
    }, path)


def load_checkpoint(path: Path, model: nn.Module, optimizer, scaler, device: torch.device) -> Tuple[int, float, Optional[Dict[str, Tensor]], int]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    report_load_state(model, ckpt["model"], str(path), min_loaded_ratio=0.90)
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError as exc:
            print(f"[Checkpoint] skipped optimizer state from {path}: {exc}")
    if scaler is not None and ckpt.get("scaler") is not None:
        try:
            scaler.load_state_dict(ckpt["scaler"])
        except Exception as exc:
            print(f"[Checkpoint] skipped AMP scaler state from {path}: {exc}")
    ema = ckpt.get("ema")
    if ema is not None:
        ema = {k: v.to(device) for k, v in ema.items()}
    return int(ckpt.get("epoch", 0)), float(ckpt.get("best_map", 0.0)), ema, int(ckpt.get("ema_updates", 0))


def write_png_unicode(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8))
    if not ok:
        raise ValueError(f"failed to encode PNG: {path}")
    encoded.tofile(str(path))


def current_prepare_config(args) -> Dict[str, object]:
    return {
        "data_root": str(Path(args.data_root).resolve()),
        "image_size": int(args.image_size),
        "label_mode": args.label_mode,
        "wbf_iou": float(args.wbf_iou),
        "chexmask_csv": str(Path(args.chexmask_csv).resolve()) if args.chexmask_csv else "",
        "seed": int(args.seed),
        "val_fraction": float(args.val_fraction),
        "test_fraction": float(args.test_fraction),
        "max_images": int(args.max_images) if args.max_images else 0,
        "anatomy_mask_channels": 3,
    }


def cache_is_valid(prepared_root: Path, config: Dict[str, object]) -> bool:
    config_path = prepared_root / "prepare_config.json"
    csv_path = prepared_root / "train.csv"
    splits_path = prepared_root / "splits.json"
    manifest_path = prepared_root / "prepare_manifest.json"
    if not (config_path.exists() and csv_path.exists() and splits_path.exists() and manifest_path.exists()):
        return False
    return read_json(config_path, {}) == config


def write_prepared_batch(
    batch: List[Dict],
    bone: nn.Module,
    segmenter: nn.Module,
    chexmask_records: Dict[str, Tuple[int, int, List[object]]],
    image_dir: Path,
    mask_dir: Path,
    args,
    device: torch.device,
) -> List[Dict]:
    images_np = np.stack([item["image"] for item in batch], axis=0).astype(np.float32)
    image_tensor = torch.from_numpy(images_np).unsqueeze(1).to(device, non_blocking=True)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
        suppressed_tensor = bone(image_tensor)

    fallback_np = np.stack([to_anatomy_mask(item["fallback_mask"]) for item in batch], axis=0).astype(np.float32)
    fallback_tensor = torch.from_numpy(np.transpose(fallback_np, (0, 3, 1, 2))).to(device, non_blocking=True)
    missing_indices = [i for i, item in enumerate(batch) if item["image_id"] not in chexmask_records]
    mask_tensor = fallback_tensor.clone()
    if missing_indices:
        idx_tensor = torch.tensor(missing_indices, dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            mask_tensor[idx_tensor] = segmenter(suppressed_tensor[idx_tensor], fallback_tensor[idx_tensor])

    for i, item in enumerate(batch):
        record = chexmask_records.get(item["image_id"])
        if record is not None:
            raw_mask = decode_chexmask_record(record)
            letterboxed = apply_letterbox_to_mask(raw_mask, item["meta"], args.image_size)
            mask_tensor[i] = mask_to_tensor(letterboxed).to(device)

    suppressed_np = suppressed_tensor[:, 0].detach().cpu().numpy().astype(np.float32)
    anatomy_np = (mask_tensor.detach().cpu().numpy() > 0.5).astype(np.float32)
    masks_np = anatomy_np.max(axis=1).astype(np.float32)
    anatomy_dir = mask_dir.parent / "masks_anatomy"
    anatomy_dir.mkdir(parents=True, exist_ok=True)
    prepared_rows = []
    for item, prepared, mask, anatomy in zip(batch, suppressed_np, masks_np, anatomy_np):
        image_id = item["image_id"]
        write_png_unicode(image_dir / f"{image_id}.png", prepared)
        write_png_unicode(mask_dir / f"{image_id}.png", mask)
        np.save(anatomy_dir / f"{image_id}.npy", np.transpose(anatomy, (1, 2, 0)).astype(np.float32))
        prepared_rows.extend(prepared_annotation_rows(item["group"], item["abnormal"], item["meta"], args.image_size))
    return prepared_rows


def prepared_annotation_rows(group: pd.DataFrame, abnormal: pd.DataFrame, meta: Dict[str, float], image_size: int) -> List[Dict]:
    if len(abnormal):
        boxes, valid_mask = transform_boxes(
            abnormal[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32),
            meta,
            image_size,
        )
        abnormal = abnormal.iloc[np.where(valid_mask)[0]].copy()
        abnormal[["x_min", "y_min", "x_max", "y_max"]] = boxes * float(image_size)
        return abnormal.to_dict("records")
    return group.to_dict("records")


def prepare_dataset(args) -> None:
    """Offline preparation: DICOM/JPG -> WBF labels, bone-suppressed PNG, ROI masks."""
    args.prepared_root.mkdir(parents=True, exist_ok=True)
    image_dir = args.prepared_root / "train"
    mask_dir = args.prepared_root / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device, False)
    bone = BoneSuppressionNet().to(device)
    bone.load_optional(args.bone_ckpt, device)
    segmenter = LungHeartSegmentationNet(enabled=args.pretrained_seg, chexmask_ckpt=args.chexmask_ckpt).to(device)
    bone.eval()
    segmenter.eval()
    chexmask_records = load_chexmask_records(args.chexmask_csv)
    if chexmask_records:
        print(f"loaded CheXmask CSV records for {len(chexmask_records)} images")
    raw_df = pd.read_csv(args.data_root / "train.csv")
    fused = build_training_annotations(raw_df, args.label_mode, args.wbf_iou)
    prepared_rows = []
    ids = sorted(fused.image_id.astype(str).unique().tolist())
    if args.max_images:
        ids = ids[: args.max_images]
        fused = fused[fused.image_id.astype(str).isin(ids)].copy()
    batch = []
    bad_images = []
    for idx, image_id in enumerate(ids):
        try:
            src = find_image(args.data_root, image_id)
            image = read_cxr(src)
        except Exception as exc:
            bad_images.append({"image_id": image_id, "error": str(exc)})
            if len(bad_images) <= 20:
                safe_print(f"[Prepare][WARNING] skipped unreadable image {image_id}: {exc}")
            continue
        prepared, meta = letterbox(image, args.image_size)
        fallback_mask = infer_lung_heart_mask(prepared, args.image_size)
        group = fused[fused.image_id.astype(str) == image_id].copy()
        abnormal = group[group.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
        if (image_dir / f"{image_id}.png").exists() and (mask_dir / f"{image_id}.png").exists() and not args.force_prepare:
            prepared_rows.extend(prepared_annotation_rows(group, abnormal, meta, args.image_size))
            continue
        batch.append({
            "image_id": image_id,
            "image": prepared,
            "fallback_mask": fallback_mask,
            "meta": meta,
            "group": group,
            "abnormal": abnormal,
        })
        if len(batch) >= args.prepare_batch_size:
            prepared_rows.extend(write_prepared_batch(batch, bone, segmenter, chexmask_records, image_dir, mask_dir, args, device))
            batch = []
        if idx % 500 == 0:
            print(f"prepared {idx}/{len(ids)} images")
    if batch:
        prepared_rows.extend(write_prepared_batch(batch, bone, segmenter, chexmask_records, image_dir, mask_dir, args, device))
    if bad_images:
        bad_path = args.prepared_root / "bad_images.csv"
        pd.DataFrame(bad_images).to_csv(bad_path, index=False)
        safe_print(f"[Prepare][WARNING] skipped {len(bad_images)} unreadable images; details saved to {bad_path}")
    if not prepared_rows:
        raise RuntimeError("prepare_dataset produced no readable images; check data_root and DICOM files.")
    prepared_df = pd.DataFrame(prepared_rows)
    prepared_df.to_csv(args.prepared_root / "train.csv", index=False)
    splits = stratified_split(prepared_df, args.val_fraction, args.test_fraction, args.seed)
    write_json(args.prepared_root / "splits.json", splits)
    manifest = {
        "source": str(args.data_root),
        "prepared_root": str(args.prepared_root),
        "image_format": "PNG",
        "image_size": args.image_size,
        "label_mode": args.label_mode,
        "wbf_iou": args.wbf_iou,
        "bone_suppression": "ResNet-BS low-frequency residual injection",
        "segmentation": "chexmask_csv_rle" if chexmask_records else segmenter.backend,
        "chexmask_csv": str(args.chexmask_csv) if args.chexmask_csv else "",
        "skipped_unreadable_images": len(bad_images),
        "bad_images_csv": str(args.prepared_root / "bad_images.csv") if bad_images else "",
        "split": {"train": len(splits["train"]), "val": len(splits["val"]), "test": len(splits["test"])},
    }
    write_json(args.prepared_root / "prepare_manifest.json", manifest)
    write_json(args.prepared_root / "prepare_config.json", current_prepare_config(args))
    print(json.dumps(manifest, indent=2))


def train(args) -> None:
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.auto_prepare and not (args.data_root / "prepare_manifest.json").exists():
        prepare_config = current_prepare_config(args)
        if args.force_prepare or not cache_is_valid(args.prepared_root, prepare_config):
            prepare_dataset(args)
        args.data_root = args.prepared_root
        args.input_preprocessed = True
    elif (args.data_root / "masks").exists():
        args.input_preprocessed = True

    raw_df = pd.read_csv(args.data_root / "train.csv")
    manifest = read_json(args.data_root / "prepare_manifest.json", {})
    raw_source_df = raw_df
    if manifest.get("source") and Path(manifest["source"], "train.csv").exists():
        raw_source_df = pd.read_csv(Path(manifest["source"]) / "train.csv")
    args.rare_eval_exclude_classes = compute_rare_eval_exclude_classes(raw_source_df, args.rare_eval_min_images)
    print(f"[RareEval] excluding classes from secondary mAP: {sorted(args.rare_eval_exclude_classes)} "
          f"(threshold={args.rare_eval_min_images} images)")
    if manifest:
        df = raw_df.copy()
    else:
        fused_path = args.output_dir / f"train_{args.label_mode}.csv"
        if fused_path.exists() and not args.force_prepare:
            df = pd.read_csv(fused_path)
        else:
            df = build_training_annotations(raw_df, args.label_mode, args.wbf_iou)
            df.to_csv(fused_path, index=False)
    if args.max_images:
        keep = sorted(df.image_id.astype(str).unique().tolist())[: args.max_images]
        df = df[df.image_id.astype(str).isin(keep)].copy()
        raw_source_df = raw_source_df[raw_source_df.image_id.astype(str).isin(keep)].copy()
    prepared_splits_path = args.data_root / "splits.json"
    if prepared_splits_path.exists():
        splits = read_json(prepared_splits_path, {})
    else:
        raise FileNotFoundError(f"missing prepared split file: {prepared_splits_path}. Run --stage prepare first.")
    device = resolve_device(args.device, args.require_cuda)
    print(f"device={device} data={args.data_root} train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    if args.use_label_gcn:
        args.label_cooccurrence_adj = compute_label_cooccurrence_adj(df, splits["train"], args.label_gcn_smoothing)
        write_json(args.output_dir / "label_cooccurrence_adj.json", {
            "smoothing": args.label_gcn_smoothing,
            "adjacency": args.label_cooccurrence_adj,
            "class_names": CLASS_NAMES,
        })
    model = HybridCXRDetector(args).to(device)
    model.args = args
    model.load_optional_pretrains(args, device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    train_loader, val_loader, test_loader = build_loaders(args, splits, df)
    if args.semi_supervised:
        unlabeled_count = len(list_unlabeled_images(args.unlabeled_root, args.max_unlabeled_images)) if args.unlabeled_root else 0
        print(f"[SemiSupervised] requested root={args.unlabeled_root} found_images={unlabeled_count}")
    unlabeled_loader = build_unlabeled_loader(args) if args.semi_supervised else None
    if args.semi_supervised:
        print(f"[SemiSupervised] active={unlabeled_loader is not None}")
    unlabeled_iter = iter(unlabeled_loader) if unlabeled_loader is not None else None
    stats = compute_loss_stats(df, splits["train"], device, raw_df=raw_source_df)
    criterion = HybridLoss(args, stats)
    teacher_model = None
    if args.distill_teacher and Path(args.distill_teacher).exists():
        teacher_model = load_model_for_eval(Path(args.distill_teacher), args, device)
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad_(False)
        print(f"[Distill] using teacher checkpoint: {args.distill_teacher}")
    freeze_backbone(model, True)
    optimizer = build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    start_epoch, best_map = 0, 0.0
    last_ckpt = args.output_dir / "last.pt"
    loaded_ema_updates = 0
    if args.resume and Path(args.resume).exists():
        start_epoch, best_map, loaded_ema, loaded_ema_updates = load_checkpoint(Path(args.resume), model, optimizer, scaler, device)
    elif args.auto_resume and last_ckpt.exists():
        start_epoch, best_map, loaded_ema, loaded_ema_updates = load_checkpoint(last_ckpt, model, optimizer, scaler, device)
    else:
        loaded_ema = None
    ema = ModelEMA(model, args.ema_decay, warmup_steps=args.ema_warmup_steps)
    if loaded_ema is not None:
        ema.load_state_dict(loaded_ema, device)
        if loaded_ema_updates > 0:
            ema.updates = loaded_ema_updates  # keep the decay ramp continuous across resume
        else:
            # Resumed checkpoint predates ema_updates tracking (saved by older code), so
            # treat it as already past warmup instead of restarting the ramp from 0 -
            # restarting would otherwise wipe out the EMA averaging benefit right after resume.
            ema.updates = args.ema_warmup_steps * 5
            print("[EMA] resumed checkpoint has no saved ema_updates; assuming warmup already "
                  "complete instead of restarting the decay ramp from 0.")
    if start_epoch >= FREEZE_BACKBONE_EPOCHS:
        freeze_backbone(model, False)
        optimizer = build_optimizer(model, args)
    effective_steps_per_epoch = min(args.steps_per_epoch, len(train_loader)) if args.steps_per_epoch else len(train_loader)
    effective_steps_per_epoch = max(effective_steps_per_epoch, 1)
    global_step = start_epoch * effective_steps_per_epoch
    total_steps = max(args.epochs * effective_steps_per_epoch, 1)
    train_base_image_size = int(args.image_size)
    mosaic_closed = False
    effective_no_mosaic_epochs = 0
    if args.no_mosaic_epochs > 0:
        effective_no_mosaic_epochs = min(int(args.no_mosaic_epochs), max(int(args.epochs) - 15, 5))
    epochs_without_improvement = 0
    loss_tracker = LossTracker()
    snapshot_records: List[Tuple[float, Path]] = []
    for epoch in range(start_epoch, args.epochs):
        if epoch == FREEZE_BACKBONE_EPOCHS:
            freeze_backbone(model, False)
            optimizer = build_optimizer(model, args)
            print(f"[BackboneFreeze] rebuilt optimizer at epoch={epoch} with discriminative LR")
        if not mosaic_closed and effective_no_mosaic_epochs > 0 and epoch >= args.epochs - effective_no_mosaic_epochs:
            print(f"[Mosaic] closing mosaic augmentation for the final {effective_no_mosaic_epochs} epochs (starting epoch {epoch}) "
                  f"so the head re-learns clean global anatomy before convergence.")
            no_mosaic_args = copy.copy(args)
            no_mosaic_args.mosaic_prob = 0.0
            train_loader, _, _ = build_loaders(no_mosaic_args, splits, df)
            effective_steps_per_epoch = min(args.steps_per_epoch, len(train_loader)) if args.steps_per_epoch else len(train_loader)
            effective_steps_per_epoch = max(effective_steps_per_epoch, 1)
            mosaic_closed = True
        model.train()
        running = defaultdict(float)
        for step, (images, masks, targets) in enumerate(train_loader):
            if args.steps_per_epoch and step >= args.steps_per_epoch:
                break
            progress = global_step / max(total_steps, 1)
            warm = min((global_step + 1) / max(args.warmup_steps, 1), 1.0)
            lr = args.lr * warm * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = lr * (0.1 if group.get("name") == "backbone" else 1.0)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            images, masks, targets, batch_image_size = apply_batch_multiscale(images, masks, targets, args, device)
            args.image_size = batch_image_size
            if args.channels_last and device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                outputs = model(images, masks)
                losses = criterion(outputs, targets, epoch=epoch)
                if teacher_model is not None and args.lambda_distill > 0:
                    with torch.no_grad():
                        teacher_outputs = teacher_model(images, masks)
                    losses["loss_distill"] = distillation_cls_loss(outputs, teacher_outputs, args.distill_temperature)
                    losses["loss"] = losses["loss"] + args.lambda_distill * losses["loss_distill"]
                if unlabeled_iter is not None and epoch >= args.semi_burn_in_epochs and args.lambda_unsup > 0:
                    try:
                        weak_images, weak_masks, strong_images, strong_masks, unlabeled_ids = next(unlabeled_iter)
                    except StopIteration:
                        unlabeled_iter = iter(unlabeled_loader)
                        weak_images, weak_masks, strong_images, strong_masks, unlabeled_ids = next(unlabeled_iter)
                    weak_images = weak_images.to(device, non_blocking=True)
                    weak_masks = weak_masks.to(device, non_blocking=True)
                    strong_images = strong_images.to(device, non_blocking=True)
                    strong_masks = strong_masks.to(device, non_blocking=True)
                    if args.channels_last and device.type == "cuda":
                        weak_images = weak_images.to(memory_format=torch.channels_last)
                        strong_images = strong_images.to(memory_format=torch.channels_last)
                    if batch_image_size != train_base_image_size:
                        weak_images = F.interpolate(weak_images, size=(batch_image_size, batch_image_size), mode="bilinear", align_corners=False)
                        weak_masks = F.interpolate(weak_masks, size=(batch_image_size, batch_image_size), mode="nearest")
                        strong_images = F.interpolate(strong_images, size=(batch_image_size, batch_image_size), mode="bilinear", align_corners=False)
                        strong_masks = F.interpolate(strong_masks, size=(batch_image_size, batch_image_size), mode="nearest")
                    with torch.no_grad():
                        teacher_preds = predict_with_tta(ema.module, weak_images, weak_masks, args)
                    pseudo_targets = pseudo_targets_from_predictions(teacher_preds, unlabeled_ids, args)
                    pseudo_count = sum(int(len(target["labels"])) for target in pseudo_targets)
                    if pseudo_count:
                        unsup_outputs = model(strong_images, strong_masks)
                        unsup_losses = criterion(unsup_outputs, pseudo_targets, epoch=epoch)
                        unsup_weight = args.lambda_unsup * min(1.0, max(0.0, (epoch + 1 - args.semi_burn_in_epochs) / max(args.semi_ramp_epochs, 1)))
                        losses["loss_unsup"] = unsup_losses["loss"]
                        losses["pseudo_boxes"] = torch.tensor(float(pseudo_count), device=device)
                        losses["loss"] = losses["loss"] + unsup_weight * unsup_losses["loss"]
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            for key, value in losses.items():
                if key.startswith("_") or not torch.is_tensor(value):
                    continue
                running[key] += float(value.detach().cpu())
            loss_tracker.update(losses)
            if step % args.log_every == 0:
                denom = step + 1
                distill_msg = f" distill={running['loss_distill']/denom:.4f}" if "loss_distill" in running else ""
                unsup_msg = f" unsup={running['loss_unsup']/denom:.4f} pseudo={running['pseudo_boxes']/denom:.1f}" if "loss_unsup" in running else ""
                aux_msg = f" aux_cls={running['loss_aux_cls']/denom:.4f}" if "loss_aux_cls" in running else ""
                component_msg = ""
                if args.log_loss_components:
                    component_msg = (
                        f" wiou={running['loss_wiou']/denom:.4f}"
                        f" nwd={running['loss_nwd']/denom:.4f}"
                        f" box_total={running['loss_box_total']/denom:.4f}"
                        f" nf={running['loss_nf']/denom:.4f}"
                        f" cent_neg={running['loss_cent_neg']/denom:.4f}"
                    )
                print(f"epoch={epoch} step={step} loss={running['loss']/denom:.4f} cls={running['loss_cls']/denom:.4f} box={running['loss_box']/denom:.4f}{component_msg}{aux_msg}{distill_msg}{unsup_msg}")
            global_step += 1
            args.image_size = train_base_image_size
        if epoch % LOG_EVERY_N_EPOCHS == 0:
            loss_tracker.report(epoch)
            log_block_gates(model, epoch)
        save_checkpoint(last_ckpt, model, optimizer, scaler, epoch + 1, best_map, args, ema.state_dict(), ema.updates)
        should_eval = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == args.epochs)
        if should_eval:
            metrics = evaluate(ema.module, val_loader, args, device, args.map_steps)
            print(f"val epoch={epoch} mAP40={metrics['mAP40']:.4f} mAP50={metrics['mAP50']:.4f} small_mAP50={metrics.get('small_mAP50', 0.0):.4f} mAP50_95={metrics['mAP50_95']:.4f}")
            print(f"val epoch={epoch} [no_rare] mAP40={metrics['mAP40_no_rare']:.4f} "
                  f"mAP50={metrics['mAP50_no_rare']:.4f} mAP50_95={metrics['mAP50_95_no_rare']:.4f} "
                  f"(excluded={metrics['excluded_classes']})")
            write_json(args.output_dir / "val_metrics.json", metrics)
            if args.auto_calibrate and "auto_calibration" in metrics:
                calibration = metrics["auto_calibration"]
                write_json(args.output_dir / "auto_calibration.json", calibration)
                if calibration.get("mAP50", 0.0) >= metrics["mAP50"]:
                    args.per_class_thresholds = calibration["thresholds"]
                    args.per_class_temperatures = calibration["temperatures"]
                    args.tta_wbf_iou = calibration["wbf_iou"]
                    print(f"[AutoCalibrate] using tuned thresholds: calibrated_mAP50={calibration['mAP50']:.4f}")
            if args.hard_negative_mining and metrics.get("hard_negative_ids"):
                args.hard_negative_ids = metrics["hard_negative_ids"]
                args.hard_negative_classes = metrics.get("hard_negative_classes", [])
                write_json(args.output_dir / "hard_negative_ids.json", args.hard_negative_ids)
                write_json(args.output_dir / "hard_negative_classes.json", args.hard_negative_classes)
                if epoch + 1 < args.epochs:
                    train_loader, _, _ = build_loaders(args, splits, df)
                    effective_steps_per_epoch = min(args.steps_per_epoch, len(train_loader)) if args.steps_per_epoch else len(train_loader)
                    effective_steps_per_epoch = max(effective_steps_per_epoch, 1)
                    print(f"[HardNegative] boosted {len(args.hard_negative_ids)} high-FP ids and classes={args.hard_negative_classes} for next epoch")
            metric_for_best = float(metrics.get("calibrated_mAP50", metrics["mAP50"]))
            snapshot_dir = args.output_dir / "snapshots"
            snapshot_path = snapshot_dir / f"epoch_{epoch + 1:03d}_map50_{metric_for_best:.4f}.pt"
            save_checkpoint(snapshot_path, model, optimizer, scaler, epoch + 1, metric_for_best, args, ema.state_dict(), ema.updates)
            snapshot_records.append((metric_for_best, snapshot_path))
            snapshot_records = sorted(snapshot_records, key=lambda item: item[0], reverse=True)
            for _, stale_path in snapshot_records[SNAPSHOT_TOP_K:]:
                try:
                    stale_path.unlink(missing_ok=True)
                except Exception:
                    pass
            snapshot_records = snapshot_records[:SNAPSHOT_TOP_K]
            write_json(args.output_dir / "top_snapshots.json", [
                {"mAP50": score, "path": str(path)} for score, path in snapshot_records
            ])
            if metric_for_best >= best_map + args.early_stop_min_delta:
                best_map = metric_for_best
                save_checkpoint(args.output_dir / "best.pt", model, optimizer, scaler, epoch + 1, best_map, args, ema.state_dict(), ema.updates)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if args.early_stop_patience > 0 and epochs_without_improvement >= args.early_stop_patience:
                    print(f"[EarlyStop] mAP50 has not improved on best={best_map:.4f} for {epochs_without_improvement} eval rounds "
                          f"(patience={args.early_stop_patience}); stopping at epoch={epoch}. The checkpoint at best.pt is the one to keep.")
                    del metrics
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    break
            del metrics
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if (args.output_dir / "best.pt").exists():
        _, _, best_ema, _ = load_checkpoint(args.output_dir / "best.pt", model, None, None, device)
        if best_ema is not None:
            ema.load_state_dict(best_ema, device)
    if args.final_tta:
        args.tta = True
        val_tta_metrics = evaluate(ema.module, val_loader, args, device, 0)
        write_json(args.output_dir / "val_tta_metrics.json", val_tta_metrics)
        print(f"final val+TTA mAP40={val_tta_metrics['mAP40']:.4f} mAP50={val_tta_metrics['mAP50']:.4f} small_mAP50={val_tta_metrics.get('small_mAP50', 0.0):.4f} mAP50_95={val_tta_metrics['mAP50_95']:.4f}")
        print(f"final val+TTA [no_rare] mAP40={val_tta_metrics['mAP40_no_rare']:.4f} mAP50={val_tta_metrics['mAP50_no_rare']:.4f} mAP50_95={val_tta_metrics['mAP50_95_no_rare']:.4f} (excluded={val_tta_metrics['excluded_classes']})")
    if len(snapshot_records) >= 2:
        snapshot_paths = [path for _, path in snapshot_records]
        snapshot_metrics = ensemble_evaluate(snapshot_paths, val_loader, args, device, args.map_steps)
        write_json(args.output_dir / "snapshot_ensemble_val_metrics.json", snapshot_metrics)
        print(f"snapshot ensemble val mAP40={snapshot_metrics['mAP40']:.4f} mAP50={snapshot_metrics['mAP50']:.4f} small_mAP50={snapshot_metrics.get('small_mAP50', 0.0):.4f} mAP50_95={snapshot_metrics['mAP50_95']:.4f}")
        print(f"snapshot ensemble val [no_rare] mAP40={snapshot_metrics['mAP40_no_rare']:.4f} mAP50={snapshot_metrics['mAP50_no_rare']:.4f} mAP50_95={snapshot_metrics['mAP50_95_no_rare']:.4f} (excluded={snapshot_metrics['excluded_classes']})")
    test_metrics = evaluate(ema.module, test_loader, args, device, 0 if args.final_full_eval else args.map_steps)
    write_json(args.output_dir / "test_metrics.json", test_metrics)
    print(f"test mAP40={test_metrics['mAP40']:.4f} mAP50={test_metrics['mAP50']:.4f} small_mAP50={test_metrics.get('small_mAP50', 0.0):.4f} mAP50_95={test_metrics['mAP50_95']:.4f}")
    print(f"test [no_rare] mAP40={test_metrics['mAP40_no_rare']:.4f} mAP50={test_metrics['mAP50_no_rare']:.4f} mAP50_95={test_metrics['mAP50_95_no_rare']:.4f} (excluded={test_metrics['excluded_classes']})")
    if args.visualize:
        visualize_predictions(ema.module, val_loader, args, device, args.output_dir / "visualizations" / "val")
        visualize_predictions(ema.module, test_loader, args, device, args.output_dir / "visualizations" / "test")


def download_pretrained(args) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _ = densenet121(weights=DenseNet121_Weights.DEFAULT)
    cxr_status = "not available"
    try:
        import torchxrayvision as xrv
        _ = xrv.models.DenseNet(weights="densenet121-res224-all")
        cxr_status = "torchxrayvision densenet121-res224-all downloaded to .torchxrayvision cache"
    except Exception as exc:
        cxr_status = f"failed: {exc}"
    seg_status = "not available"
    try:
        from torchxrayvision.baseline_models import chestx_det
        _ = chestx_det.PSPNet()
        seg_status = "torchxrayvision PSPNet anatomy segmentation downloaded to .torchxrayvision cache; train-time CheXmask masks should be supplied through --chexmask-csv when available"
    except Exception as exc:
        seg_status = f"failed: {exc}"
    chexmask_status = "optional: pass --chexmask-csv for released CheXmask RLE masks; use --chexmask-ckpt only for a compatible segmentation model checkpoint"
    try:
        from huggingface_hub import hf_hub_download
        src = hf_hub_download("mcosarinsky/CheXmask-U", "weights/hybridgnet_v2_kl_skip.pt")
        DEFAULT_CHEXMASK_CKPT.parent.mkdir(parents=True, exist_ok=True)
        if not DEFAULT_CHEXMASK_CKPT.exists():
            shutil.copy2(src, DEFAULT_CHEXMASK_CKPT)
        chexmask_status = (
            f"official CheXmask HybridGNet weights ready: {DEFAULT_CHEXMASK_CKPT}; "
            "the file is kept for compatibility/reference; train images should prefer decoded CheXmask CSV masks"
        )
    except Exception as exc:
        chexmask_status = f"CheXmask HuggingFace download failed: {exc}"
    try:
        import segmentation_models_pytorch  # noqa: F401
        chexmask_status += "; segmentation-models-pytorch available for compatible U-Net checkpoints"
    except Exception as exc:
        chexmask_status += f"; segmentation-models-pytorch not installed: {exc}"
    bone_status = "not available"
    try:
        if not DEFAULT_BONE_REPO.exists():
            DEFAULT_BONE_REPO.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/danielnflam/CXR-bone-suppression.git", str(DEFAULT_BONE_REPO)],
                check=True,
            )
        if DEFAULT_BONE_CKPT.exists():
            size_mb = DEFAULT_BONE_CKPT.stat().st_size / (1024 * 1024)
            bone_status = f"ResNet-BS checkpoint ready: {DEFAULT_BONE_CKPT} ({size_mb:.1f} MB)"
        else:
            bone_status = f"repo cloned but checkpoint missing: {DEFAULT_BONE_CKPT}"
    except Exception as exc:
        bone_status = f"failed: {exc}"
    manifest = {
        "densenet121": "torchvision DenseNet121_Weights.DEFAULT downloaded to torch cache",
        "cxr_densenet121": cxr_status,
        "bone_suppression": bone_status,
        "lung_heart_segmentation": seg_status,
        "chexmask_unet": chexmask_status,
    }
    write_json(args.output_dir / "pretrained_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def download_external_detector_pretrained(args) -> None:
    """Download/cache external detector backbones used for cross-architecture ensemble."""
    DEFAULT_EXTERNAL_PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    try:
        from ultralytics import YOLO, RTDETR
        yolo_src = Path(args.yolov10l_ckpt) if args.yolov10l_ckpt else DEFAULT_YOLOV10L_CKPT
        if not yolo_src.exists():
            YOLO("yolov10l.pt")
            if Path("yolov10l.pt").exists():
                shutil.copy2("yolov10l.pt", DEFAULT_YOLOV10L_CKPT)
        manifest["yolov10l"] = str(DEFAULT_YOLOV10L_CKPT if DEFAULT_YOLOV10L_CKPT.exists() else yolo_src)

        yolo11_src = Path(args.yolo11l_ckpt) if args.yolo11l_ckpt else DEFAULT_YOLO11L_CKPT
        if not yolo11_src.exists():
            YOLO("yolo11l.pt")
            if Path("yolo11l.pt").exists():
                shutil.copy2("yolo11l.pt", RUNS_YOLO11L_CKPT)
        manifest["yolo11l"] = str(DEFAULT_YOLO11L_CKPT if DEFAULT_YOLO11L_CKPT.exists() else yolo11_src)

        rtdetr_src = Path(args.rtdetr_l_ckpt) if args.rtdetr_l_ckpt else DEFAULT_RTDETRL_CKPT
        if not rtdetr_src.exists():
            RTDETR("rtdetr-l.pt")
            if Path("rtdetr-l.pt").exists():
                shutil.copy2("rtdetr-l.pt", DEFAULT_RTDETRL_CKPT)
        manifest["rtdetr_l"] = str(DEFAULT_RTDETRL_CKPT if DEFAULT_RTDETRL_CKPT.exists() else rtdetr_src)
    except Exception as exc:
        manifest["ultralytics_detectors"] = f"failed: {exc}"

    try:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        _ = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
        manifest["fasterrcnn_fpn"] = "torchvision FasterRCNN_ResNet50_FPN_V2 COCO weights cached by torch"
    except Exception as exc:
        manifest["fasterrcnn_fpn"] = f"failed: {exc}"

    try:
        from transformers import DeformableDetrForObjectDetection, AutoImageProcessor
        processor = AutoImageProcessor.from_pretrained(args.deformable_detr_repo)
        model = DeformableDetrForObjectDetection.from_pretrained(
            args.deformable_detr_repo,
            num_labels=NUM_CLASSES,
            ignore_mismatched_sizes=True,
        )
        DEFAULT_DEFORMABLE_DETR_DIR.mkdir(parents=True, exist_ok=True)
        processor.save_pretrained(DEFAULT_DEFORMABLE_DETR_DIR)
        model.save_pretrained(DEFAULT_DEFORMABLE_DETR_DIR)
        manifest["deformable_detr"] = str(DEFAULT_DEFORMABLE_DETR_DIR)
    except Exception as exc:
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=args.deformable_detr_repo,
                local_dir=DEFAULT_DEFORMABLE_DETR_DIR,
                local_dir_use_symlinks=False,
            )
            manifest["deformable_detr"] = (
                f"{DEFAULT_DEFORMABLE_DETR_DIR} (raw HuggingFace snapshot; "
                f"install transformers before fine-tuning: {exc})"
            )
        except Exception as hf_exc:
            manifest["deformable_detr"] = f"failed: transformers={exc}; huggingface_hub={hf_exc}"

    write_json(args.output_dir / "external_pretrained_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def export_yolo_dataset(args) -> Path:
    """Export current VinDr train.csv/splits into Ultralytics YOLO label format."""
    root = args.data_root
    csv_path = root / "train.csv"
    splits_path = root / "splits.json"
    if not csv_path.exists() or not splits_path.exists():
        raise FileNotFoundError("YOLO/RT-DETR export needs prepared data_root with train.csv and splits.json")
    prepare_config = read_json(root / "prepare_config.json", {})
    if int(prepare_config.get("max_images") or 0) > 0:
        print(f"[WARNING] prepared data_root was built with max_images={prepare_config.get('max_images')}; "
              "this is a subset/smoke cache and should not be used for full mAP training.")
    df = pd.read_csv(csv_path)
    splits = read_json(splits_path, {})
    out = args.external_dataset_dir
    out.mkdir(parents=True, exist_ok=True)
    for stale_subdir in ("images", "labels"):
        stale_path = out / stale_subdir
        if stale_path.exists():
            shutil.rmtree(stale_path)
    names = {i: CLASS_NAMES[i] for i in range(NUM_CLASSES)}
    for split, ids in splits.items():
        image_dir = out / "images" / split
        label_dir = out / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        groups = {str(image_id): g for image_id, g in df[df.image_id.astype(str).isin(ids)].groupby("image_id")}
        for image_id in ids:
            image_id = str(image_id)
            src = find_image(root, image_id)
            dst_img = image_dir / f"{image_id}{src.suffix.lower()}"
            copy_or_link(src, dst_img)
            image = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                image = read_cxr(src)
                h, w = image.shape[:2]
            else:
                h, w = image.shape[:2]
            rows = groups.get(image_id, pd.DataFrame())
            abnormal = rows[rows.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"]) if len(rows) else rows
            lines = []
            for _, row in abnormal.iterrows():
                cls = int(row.class_id)
                x1 = float(np.clip(row.x_min, 0, w))
                y1 = float(np.clip(row.y_min, 0, h))
                x2 = float(np.clip(row.x_max, 0, w))
                y2 = float(np.clip(row.y_max, 0, h))
                if x2 <= x1 or y2 <= y1:
                    continue
                xc = ((x1 + x2) * 0.5) / max(w, 1)
                yc = ((y1 + y2) * 0.5) / max(h, 1)
                bw = (x2 - x1) / max(w, 1)
                bh = (y2 - y1) / max(h, 1)
                lines.append(f"{cls} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}")
            (label_dir / f"{image_id}.txt").write_text("\n".join(lines), encoding="utf-8")
    yaml_path = out / "vindr_cxr.yaml"
    yaml_path.write_text(
        "path: " + str(out.resolve()).replace("\\", "/") + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {NUM_CLASSES}\n"
        "names:\n" + "".join(f"  {i}: {name}\n" for i, name in names.items()),
        encoding="utf-8",
    )
    return yaml_path


def train_ultralytics_external(args, family: str) -> None:
    yaml_path = export_yolo_dataset(args)
    from ultralytics import YOLO, RTDETR
    register_ultralytics_custom_layers()
    fine_tune_from_old = False
    def same_checkpoint(left: Path, right: Path) -> bool:
        try:
            return left.exists() and right.exists() and left.resolve() == right.resolve()
        except OSError:
            return False

    if family == "yolov10l":
        requested = Path(args.yolov10l_ckpt) if args.yolov10l_ckpt else DEFAULT_YOLOV10L_CKPT
        if DEFAULT_YOLOV10L_FINETUNED.exists() and requested == DEFAULT_YOLOV10L_CKPT:
            requested = DEFAULT_YOLOV10L_FINETUNED
            fine_tune_from_old = True
        ckpt = resolve_checkpoint_path(requested)
        fine_tune_from_old = fine_tune_from_old or same_checkpoint(ckpt, DEFAULT_YOLOV10L_FINETUNED)
        model = YOLO(str(ckpt if ckpt.exists() else "yolov10l.pt"))
        name = "yolov10l_vindr"
    elif family == "yolov10l_p2":
        ckpt_path = PROJECT_ROOT / "configs" / "yolov10l_p2.yaml"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing P2 expert config: {ckpt_path}")
        model = YOLO(str(ckpt_path))
        if args.yolov10l_ckpt:
            requested = Path(args.yolov10l_ckpt)
        elif DEFAULT_YOLOV10L_FINETUNED.exists():
            requested = DEFAULT_YOLOV10L_FINETUNED
        else:
            requested = DEFAULT_YOLOV10L_CKPT
        pretrained = resolve_checkpoint_path(requested)
        if pretrained.exists():
            try:
                model.load(str(pretrained))
                fine_tune_from_old = same_checkpoint(pretrained, DEFAULT_YOLOV10L_FINETUNED)
                print(f"[P2Expert] loaded pretrained weights from {pretrained}; "
                      "P2 head layers are new and will initialize randomly.")
            except Exception as exc:
                print(f"[P2Expert] partial pretrained load failed from {pretrained}: {exc}")
        model.info()
        name = "yolov10l_p2_small_expert"
    elif family == "yolo11l":
        ckpt = resolve_checkpoint_path(Path(args.yolo11l_ckpt) if args.yolo11l_ckpt else DEFAULT_YOLO11L_CKPT)
        model = YOLO(str(ckpt if ckpt.exists() else "yolo11l.pt"))
        name = "yolo11l_vindr"
    elif family == "rtdetr_l":
        requested = Path(args.rtdetr_l_ckpt) if args.rtdetr_l_ckpt else DEFAULT_RTDETRL_CKPT
        if DEFAULT_RTDETRL_FINETUNED.exists() and requested == DEFAULT_RTDETRL_CKPT:
            requested = DEFAULT_RTDETRL_FINETUNED
            fine_tune_from_old = True
        ckpt = resolve_checkpoint_path(requested)
        fine_tune_from_old = fine_tune_from_old or same_checkpoint(ckpt, DEFAULT_RTDETRL_FINETUNED)
        model = RTDETR(str(ckpt if ckpt.exists() else "rtdetr-l.pt"))
        name = "rtdetr_l_vindr"
    else:
        raise ValueError(f"unknown ultralytics external family: {family}")
    last_checkpoint = args.external_output_dir / name / "weights" / "last.pt"
    if args.auto_resume and last_checkpoint.exists():
        model = RTDETR(str(last_checkpoint)) if family == "rtdetr_l" else YOLO(str(last_checkpoint))
        fine_tune_from_old = False
    if family == "rtdetr_l":
        external_freeze = args.rtdetr_freeze
        external_lr = args.external_lr * args.rtdetr_lr_multiplier
        external_epochs = max(args.external_epochs, args.rtdetr_min_epochs)
    elif family == "yolov10l_p2":
        external_freeze = 0
        external_lr = args.external_lr * 1.5
        external_epochs = max(args.external_epochs, 60)
    else:
        external_freeze = args.external_freeze
        external_lr = args.external_lr
        external_epochs = args.external_epochs
    if fine_tune_from_old:
        external_lr *= 0.3
        print(f"[ExternalFineTune] initialized {family} from existing VinDr checkpoint; lr0={external_lr:g}")
    train_kwargs = {
        "data": str(yaml_path),
        "imgsz": args.image_size,
        "epochs": external_epochs,
        "batch": args.external_batch_size,
        "workers": args.num_workers,
        "project": str(args.external_output_dir),
        "name": name,
        "optimizer": "AdamW",
        "lr0": external_lr,
        "weight_decay": args.weight_decay,
        "cos_lr": True,
        "pretrained": True,
        "freeze": external_freeze,
        "amp": args.amp,
        "patience": args.external_patience,
        "close_mosaic": args.no_mosaic_epochs,
        "mosaic": 0.3,
        "erasing": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.2,
        "degrees": 0.0,
        "translate": 0.05,
        "scale": 0.3,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "exist_ok": True,
        "resume": bool(args.auto_resume and last_checkpoint.exists()),
    }
    if family == "yolov10l_p2":
        train_kwargs.update({"box": 9.0, "cls": 0.7, "dfl": 1.5})
    loss_module = None
    original_bbox_iou = None
    if family == "yolov10l_p2":
        try:
            import inspect
            import ultralytics.utils.loss as loss_module

            original_bbox_iou = loss_module.bbox_iou
            if "EIoU" in inspect.signature(original_bbox_iou).parameters:
                def patched_bbox_iou(box1, box2, xywh=True, **kwargs):
                    kwargs["CIoU"] = False
                    kwargs["EIoU"] = True
                    return original_bbox_iou(box1, box2, xywh=xywh, **kwargs)

                loss_module.bbox_iou = patched_bbox_iou
                print("[P2Expert] patched Ultralytics bbox_iou to use EIoU for YOLOv10-P2 training.")
            else:
                print("[P2Expert] Ultralytics bbox_iou has no EIoU parameter; keeping default CIoU loss.")
                loss_module = None
        except Exception as exc:
            print(f"[P2Expert] AccurEIOU-style monkeypatch skipped: {exc}")
            loss_module = None
    try:
        result = model.train(**train_kwargs)
    finally:
        if loss_module is not None and original_bbox_iou is not None:
            loss_module.bbox_iou = original_bbox_iou
    print(result)


class DeformableDetrVinDrDataset(Dataset):
    def __init__(self, data_root: Path, split_ids: Sequence[str], df: pd.DataFrame, processor, image_size: int):
        self.data_root = data_root
        self.ids = list(split_ids)
        self.groups = {str(image_id): g for image_id, g in df.groupby("image_id")}
        self.processor = processor
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        image_id = str(self.ids[index])
        image = read_cxr(find_image(self.data_root, image_id))
        image, meta = letterbox(image, self.image_size)
        image_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        image_rgb = np.repeat(image_uint8[..., None], 3, axis=2)
        group = self.groups.get(image_id, pd.DataFrame())
        abnormal = group[group.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"]) if len(group) else group
        boxes_raw = abnormal[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32) if len(abnormal) else np.zeros((0, 4), np.float32)
        labels_raw = abnormal["class_id"].to_numpy(np.int64) if len(abnormal) else np.zeros((0,), np.int64)
        boxes, valid = transform_boxes(boxes_raw, meta, self.image_size)
        labels = labels_raw[valid]
        annotations = []
        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = (box * self.image_size).tolist()
            annotations.append({
                "bbox": [x1, y1, max(x2 - x1, 1.0), max(y2 - y1, 1.0)],
                "category_id": int(label),
                "area": float(max(x2 - x1, 1.0) * max(y2 - y1, 1.0)),
                "iscrowd": 0,
            })
        encoded = self.processor(
            images=image_rgb,
            annotations={"image_id": index, "annotations": annotations},
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in encoded.items()}


def deformable_collate(batch):
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    pixel_mask = torch.stack([item["pixel_mask"] for item in batch]) if "pixel_mask" in batch[0] else None
    labels = [item["labels"] for item in batch]
    out = {"pixel_values": pixel_values, "labels": labels}
    if pixel_mask is not None:
        out["pixel_mask"] = pixel_mask
    return out


def train_deformable_detr_external(args) -> None:
    from transformers import AutoImageProcessor, DeformableDetrForObjectDetection
    source = args.deformable_detr_ckpt if args.deformable_detr_ckpt else (str(DEFAULT_DEFORMABLE_DETR_DIR) if DEFAULT_DEFORMABLE_DETR_DIR.exists() else args.deformable_detr_repo)
    processor = AutoImageProcessor.from_pretrained(source)
    model = DeformableDetrForObjectDetection.from_pretrained(
        source,
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True,
    )
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = any(token in name for token in args.deformable_unfreeze_patterns)
    device = resolve_device(args.device, args.require_cuda)
    model.to(device)
    df = pd.read_csv(args.data_root / "train.csv")
    splits = read_json(args.data_root / "splits.json", {})
    train_ds = DeformableDetrVinDrDataset(args.data_root, splits["train"], df, processor, args.image_size)
    val_ds = DeformableDetrVinDrDataset(args.data_root, splits["val"], df, processor, args.image_size)
    train_loader = DataLoader(train_ds, batch_size=args.external_batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=deformable_collate)
    val_loader = DataLoader(val_ds, batch_size=args.external_batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=deformable_collate)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.external_lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best_val = float("inf")
    out_dir = args.external_output_dir / "deformable_detr_vindr"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "last_training.pt"
    start_epoch = 0
    if args.auto_resume and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state.get("epoch", 0))
        best_val = float(state.get("best_val", best_val))
        print(f"resumed deformable_detr from {state_path} epoch={start_epoch} best_val={best_val:.4f}")
    for epoch in range(start_epoch, args.external_epochs):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader):
            if args.steps_per_epoch and step >= args.steps_per_epoch:
                break
            batch = {k: ([{kk: vv.to(device) for kk, vv in item.items()} for item in v] if k == "labels" else v.to(device)) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())
            if step % args.log_every == 0:
                print(f"deformable_detr epoch={epoch} step={step} loss={running / (step + 1):.4f}")
        model.eval()
        val_loss, seen = 0.0, 0
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                if args.map_steps and step >= args.map_steps:
                    break
                batch = {k: ([{kk: vv.to(device) for kk, vv in item.items()} for item in v] if k == "labels" else v.to(device)) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    val_loss += float(model(**batch).loss.detach().cpu())
                seen += 1
        val_loss /= max(seen, 1)
        print(f"deformable_detr val epoch={epoch} loss={val_loss:.4f}")
        if val_loss <= best_val:
            best_val = val_loss
            model.save_pretrained(out_dir / "best")
            processor.save_pretrained(out_dir / "best")
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch + 1,
            "best_val": best_val,
        }, state_path)
    model.save_pretrained(out_dir / "last")
    processor.save_pretrained(out_dir / "last")


class TorchvisionDetectionDataset(Dataset):
    def __init__(self, data_root: Path, split_ids: Sequence[str], df: pd.DataFrame, image_size: int, train: bool):
        self.data_root = data_root
        self.ids = list(split_ids)
        self.groups = {str(image_id): g for image_id, g in df.groupby("image_id")}
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        image_id = str(self.ids[index])
        image = read_cxr(find_image(self.data_root, image_id))
        image, meta = letterbox(image, self.image_size)
        group = self.groups.get(image_id, pd.DataFrame())
        abnormal = group[group.class_id != NO_FINDING_CLASS_ID].dropna(subset=["x_min", "y_min", "x_max", "y_max"]) if len(group) else group
        boxes_raw = abnormal[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float32) if len(abnormal) else np.zeros((0, 4), np.float32)
        labels_raw = abnormal["class_id"].to_numpy(np.int64) if len(abnormal) else np.zeros((0,), np.int64)
        boxes, valid = transform_boxes(boxes_raw, meta, self.image_size)
        labels = labels_raw[valid] + 1
        if self.train and random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            if len(boxes):
                x1 = 1.0 - boxes[:, 2].copy()
                x2 = 1.0 - boxes[:, 0].copy()
                boxes[:, 0], boxes[:, 2] = x1, x2
        image_tensor = torch.from_numpy(image).float().unsqueeze(0).repeat(3, 1, 1)
        target = {
            "boxes": torch.from_numpy(boxes * float(self.image_size)).float(),
            "labels": torch.from_numpy(labels).long(),
            "image_id": torch.tensor([index], dtype=torch.long),
        }
        return image_tensor, target


def torchvision_collate(batch):
    return [item[0] for item in batch], [item[1] for item in batch]


def build_fasterrcnn_external_model(args, pretrained: bool = True) -> nn.Module:
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, trainable_backbone_layers=args.fasterrcnn_trainable_backbone_layers)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES + 1)
    return model


def train_fasterrcnn_external(args) -> None:
    device = resolve_device(args.device, args.require_cuda)
    df = pd.read_csv(args.data_root / "train.csv")
    splits = read_json(args.data_root / "splits.json", {})
    train_ds = TorchvisionDetectionDataset(args.data_root, splits["train"], df, args.image_size, train=True)
    val_ds = TorchvisionDetectionDataset(args.data_root, splits["val"], df, args.image_size, train=False)
    kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory and torch.cuda.is_available(),
        "collate_fn": torchvision_collate,
    }
    train_loader = DataLoader(train_ds, batch_size=args.external_batch_size, shuffle=True, **kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.external_batch_size, shuffle=False, **kwargs)
    model = build_fasterrcnn_external_model(args, pretrained=True).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.external_lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    out_dir = args.external_output_dir / "fasterrcnn_fpn_vindr"
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    best_ckpt = out_dir / "best.pt"
    start_epoch, best_val = 0, float("inf")
    if args.auto_resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val = float(ckpt.get("best_val", best_val))
        print(f"resumed fasterrcnn from {last_ckpt} epoch={start_epoch} best_val={best_val:.4f}")

    for epoch in range(start_epoch, args.external_epochs):
        model.train()
        running = 0.0
        for step, (images, targets) in enumerate(train_loader):
            if args.steps_per_epoch and step >= args.steps_per_epoch:
                break
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                losses = model(images, targets)
                loss = sum(value for value in losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())
            if step % args.log_every == 0:
                print(f"fasterrcnn epoch={epoch} step={step} loss={running / (step + 1):.4f}")

        model.train()
        val_loss, seen = 0.0, 0
        with torch.no_grad():
            for step, (images, targets) in enumerate(val_loader):
                if args.map_steps and step >= args.map_steps:
                    break
                images = [img.to(device, non_blocking=True) for img in images]
                targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
                losses = model(images, targets)
                val_loss += float(sum(value for value in losses.values()).detach().cpu())
                seen += 1
        val_loss /= max(seen, 1)
        print(f"fasterrcnn val epoch={epoch} loss={val_loss:.4f}")
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1, "best_val": min(best_val, val_loss)}
        torch.save(state, last_ckpt)
        if val_loss <= best_val:
            best_val = val_loss
            torch.save(state, best_ckpt)


def run_train_external(args) -> None:
    download_external_detector_pretrained(args)
    if args.external_model in {"yolov10l", "all"}:
        train_ultralytics_external(args, "yolov10l")
    if args.external_model in {"yolo11l", "all"}:
        train_ultralytics_external(args, "yolo11l")
    if args.external_model in {"rtdetr_l", "all"}:
        train_ultralytics_external(args, "rtdetr_l")
    if args.external_model in {"deformable_detr", "all"}:
        train_deformable_detr_external(args)
    if args.external_model in {"fasterrcnn_fpn", "all"}:
        train_fasterrcnn_external(args)


def run_train_experts(args) -> None:
    download_external_detector_pretrained(args)
    original_image_size = args.image_size
    yolo_best = args.external_output_dir / "yolov10l_vindr" / "weights" / "best.pt"
    p2_best = args.external_output_dir / "yolov10l_p2_small_expert" / "weights" / "best.pt"
    rtdetr_best = args.external_output_dir / "rtdetr_l_vindr" / "weights" / "best.pt"
    try:
        if args.expert in {"small", "all"}:
            args.image_size = int(args.small_expert_imgsz or original_image_size)
            if args.image_size > original_image_size:
                print(f"[TrainExperts] WARNING: small expert imgsz {args.image_size} > prepared image_size {original_image_size}; "
                      "this is an upscale of cached images unless data was prepared at that resolution.")
            if p2_best.exists() and args.reuse_external_finetuned:
                print(f"[TrainExperts] reuse small expert: {p2_best}")
            else:
                train_ultralytics_external(args, "yolov10l_p2")
            args.image_size = original_image_size
        if args.expert in {"regional", "all"}:
            args.image_size = int(args.regional_expert_imgsz or original_image_size)
            if args.image_size > original_image_size:
                print(f"[TrainExperts] WARNING: regional expert imgsz {args.image_size} > prepared image_size {original_image_size}; "
                      "this is an upscale of cached images unless data was prepared at that resolution.")
            if rtdetr_best.exists() and args.reuse_external_finetuned:
                print(f"[TrainExperts] reuse regional expert: {rtdetr_best}")
            else:
                train_ultralytics_external(args, "rtdetr_l")
            args.image_size = original_image_size
        if args.expert in {"large", "all"}:
            args.image_size = int(args.large_expert_imgsz or original_image_size)
            if args.image_size > original_image_size:
                print(f"[TrainExperts] WARNING: large expert imgsz {args.image_size} > prepared image_size {original_image_size}; "
                      "this is an upscale of cached images unless data was prepared at that resolution.")
            if yolo_best.exists() and args.reuse_external_finetuned:
                print(f"[TrainExperts] reuse large expert: {yolo_best}")
            else:
                train_ultralytics_external(args, "yolov10l")
            args.image_size = original_image_size
    finally:
        args.image_size = original_image_size


def run_ablate_light(args) -> None:
    """Short controlled ablation to pick risky modules before full training."""
    root = args.output_dir / "ablate_light"
    variants = [
        ("full", {}),
        ("no_fahg_msplc", {"use_fahg": False, "use_msplc": False}),
        ("no_label_gcn", {"use_label_gcn": False}),
        ("wbf_labels", {"label_mode": "wbf", "force_prepare": True}),
    ]
    summary = []
    for name, overrides in variants:
        run_args = copy.deepcopy(args)
        run_args.stage = "train"
        run_args.output_dir = root / name
        run_args.prepared_root = root / f"prepared_{name}"
        run_args.epochs = min(args.epochs, args.ablate_epochs)
        run_args.steps_per_epoch = min(args.steps_per_epoch, args.ablate_steps)
        run_args.eval_every = max(1, min(args.eval_every, 1))
        run_args.final_full_eval = False
        run_args.final_tta = False
        run_args.visualize = False
        run_args.include_external_ensemble = False
        run_args.semi_supervised = False
        run_args.auto_resume = False
        if args.ablate_max_images:
            run_args.max_images = args.ablate_max_images
        for key, value in overrides.items():
            setattr(run_args, key, value)
        print(f"[AblateLight] running {name}: {overrides}")
        train(run_args)
        metrics = read_json(run_args.output_dir / "val_metrics.json", {})
        summary.append({
            "variant": name,
            "overrides": overrides,
            "mAP50": metrics.get("mAP50", 0.0),
            "mAP40": metrics.get("mAP40", 0.0),
            "mAP50_95": metrics.get("mAP50_95", 0.0),
            "output_dir": str(run_args.output_dir),
        })
    summary.sort(key=lambda row: row["mAP50"], reverse=True)
    write_json(root / "summary.json", summary)
    print("[AblateLight] summary:")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Hybrid CXR detector")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "Hybrid_model_CXR")
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--stage", choices=["train", "prepare", "download-pretrained", "download-external-pretrained", "train-external", "train-experts", "ensemble-eval", "ensemble-experts", "train-ensemble", "ablate-light"], default="train")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--auto-prepare", action="store_true", default=True)
    parser.add_argument("--no-auto-prepare", dest="auto_prepare", action="store_false")
    parser.add_argument("--input-preprocessed", action="store_true")
    parser.add_argument("--use-clahe", action="store_true")
    parser.add_argument("--albumentations", action="store_true", default=True)
    parser.add_argument("--no-albumentations", dest="albumentations", action="store_false")
    parser.add_argument("--mosaic-prob", type=float, default=0.15, help="Conservative CXR mosaic probability during training; set 0 to disable.")
    parser.add_argument("--no-mosaic-epochs", type=int, default=30, help="Disable mosaic for the final N epochs so the head re-learns clean global CXR anatomy before convergence (0 to keep mosaic for all epochs).")
    parser.add_argument("--label-mode", choices=["wbf", "bdc_wbf", "repeated", "hybrid"], default="hybrid", help="Training labels: WBF consensus, BDC-inspired reliability WBF, repeated raw radiologist boxes, or hybrid common-WBF/small-repeated labels.")
    parser.add_argument("--wbf-iou", type=float, default=0.50)
    parser.add_argument("--image-size", type=int, default=896)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--prepare-batch-size", type=int, default=16)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 4))
    parser.add_argument("--pin-memory", action="store_true", default=True)
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.add_argument("--persistent-workers", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=7e-4)
    parser.add_argument("--no-finding-sample-weight", type=float, default=0.35, help="WeightedRandomSampler weight for pure No Finding images.")
    parser.add_argument("--rare-sample-weight", type=float, default=3.0, help="Minimum sample weight for images containing any rare class.")
    parser.add_argument("--small-sample-weight", type=float, default=2.5, help="Minimum sample weight for images containing any small-lesion class.")
    parser.add_argument("--rare-small-sample-weight", type=float, default=4.0, help="Minimum sample weight for images containing rare and small-lesion classes.")
    parser.add_argument("--multilabel-sample-boost", type=float, default=0.35, help="Extra sampler boost for images with multiple abnormal classes: 1 + boost*log2(num_classes).")
    parser.add_argument("--max-class-sample-weight", type=float, default=4.0, help="Cap for inverse-frequency class-balance component.")
    parser.add_argument("--max-sample-weight", type=float, default=6.0, help="Final cap for any image sample weight to avoid oversampling a tiny subset.")
    parser.add_argument("--warmup-steps", type=int, default=800)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9995, help="Target/asymptotic EMA decay; actual decay ramps up from ~0 over --ema-warmup-steps.")
    parser.add_argument("--ema-warmup-steps", type=int, default=2000, help="Steps for EMA decay to ramp from near-0 up to --ema-decay; lower = EMA stabilizes sooner but tracks the raw model less closely early on.")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--use-fahg", action="store_true", default=True, help="Enable FFT-domain Frequency-Adaptive Hybrid Gate in FeatureEnhancer/BiFPN.")
    parser.add_argument("--no-fahg", dest="use_fahg", action="store_false")
    parser.add_argument("--use-msplc", action="store_true", default=True, help="Enable Multi-Scale Parallel Large Convolution in FeatureEnhancer/BiFPN.")
    parser.add_argument("--no-msplc", dest="use_msplc", action="store_false")
    parser.add_argument("--use-label-gcn", action="store_true", default=True, help="CheXGCN-style label co-occurrence propagation in the classification logits.")
    parser.add_argument("--no-label-gcn", dest="use_label_gcn", action="store_false")
    parser.add_argument("--label-gcn-smoothing", type=float, default=0.05)
    parser.add_argument("--use-aux-cls", action="store_true", default=True, help="Add a lightweight image-level multi-label auxiliary head to reduce class confusion and false positives.")
    parser.add_argument("--no-aux-cls", dest="use_aux_cls", action="store_false")
    parser.add_argument("--lambda-aux-cls", type=float, default=0.20, help="Weight for the image-level multi-label auxiliary classification loss.")
    parser.add_argument("--aux-cls-dropout", type=float, default=0.20)
    parser.add_argument("--reg-max", type=int, default=16)
    parser.add_argument("--strides", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--lambda-cls", type=float, default=1.3)
    parser.add_argument("--lambda-box", type=float, default=1.5)
    parser.add_argument("--lambda-nwd", type=float, default=0.50)
    parser.add_argument("--nwd-constant", type=float, default=0.25)
    parser.add_argument("--nwd-small-boost", type=float, default=0.75)
    parser.add_argument("--lambda-dfl", type=float, default=0.5)
    parser.add_argument("--lambda-cent", type=float, default=0.5)
    parser.add_argument("--neg-cent-ratio", type=float, default=3.0, help="Negative:positive sample ratio for hard-negative centerness supervision")
    parser.add_argument("--lambda-cent-neg", type=float, default=0.3)
    parser.add_argument("--min-quality-target", type=float, default=0.20)
    parser.add_argument("--lambda-nf", type=float, default=0.03)
    parser.add_argument("--nf-tau", type=float, default=0.05)
    parser.add_argument("--log-loss-components", action="store_true", default=True)
    parser.add_argument("--no-log-loss-components", dest="log_loss_components", action="store_false")
    parser.add_argument("--score-thresh", type=float, default=0.008)
    parser.add_argument("--final-score-thresh", type=float, default=0.015)
    parser.add_argument("--image-gate-power", type=float, default=0.5)
    parser.add_argument("--no-image-gate", dest="use_image_gate", action="store_false", default=True)
    parser.add_argument("--auto-calibrate", action="store_true", default=True, help="Tune per-class thresholds/temperatures from validation predictions after eval.")
    parser.add_argument("--no-auto-calibrate", dest="auto_calibrate", action="store_false")
    parser.add_argument("--hard-negative-mining", action="store_true", default=True, help="Boost images with high-confidence false positives after validation.")
    parser.add_argument("--no-hard-negative-mining", dest="hard_negative_mining", action="store_false")
    parser.add_argument("--hard-negative-limit", type=int, default=512)
    parser.add_argument("--hard-negative-weight", type=float, default=1.8)
    parser.add_argument("--hard-negative-class-weight", type=float, default=1.25)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--soft-nms", action="store_true", default=True)
    parser.add_argument("--hard-nms", dest="soft_nms", action="store_false")
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=40)
    parser.add_argument("--pre-nms-topk", type=int, default=1500)
    parser.add_argument("--tta", action="store_true", default=True, help="Use horizontal flip TTA and class-wise WBF for evaluation/inference.")
    parser.add_argument("--no-tta", dest="tta", action="store_false")
    parser.add_argument("--tta-wbf-iou", type=float, default=0.55)
    parser.add_argument("--map-steps", type=int, default=0)
    parser.add_argument(
        "--rare-eval-min-images",
        type=int,
        default=100,
        help="Classes with fewer than N images in the full dataset are excluded from the secondary mAP_no_rare metric (still included in the primary full-class mAP).",
    )
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--early-stop-patience", type=int, default=6, help="Stop training after this many eval rounds (each --eval-every epochs) without mAP50 improvement. 0 disables early stopping.")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.001, help="Minimum mAP50 increase over the current best to count as an improvement for early stopping / best.pt updates.")
    parser.add_argument("--final-full-eval", action="store_true", default=True, help="Always run full validation/test metrics at the end for reporting.")
    parser.add_argument("--no-final-full-eval", dest="final_full_eval", action="store_false")
    parser.add_argument("--final-tta", action="store_true", default=True, help="Run final validation/test with TTA for report metrics.")
    parser.add_argument("--no-final-tta", dest="final_tta", action="store_false")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--channels-last", action="store_true", default=True)
    parser.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cxr-pretrained", action="store_true", default=True)
    parser.add_argument("--no-cxr-pretrained", dest="cxr_pretrained", action="store_false")
    parser.add_argument("--pretrained-seg", action="store_true", default=True)
    parser.add_argument("--no-pretrained-seg", dest="pretrained_seg", action="store_false")
    parser.add_argument("--chexmask-csv", type=Path, default=DEFAULT_CHEXMASK_CSV, help="Optional CheXmask RLE CSV; preferred for train images because it avoids segmentation inference.")
    parser.add_argument("--chexmask-ckpt", type=str, default="", help="Optional compatible lung-heart segmentation checkpoint for new images.")
    parser.add_argument("--backbone-ckpt", type=str, default="", help="Optional CXR-pretrained DenseNet121 feature checkpoint.")
    parser.add_argument("--bone-ckpt", type=str, default=str(DEFAULT_BONE_CKPT) if DEFAULT_BONE_CKPT.exists() else "", help="Pretrained ResNet-BS checkpoint.")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--distill-teacher", type=str, default="", help="Optional Hybrid best.pt teacher checkpoint for logit distillation into the current student.")
    parser.add_argument("--lambda-distill", type=float, default=0.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--semi-supervised", action="store_true", default=True, help="Enable EMA teacher pseudo-label training on unlabeled CXR images when --unlabeled-root exists.")
    parser.add_argument("--no-semi-supervised", dest="semi_supervised", action="store_false")
    parser.add_argument("--unlabeled-root", type=Path, default=PROJECT_ROOT / "nih_unlabeled", help="Folder containing unlabeled CXR images such as NIH ChestX-ray14.")
    parser.add_argument("--max-unlabeled-images", type=int, default=None)
    parser.add_argument("--unlabeled-batch-size", type=int, default=8)
    parser.add_argument("--semi-burn-in-epochs", type=int, default=8)
    parser.add_argument("--semi-ramp-epochs", type=int, default=8)
    parser.add_argument("--lambda-unsup", type=float, default=0.35)
    parser.add_argument("--pseudo-score-thresh", type=float, default=0.35)
    parser.add_argument("--pseudo-score-thresh-rare", type=float, default=0.25)
    parser.add_argument("--pseudo-max-boxes", type=int, default=30)
    parser.add_argument("--ensemble-checkpoints", type=Path, nargs="+", default=[], help="Paths to best.pt from N independently trained models (different --seed each), used only with --stage ensemble-eval. Their boxes are WBF-fused together per image.")
    parser.add_argument("--ensemble-seeds", type=int, nargs="+", default=[42, 43, 44], help="Seeds used by --stage train-ensemble to train independent members before WBF ensemble evaluation.")
    parser.add_argument("--ensemble-root", type=Path, default=PROJECT_ROOT / "runs" / "Hybrid_model_CXR_ensemble", help="Root output directory for --stage train-ensemble members and ensemble metrics.")
    parser.add_argument("--external-model", choices=["yolov10l", "yolo11l", "rtdetr_l", "deformable_detr", "fasterrcnn_fpn", "all"], default="all")
    parser.add_argument("--expert", choices=["small", "regional", "large", "all"], default="all")
    parser.add_argument("--external-pretrain-dir", type=Path, default=DEFAULT_EXTERNAL_PRETRAIN_DIR)
    parser.add_argument("--external-dataset-dir", type=Path, default=PROJECT_ROOT / "runs" / "external_vindr_yolo_dataset")
    parser.add_argument("--external-output-dir", type=Path, default=DEFAULT_EXTERNAL_OUTPUT_DIR)
    parser.add_argument("--raw-data-root", type=Path, default=PROJECT_ROOT / "data", help="Original image root used by SAHI; DICOM files are decoded/windowed before slicing.")
    parser.add_argument("--external-epochs", type=int, default=40)
    parser.add_argument("--external-batch-size", type=int, default=8)
    parser.add_argument("--external-batch-size-768", type=int, default=6)
    parser.add_argument("--external-batch-size-896", type=int, default=4)
    parser.add_argument("--external-lr", type=float, default=1e-4)
    parser.add_argument("--external-freeze", type=int, default=10, help="Ultralytics freeze depth: freeze early layers, leave later backbone/neck/head trainable.")
    parser.add_argument("--external-patience", type=int, default=8)
    parser.add_argument("--external-score-thresh", type=float, default=0.001)
    parser.add_argument("--rtdetr-freeze", type=int, default=0)
    parser.add_argument("--rtdetr-lr-multiplier", type=float, default=2.0)
    parser.add_argument("--rtdetr-min-epochs", type=int, default=60)
    parser.add_argument("--small-expert-imgsz", type=int, default=0, help="0 = use args.image_size default.")
    parser.add_argument("--regional-expert-imgsz", type=int, default=0)
    parser.add_argument("--large-expert-imgsz", type=int, default=0)
    parser.add_argument("--use-sahi", action="store_true", default=False, help="Apply slicing aided inference only to the small YOLO expert during --stage ensemble-experts.")
    parser.add_argument("--sahi-slice-size", type=int, default=1024)
    parser.add_argument("--sahi-overlap", type=float, default=0.25)
    parser.add_argument("--sahi-fuse-iou", type=float, default=0.35)
    parser.add_argument("--expert-ap-keep-ratio", type=float, default=0.98, help="During expert ensemble, keep only experts within this AP50 ratio of the best expert for each class.")
    parser.add_argument("--expert-ap-keep-delta", type=float, default=0.01, help="During expert ensemble, also keep experts within this absolute AP50 gap of the best expert for each class.")
    parser.add_argument("--expert-ap-min", type=float, default=0.001, help="Minimum per-class AP50 required for a non-winning expert to vote in expert ensemble.")
    parser.add_argument("--include-external-ensemble", action="store_true", default=True, help="Default strongest mode: fine-tune YOLOv10-L, RT-DETR-L, Deformable DETR and WBF them with Hybrid checkpoints.")
    parser.add_argument("--no-external-ensemble", dest="include_external_ensemble", action="store_false")
    parser.add_argument("--reuse-external-finetuned", action="store_true", default=True, help="Reuse existing fine-tuned external detector checkpoints instead of retraining them during --stage train-ensemble.")
    parser.add_argument("--no-reuse-external-finetuned", dest="reuse_external_finetuned", action="store_false")
    parser.add_argument("--external-ensemble-yolo", type=Path, default=DEFAULT_YOLOV10L_FINETUNED, help="Fine-tuned YOLOv10-L best.pt used by --stage ensemble-eval/train-ensemble.")
    parser.add_argument("--external-ensemble-yolo11", type=Path, default=DEFAULT_YOLO11L_FINETUNED, help="Fine-tuned YOLO11-L best.pt used by --stage ensemble-eval/train-ensemble.")
    parser.add_argument("--external-ensemble-rtdetr", type=Path, default=DEFAULT_RTDETRL_FINETUNED, help="Fine-tuned RT-DETR-L best.pt used by --stage ensemble-eval/train-ensemble.")
    parser.add_argument("--external-ensemble-deformable", type=Path, default=DEFAULT_DEFORMABLE_DETR_FINETUNED, help="Fine-tuned Deformable DETR folder used by --stage ensemble-eval/train-ensemble.")
    parser.add_argument("--external-ensemble-fasterrcnn", type=Path, default=DEFAULT_FASTER_RCNN_FINETUNED, help="Fine-tuned Faster R-CNN FPN best.pt used by --stage ensemble-eval/train-ensemble.")
    parser.add_argument("--ensemble-calibration", type=Path, default=DEFAULT_ENSEMBLE_CALIBRATION, help="Optional JSON with model_weights, temperatures, thresholds and per-class wbf_iou.")
    parser.add_argument("--yolov10l-ckpt", type=str, default=str(DEFAULT_YOLOV10L_CKPT) if DEFAULT_YOLOV10L_CKPT.exists() else "")
    parser.add_argument("--yolo11l-ckpt", type=str, default=str(DEFAULT_YOLO11L_CKPT) if DEFAULT_YOLO11L_CKPT.exists() else "")
    parser.add_argument("--rtdetr-l-ckpt", type=str, default=str(DEFAULT_RTDETRL_CKPT) if DEFAULT_RTDETRL_CKPT.exists() else "")
    parser.add_argument("--deformable-detr-repo", type=str, default="SenseTime/deformable-detr-with-box-refine-two-stage")
    parser.add_argument("--deformable-detr-ckpt", type=str, default=str(DEFAULT_DEFORMABLE_DETR_DIR) if DEFAULT_DEFORMABLE_DETR_DIR.exists() else "")
    parser.add_argument("--deformable-unfreeze-patterns", nargs="+", default=["layer4", "encoder.layers.5", "decoder"], help="Backbone/name substrings left trainable for Deformable DETR fine-tuning.")
    parser.add_argument("--fasterrcnn-trainable-backbone-layers", type=int, default=3)
    parser.add_argument("--ensemble-image-sizes", type=int, nargs="+", default=[768, 896, 1024], help="Resolution diversity for --stage train-ensemble; cycled across --ensemble-seeds.")
    parser.add_argument("--batch-size-768", type=int, default=10)
    parser.add_argument("--batch-size-896", type=int, default=6)
    parser.add_argument("--batch-size-1024", type=int, default=4)
    parser.add_argument("--auto-resume", action="store_true", default=True)
    parser.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--visualize", action="store_true", default=True)
    parser.add_argument("--no-visualize", dest="visualize", action="store_false")
    parser.add_argument("--visual-count", type=int, default=24)
    parser.add_argument("--ablate-epochs", type=int, default=6)
    parser.add_argument("--ablate-steps", type=int, default=80)
    parser.add_argument("--ablate-max-images", type=int, default=2500)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage in {"train", "prepare", "ensemble-eval", "ensemble-experts", "train-ensemble", "train-external", "train-experts", "ablate-light"}:
        if not args.data_root.exists():
            raise FileNotFoundError(f"data root not found: {args.data_root}")
        if not (args.data_root / "train.csv").exists():
            raise FileNotFoundError(f"missing train.csv under {args.data_root}")
    max_stride = max(args.strides)
    if args.image_size % max_stride != 0:
        raise ValueError(
            f"--image-size {args.image_size} must be divisible by the largest stride {max_stride} "
            f"(P5 feature map would be non-integer otherwise). Try a multiple of {max_stride}, e.g. "
            f"{(args.image_size // max_stride) * max_stride} or {(args.image_size // max_stride + 1) * max_stride}."
        )
    for resolution in args.ensemble_image_sizes:
        if int(resolution) % max_stride != 0:
            raise ValueError(f"--ensemble-image-sizes value {resolution} must be divisible by {max_stride}.")
    if args.smoke:
        if args.stage == "train-ensemble":
            args.ensemble_seeds = args.ensemble_seeds[:1]
            args.include_external_ensemble = False
            args.ensemble_image_sizes = [256]
        if args.stage == "train-experts":
            args.external_epochs = 1
            args.external_batch_size = 2
        if args.stage == "ablate-light":
            args.max_images = args.max_images or 12
        args.epochs = 1
        args.batch_size = 2
        args.image_size = 256
        args.hidden_dim = 64
        args.max_images = args.max_images or 12
        args.steps_per_epoch = 2
        args.map_steps = 1
        args.num_workers = 0
        args.output_dir = args.output_dir / "smoke"
    args.per_class_thresholds = {str(cls): float(value) for cls, value in DEFAULT_SCORE_THRESH_BY_CLASS.items()}
    args.per_class_temperatures = {}
    args.tta_wbf_iou = {str(c): NMS_IOU_BY_CLASS.get(c, 0.55) for c in range(NUM_CLASSES)}
    args.hard_negative_ids = []
    args.hard_negative_classes = []
    return args


def main() -> None:
    args = parse_args()
    if args.stage == "download-pretrained":
        download_pretrained(args)
    elif args.stage == "download-external-pretrained":
        download_external_detector_pretrained(args)
    elif args.stage == "prepare":
        prepare_dataset(args)
    elif args.stage == "train-external":
        run_train_external(args)
    elif args.stage == "train-experts":
        run_train_experts(args)
    elif args.stage == "ensemble-eval":
        run_ensemble_eval(args)
    elif args.stage == "ensemble-experts":
        run_ensemble_experts(args)
    elif args.stage == "train-ensemble":
        run_train_ensemble(args)
    elif args.stage == "ablate-light":
        run_ablate_light(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
