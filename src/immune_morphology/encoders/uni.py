"""UNI v1 pathology foundation-model adapter."""

import hashlib
import json
import logging
from collections.abc import Callable, Mapping
from time import perf_counter
from typing import cast

import timm
import torch
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from torch import Tensor, nn

from immune_morphology.core.entities import (
    EncoderMetadata,
    FloatArray,
    ImageArray,
)
from immune_morphology.encoders.device import resolve_device

logger = logging.getLogger(__name__)


def _canonicalize_preprocessing_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize_preprocessing_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_preprocessing_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def _fingerprint_preprocessing(config: Mapping[str, object]) -> str:
    serialized = json.dumps(
        _canonicalize_preprocessing_value(config),
        default=str,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class UNIEncoder:
    """Lazily loaded, frozen UNI v1 encoder with load-stage logging."""

    MODEL_ID = "hf-hub:MahmoodLab/uni"
    MODEL_VERSION = "UNI-v1"
    EMBEDDING_DIM = 1024
    INPUT_SIZE = (3, 224, 224)
    INTERPOLATION = "bilinear"
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)
    CROP_PCT = 1.0
    CROP_MODE = "center"
    PREPROCESSING_CONFIG: Mapping[str, object] = {
        "input_size": INPUT_SIZE,
        "interpolation": INTERPOLATION,
        "mean": MEAN,
        "std": STD,
        "crop_pct": CROP_PCT,
        "crop_mode": CROP_MODE,
    }

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._metadata = EncoderMetadata(
            name="uni_v1",
            model_version=self.MODEL_VERSION,
            embedding_dim=self.EMBEDDING_DIM,
            preprocessing_fingerprint=_fingerprint_preprocessing(
                self.PREPROCESSING_CONFIG
            ),
        )
        self._model: nn.Module | None = None
        self._transform: Callable[[Image.Image], Tensor] | None = None

    @property
    def metadata(self) -> EncoderMetadata:
        return self._metadata

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        started_at = perf_counter()
        cached_weights = try_to_load_from_cache(
            "MahmoodLab/UNI",
            "pytorch_model.bin",
        )
        if isinstance(cached_weights, str):
            logger.info("UNI weight cache hit; no model-weight download is expected")
        else:
            logger.info("UNI weight cache miss; model weights may be downloaded")
        logger.info("Creating the UNI architecture and resolving pretrained weights")
        model_started_at = perf_counter()
        model = timm.create_model(
            self.MODEL_ID,
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
            num_classes=0,
        )
        logger.info(
            "UNI model and weights ready in %.1f s", perf_counter() - model_started_at
        )

        num_features = getattr(model, "num_features", None)
        if not isinstance(num_features, int):
            raise TypeError("UNI model did not expose an integer num_features")
        if num_features != self.metadata.embedding_dim:
            raise ValueError(
                "UNI feature dimension differs from its declared cache metadata: "
                f"{num_features} != {self.metadata.embedding_dim}"
            )

        pretrained_cfg = getattr(model, "pretrained_cfg", None)
        if not isinstance(pretrained_cfg, Mapping):
            raise TypeError("UNI model did not expose a preprocessing configuration")
        resolved_config = resolve_data_config(pretrained_cfg, model=model)
        resolved_contract = {
            key: resolved_config.get(key) for key in self.PREPROCESSING_CONFIG
        }
        if _fingerprint_preprocessing(resolved_contract) != (
            self.metadata.preprocessing_fingerprint
        ):
            raise ValueError(
                "UNI's resolved preprocessing configuration differs from the "
                "versioned preprocessing contract. "
                f"Expected {dict(self.PREPROCESSING_CONFIG)!r}, "
                f"resolved {resolved_contract!r}"
            )
        self._transform = cast(
            Callable[[Image.Image], Tensor],
            create_transform(
                input_size=self.INPUT_SIZE,
                interpolation=self.INTERPOLATION,
                mean=self.MEAN,
                std=self.STD,
                crop_pct=self.CROP_PCT,
                crop_mode=self.CROP_MODE,
                is_training=False,
            ),
        )

        logger.info("Moving UNI to %s", self._device)
        self._model = model.to(self._device)
        self._model.eval()
        self._model.requires_grad_(False)
        logger.info(
            "UNI is ready on %s after %.1f s total",
            self._device,
            perf_counter() - started_at,
        )

    def encode(self, images: ImageArray) -> FloatArray:
        self._ensure_loaded()
        return self._encode_loaded(images)

    @torch.inference_mode()
    def _encode_loaded(self, images: ImageArray) -> FloatArray:
        model = self._model
        transform = self._transform
        if model is None or transform is None:
            raise RuntimeError("UNI must be loaded before encoding")
        batch = torch.stack(
            [transform(Image.fromarray(image).convert("RGB")) for image in images]
        ).to(self._device)
        embeddings = model(batch)
        if not isinstance(embeddings, Tensor):
            raise TypeError("UNI returned a non-tensor output")
        return embeddings.detach().cpu().float().numpy()
