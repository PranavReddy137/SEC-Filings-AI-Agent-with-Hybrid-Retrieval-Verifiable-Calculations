"""Pinned BGE-small tokenizer and local ONNX encoder."""

import hashlib
import importlib
import math
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, cast

from cpai.data.models import DataError, identifier
from cpai.data.store import safe_path

REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_SHA256 = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
MODEL_BYTES = 133093490
DIMENSIONS = 384
MODEL_LIMIT = 512

TOKENIZER_BYTES = 711396
TOKENIZER_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

DEFAULT_MODEL = Path(".local/cpai-m2/model")
Backend = Literal["cpu", "coreml"]
ORT_VERSION = "1.24.2"
TOKENIZERS_VERSION = "0.21.4"
NUMPY_VERSION = "2.4.2"


def _asset(root: Path, filename: str, size: int, sha: str) -> Path:
    path = safe_path(root / filename)
    try:
        if not path.is_file() or path.stat().st_size != size:
            raise DataError("retrieval_asset_missing_or_invalid")
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
    except OSError as exc:
        raise DataError("retrieval_asset_unavailable") from exc
    if actual != sha:
        raise DataError("retrieval_asset_digest_mismatch")
    return path


def _load(package: str, required: str) -> Any:
    try:
        if version(package) == required:
            return importlib.import_module(package)
    except (PackageNotFoundError, ImportError) as exc:
        raise DataError("retrieval_runtime_unavailable") from exc
    raise DataError("retrieval_runtime_version_mismatch")


class BgeTokenizer:
    fingerprint = identifier(
        "cpai-bge-tokenizer-v1", REVISION, TOKENIZER_SHA256, TOKENIZERS_VERSION
    )

    def __init__(self, root: Path = DEFAULT_MODEL) -> None:
        path = _asset(root, "tokenizer.json", TOKENIZER_BYTES, TOKENIZER_SHA256)
        package = _load("tokenizers", TOKENIZERS_VERSION)
        try:
            self.tokenizer = package.Tokenizer.from_file(str(path))
        except Exception as exc:
            raise DataError("retrieval_tokenizer_load_failed") from exc
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        if self.pad_id != 0 or self.tokenizer.num_special_tokens_to_add(False) != 2:
            raise DataError("retrieval_tokenizer_configuration")

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text).ids)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return cast(
            list[tuple[int, int]], self.tokenizer.encode(text, add_special_tokens=False).offsets
        )


def validate_vector(vector: Sequence[float]) -> None:
    if len(vector) != DIMENSIONS or any(not math.isfinite(component) for component in vector):
        raise DataError("retrieval_invalid_vector")
    if not math.isclose(math.hypot(*vector), 1.0, abs_tol=2e-5, rel_tol=0):
        raise DataError("retrieval_vector_not_normalized")


class BgeEncoder:
    def __init__(
        self,
        root: Path = DEFAULT_MODEL,
        *,
        backend: Backend = "cpu",
        threads: int = 4,
    ) -> None:
        if backend not in ("cpu", "coreml") or not 1 <= threads <= 8:
            raise DataError("retrieval_invalid_runtime_config")
        model = _asset(root, "model.onnx", MODEL_BYTES, MODEL_SHA256)
        self.tokenizer = BgeTokenizer(root)
        self.np = _load("numpy", NUMPY_VERSION)
        ort = _load("onnxruntime", ORT_VERSION)
        ort.disable_telemetry_events()
        provider = "CoreMLExecutionProvider" if backend == "coreml" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise DataError("retrieval_execution_provider_unavailable")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        providers: list[Any] = ["CPUExecutionProvider"]
        if backend == "coreml":
            providers.insert(
                0,
                (
                    provider,
                    {
                        "ModelFormat": "MLProgram",
                        "MLComputeUnits": "ALL",
                        "RequireStaticInputShapes": "0",
                        "AllowLowPrecisionAccumulationOnGPU": "0",
                    },
                ),
            )
        try:
            self.session = ort.InferenceSession(
                str(model), sess_options=options, providers=providers
            )
        except Exception as exc:
            raise DataError("retrieval_encoder_initialization_failed") from exc
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise DataError("retrieval_execution_provider_unavailable")
        self.profile = identifier(
            "cpai-bge-embedding-v1",
            REVISION,
            MODEL_SHA256,
            self.tokenizer.fingerprint,
            ORT_VERSION,
            NUMPY_VERSION,
            backend,
            threads,
            DIMENSIONS,
            MODEL_LIMIT,
            "float32-cls-l2",
            QUERY_PREFIX,
        )

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        if not 1 <= len(texts) <= 64 or any(not text.strip() for text in texts):
            raise DataError("retrieval_invalid_embedding_batch")
        inputs = [QUERY_PREFIX + text for text in texts] if is_query else list(texts)
        batch = self.tokenizer.tokenizer.encode_batch(inputs)
        width = max(len(row.ids) for row in batch)
        if width > MODEL_LIMIT:
            raise DataError("retrieval_embedding_token_limit")

        def pad(attribute: str, pad_id: int = 0) -> Any:
            lists = [getattr(row, attribute) for row in batch]
            return self.np.asarray(
                [row + [pad_id] * (width - len(row)) for row in lists], dtype=self.np.int64
            )

        feed = {
            "input_ids": pad("ids", self.tokenizer.pad_id),
            "attention_mask": pad("attention_mask"),
            "token_type_ids": pad("type_ids"),
        }
        try:
            result = self.session.run(["last_hidden_state"], feed)[0]
        except Exception as exc:
            raise DataError("retrieval_embedding_execution_failed") from exc
        if result.shape != (len(texts), width, DIMENSIONS) or result.dtype != self.np.float32:
            raise DataError("retrieval_invalid_embedding_shape")
        vectors = result[:, 0, :]
        norms = self.np.linalg.norm(vectors, axis=1, keepdims=True)
        if not self.np.isfinite(norms).all() or (norms <= 0).any():
            raise DataError("retrieval_invalid_embedding_norm")
        encoded = cast(list[list[float]], (vectors / norms).tolist())
        for vector in encoded:
            validate_vector(vector)
        return encoded
