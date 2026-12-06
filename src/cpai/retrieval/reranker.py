"""Offline MiniLM cross-encoder with verified ONNX and tokenizer assets."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import Field, StringConstraints, ValidationError

from cpai.contracts import Contract
from cpai.data.models import DataError, Digest, identifier
from cpai.data.store import read_file, safe_path

from .model import NUMPY_VERSION, ORT_VERSION, TOKENIZERS_VERSION, _asset, _load
from .search import RERANK_DEPTH

REVISION = "eeed17e3bfc6fa06a790f2d12a9501fec587fccf"
MODEL_SHA256 = "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"
ROOT = Path(".local/cpai-m2/reranker")
BATCH = 16
TOKEN_LIMIT = 512
QUERY_LIMIT = TOKEN_LIMIT - 32 - 3


class Assets(Contract):
    revision: Literal["eeed17e3bfc6fa06a790f2d12a9501fec587fccf"]
    license: Literal["apache-2.0"]
    model_bytes: Annotated[int, Field(gt=0, lt=98 * 1024**2)]
    model_sha256: Digest
    tokenizer_bytes: Annotated[int, Field(gt=0, lt=1024**2)]
    tokenizer_git_oid: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    tokenizer_sha256: Digest


class MiniLM:
    def __init__(self, root: Path = ROOT, *, threads: int = 4) -> None:
        if not 1 <= threads <= 8:
            raise DataError("retrieval_invalid_runtime_config")
        try:
            assets = Assets.model_validate_json(
                read_file(safe_path(root / "cpai-assets.json"), 4096)
            )
        except (DataError, OSError, ValidationError):
            raise DataError("retrieval_reranker_assets_unavailable") from None
        if assets.model_sha256 != MODEL_SHA256:
            raise DataError("retrieval_reranker_asset_digest_mismatch")
        model = _asset(root, "model.onnx", assets.model_bytes, MODEL_SHA256)
        path = _asset(root, "tokenizer.json", assets.tokenizer_bytes, assets.tokenizer_sha256)
        self.np = _load("numpy", NUMPY_VERSION)
        ort = _load("onnxruntime", ORT_VERSION)
        tokenizers = _load("tokenizers", TOKENIZERS_VERSION)
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        try:
            self.tokenizer = tokenizers.Tokenizer.from_file(str(path))
            self.tokenizer.enable_truncation(max_length=TOKEN_LIMIT, strategy="only_second")
            self.tokenizer.no_padding()
            self.session = ort.InferenceSession(
                str(model), sess_options=options, providers=["CPUExecutionProvider"]
            )
            self.session.disable_fallback()
        except Exception:
            raise DataError("retrieval_reranker_initialization_failed") from None
        if (
            self.tokenizer.token_to_id("[PAD]") != 0
            or self.tokenizer.num_special_tokens_to_add(True) != 3
            or self.session.get_providers() != ["CPUExecutionProvider"]
            or {item.name for item in self.session.get_inputs()}
            != {"input_ids", "attention_mask", "token_type_ids"}
            or [item.name for item in self.session.get_outputs()] != ["logits"]
        ):
            raise DataError("retrieval_reranker_configuration")
        self.profile = identifier(
            "cpai-minilm-reranker-v1",
            REVISION,
            MODEL_SHA256,
            assets.tokenizer_sha256,
            ORT_VERSION,
            NUMPY_VERSION,
            TOKENIZERS_VERSION,
            BATCH,
            TOKEN_LIMIT,
            threads,
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not 1 <= len(passages) <= RERANK_DEPTH:
            raise DataError("retrieval_invalid_reranker_batch")
        # Retain the entire question and the passage prefix, which carries table/section headers.
        if len(self.tokenizer.encode(query, add_special_tokens=False).ids) > QUERY_LIMIT:
            raise DataError("retrieval_reranker_query_token_limit")
        scores = []
        for start in range(0, len(passages), BATCH):
            batch = self.tokenizer.encode_batch(
                [(query, p) for p in passages[start : start + BATCH]]
            )
            width = max(len(row.ids) for row in batch)

            feed = {
                key: self.np.asarray(
                    [
                        (values := getattr(row, attribute)) + [0] * (width - len(values))
                        for row in batch
                    ],
                    dtype=self.np.int64,
                )
                for key, attribute in (
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                )
            }

            try:
                result = self.session.run(["logits"], feed)[0]
            except Exception:
                raise DataError("retrieval_reranker_execution_failed") from None
            if result.shape != (len(batch), 1) or not self.np.isfinite(result).all():
                raise DataError("retrieval_invalid_reranker_scores")
            scores.extend(cast(list[float], result[:, 0].tolist()))
        return scores
