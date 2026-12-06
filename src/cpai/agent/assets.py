"""Pinned upstream artifacts for the local narrative model."""

from pathlib import Path

ROOT = Path(".local/cpai-m3/generator")
MODEL = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
MODEL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
RUNTIME = "b12375"
ARCHIVE = f"llama-{RUNTIME}-bin-macos-arm64.tar.gz"
ARCHIVE_SHA256 = "bdd4a9681383933b1323e5351edbaa2501bede6209c3bd4359c5262339299e47"

QWEN_7B_ROOT = Path(".local/cpai-qwen7b")
QWEN_7B_REPO = "Qwen/Qwen2.5-7B-Instruct-GGUF"
QWEN_7B_REVISION = "bb5d59e06d9551d752d08b292a50eb208b07ab1f"
QWEN_7B_SHARDS = (
    (
        "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
        "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
    ),
    (
        "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
        "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
    ),
)
