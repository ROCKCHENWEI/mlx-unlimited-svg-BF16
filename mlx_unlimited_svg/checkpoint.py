"""[INPUT] 百度 BF16 快照文件与固定摘要。
[OUTPUT] 验证源文件并提供模型身份。
[POS] 加载器与逆映射检查共用的校验入口。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
RUNTIME_VERSION = "0.2.0"
UPSTREAM_COMMIT = "db94d803e1373349d6c5b1c86a2dff5e4dbcff7b"
WEIGHT_FILE = "model-00001-of-000001.safetensors"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "model"
DIGESTS = {
    WEIGHT_FILE: "50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc",
    "config.json": "3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f",
    "model.safetensors.index.json": "7176cc8c588a0f1e0bd4736f6dc0f507520adf197f0380d13a2aea3e4fcd2695",
    "tokenizer.json": "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad",
}


@lru_cache(maxsize=32)
def _sha256(path: Path, inode: int, size: int, mtime_ns: int, ctime_ns: int) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source(directory: Path) -> str:
    if {p.name for p in directory.glob("*.safetensors")} != {WEIGHT_FILE}:
        raise ValueError("需要固定的官方 BF16 权重分片")
    for name, expected in DIGESTS.items():
        path = (directory / name).resolve(strict=True)
        st = path.stat()
        got = _sha256(path, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if got != expected:
            raise ValueError(f"{name} SHA-256 校验失败: {got}")
    return DIGESTS[WEIGHT_FILE]
