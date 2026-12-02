"""[INPUT] 本地运行库与轻量数据。
[OUTPUT] 验证根 SVG、长度、保存与 BF16 映射。
[POS] 运行库的边界回归测试。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
from pathlib import Path
from xml.etree.ElementTree import ParseError

import pytest

from mlx_unlimited_svg.preprocess import extract_svg


def test_real_root_is_complete():
    root = '<svg xmlns="http://www.w3.org/2000/svg"><text>中</text><svg><path/></svg><!-- </svg> --></svg>'
    assert extract_svg("before " + root + " tail") == root
    assert extract_svg("prefix <s:svg xmlns:s='http://www.w3.org/2000/svg'/> prose").endswith("/>")
    with pytest.raises((ParseError, ValueError)):
        extract_svg("<svg><svg/></svgX>")
    with pytest.raises((ParseError, ValueError)):
        extract_svg("<svg><svg/>")
    with pytest.raises(ValueError):
        extract_svg('<svg xmlns="urn:other"/>')


def test_token_budget():
    from mlx_unlimited_svg.model import decode_budget
    assert decode_budget(1060, 30000, 32768) == (30000, "max_new_tokens")
    assert decode_budget(32500, 30000, 32768) == (268, "context_limit")
    for request in (0, -1, 30001):
        with pytest.raises(ValueError):
            decode_budget(1060, request, 32768)
    with pytest.raises(ValueError):
        decode_budget(32768, 1, 32768)


def test_atomic_publish_never_clobbers(tmp_path: Path):
    from mlx_unlimited_svg.cli import publish
    out = tmp_path / "emoji.svg"
    publish(out, "first")
    with pytest.raises(FileExistsError):
        publish(out, "second")
    assert out.read_text() == "first"
    assert list(tmp_path.iterdir()) == [out]


def test_quantized_checkpoint_rejected_before_loading(tmp_path: Path):
    import json
    from mlx_unlimited_svg.model import load_model
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"bits": 8}}))
    with pytest.raises(ValueError, match="BF16"):
        load_model(tmp_path, quant="bf16")


def test_decode_stop_conditions():
    import mlx.core as mx
    from types import SimpleNamespace
    from mlx_unlimited_svg.config import UnlimitedSVGConfig
    from mlx_unlimited_svg.model import generate_svg
    from PIL import Image

    class Tokens:
        def encode(self, text, **kwargs):
            return SimpleNamespace(ids=[2])

        def decode(self, ids, **kwargs):
            return "".join({2: "<svg>", 3: "<svg/>", 4: "</svg>"}[i] for i in ids)

    class Fake:
        actual_precision = "bf16"
        weight_sha256 = ""
        cfg = UnlimitedSVGConfig(image_size=64)

        def __init__(self):
            self.steps = iter([2, 3, 4, 1, 1])
            self.model = SimpleNamespace(build_inputs_embeds=lambda *_: mx.zeros((1, 1, 1)))

        def encode_image(self, _):
            return mx.zeros((3, 1))

        def make_cache(self):
            return []

        def __call__(self, **kw):
            return (mx.arange(5) == next(self.steps))[None, None, :].astype(mx.float32)

    def run(**kw):
        return generate_svg(Fake(), Tokens(), Image.new("RGB", (3, 3)), **kw)

    assert run().stats.stop_reason == "eos"
    valid = run(stop_on_svg_end=True)
    assert valid.stats.stop_reason == "svg_end"
    assert valid.svg == "<svg><svg/></svg>"
    limited = run(max_new_tokens=2)
    assert limited.stats.stop_reason == "max_new_tokens"
    assert limited.raw_text == "<svg><svg/>" and limited.svg is None
    assert run(max_new_tokens=3).svg is None
    ticks = iter([False, True])
    cancelled = run(cancel_requested=lambda: next(ticks))
    assert cancelled.raw_text == "<svg>" and cancelled.stats.stop_reason == "cancelled"
    assert cancelled.svg is None


def test_official_zero_sum_preserves_all_placeholder_embeddings():
    from types import SimpleNamespace
    import mlx.core as mx
    import numpy as np
    from PIL import Image
    from mlx_unlimited_svg.model import generate_svg
    from mlx_unlimited_svg.config import UnlimitedSVGConfig

    square = Image.new("RGB", (2048, 2048), "black")
    square.paste("white", (0, 0, 1024, 2048))
    captured = []

    def text_embeddings(ids):
        captured.append(np.asarray(ids))
        return mx.zeros((1, ids.shape[1], 1))

    class Fake:
        cfg = UnlimitedSVGConfig()
        actual_precision = "bf16"
        weight_sha256 = ""
        model = SimpleNamespace(embed_tokens=text_embeddings)

        def encode_image(self, _):
            raise AssertionError("零和图片不可进入视觉编码器")

        def make_cache(self):
            return []

        def __call__(self, *, inputs_embeds, cache):
            assert inputs_embeds.shape == (1, 1059, 1)
            return mx.array([[[0, 1, 0]]])

    tokenizer = SimpleNamespace(encode=lambda *a, **kw: SimpleNamespace(ids=[2]),
                                decode=lambda *a, **kw: "")
    result = generate_svg(Fake(), tokenizer, square, max_new_tokens=1)
    assert result.stats.stop_reason == "eos" and not result.xml_valid
    assert captured[0].tolist()[0] == [0] + [128815] * 1057 + [2]
    assert result.stats.visual_placeholders == 1057
    assert result.stats.visual_tokens == 0 and not result.stats.vision_applied


def test_stream_preserves_multibyte_tokens():
    import mlx.core as mx
    from pathlib import Path
    from types import SimpleNamespace
    from PIL import Image
    from mlx_unlimited_svg.config import UnlimitedSVGConfig
    from mlx_unlimited_svg.model import generate_svg
    from mlx_unlimited_svg.preprocess import load_tokenizer

    model_dir = Path(__file__).resolve().parents[1] / "model"
    if not (model_dir / "tokenizer.json").is_file():
        pytest.skip("百度分词器快照尚未安装")
    tokenizer = load_tokenizer(model_dir)
    content = "<svg><text>龙龘龘</text></svg>"
    ids = tokenizer.encode(content, add_special_tokens=False).ids
    assert "\ufffd" in "".join(tokenizer.decode([token]) for token in ids)

    class Fake:
        cfg = UnlimitedSVGConfig(image_size=64)
        actual_precision = "bf16"
        weight_sha256 = ""
        model = SimpleNamespace(build_inputs_embeds=lambda *_: mx.zeros((1, 1, 1)))
        steps = iter([*ids, 1, 1])

        def encode_image(self, _):
            return mx.zeros((3, 1))

        def make_cache(self):
            return []

        def __call__(self, **kw):
            return (mx.arange(129280) == next(self.steps))[None, None, :].astype(mx.float32)

    chunks = []
    result = generate_svg(Fake(), tokenizer, Image.new("RGB", (3, 3)), on_token=chunks.append)
    assert "".join(chunks) == result.raw_text == content
