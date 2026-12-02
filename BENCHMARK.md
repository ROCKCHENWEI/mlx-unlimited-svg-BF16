# M5 Max BF16 benchmark

Apple M5 Max (40-core GPU, 128 GiB unified memory), macOS 27.2.1, Python 3.12.12 and MLX 0.32.5. Original Baidu BF16 weights, 2048² global view, greedy decoding. One newly loaded process and three warm runs per fixture with networking denied. Warm figures are medians. OS disk cache was retained. The allocator high-water mark was 12.47 GiB.

| Input | New tokens | Cold load (s) | Warm generation (s) | Warm decode (token/s) |
| --- | ---: | ---: | ---: | ---: |
| Transparent logo | 411 | 2.75 | 2.10 | 290.1 |
| Chinese bar chart | 386 | 2.90 | 2.02 | 304.1 |
| Street scene | 16,444 | 3.07 | 69.62 | 239.6 |
| EXIF portrait | 217 | 2.82 | 1.33 | 313.4 |
| Flat illustration | 504 | 2.75 | 2.36 | 292.4 |

All 20 outputs reached EOS and passed XML validation. Outputs for each fixture matched byte-for-byte across those four runs. The [measurement records](acceptance/m5-benchmark.json) include prefill, time to first token and raw input hashes. The [CPU comparison](parity/report.md) uses a common prefix of 10,032 tokens, with 94.68% top-1 agreement across the 10,033 prediction positions. These figures describe this M5 system and the listed fixtures.

## Reproduce

A separate [10-scene motion-graphics suite](acceptance/svg-capabilities/README.md) checks whether renderable SVGs contain the right assets for animation. It uses different images and a single inference run per fixture.

Download the pinned model from the [quick start](README.md#quick-start). The first and fifth fixtures come from the original MLX test suite. The street photo and its teacher SVG are official gallery assets with source rights governed by that gallery. Download them locally to run that fixture.

```sh
ASSET=https://unlimited-svg.github.io/case-gallery/assets/28b862fa92e58333cd00b64a
curl -fL "$ASSET.jpg" -o acceptance/inputs/03-city.jpg
curl -fL "$ASSET.svg" -o acceptance/inputs/official-city.svg
shasum -a 256 acceptance/inputs/03-city.jpg acceptance/inputs/official-city.svg
```

Expected SHA-256 values are `e71602464913e68ae61de0d42463e59beb4acd27abd644c0f0ec1df7d5888171` (JPG) and `b78098370a34099d99f7687ca70e8148e8744fc7cf209928e47838a0d09879a7` (SVG).

```sh
OUT=$(mktemp -d "${TMPDIR:-/tmp}/unlimited-svg-bench.XXXXXX")
for IMG in acceptance/inputs/[0-9]*; do
  /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
    .venv/bin/python acceptance/bench.py --output "$OUT" "$IMG" || break
done
```

The parent fork's M3 Max and quantized measurements are available at the [upstream commit](https://github.com/vanch007/mlx-unlimited-svg/blob/db94d803e1373349d6c5b1c86a2dff5e4dbcff7b/BENCHMARK.md).
