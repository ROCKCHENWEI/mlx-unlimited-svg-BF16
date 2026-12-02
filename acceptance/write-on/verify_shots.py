"""[INPUT] 隔离运行的 MultiplaneStudio、两个实测 PNG、Chrome。
[OUTPUT] 工作台导出的 JSON、PNG 帧的 H.264 样片和逐项验收数据。
[POS] 通过浏览器的真实编辑与导出入口复跑验收。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""

import argparse
import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image, ImageChops, ImageDraw, ImageFont
from imageio_ffmpeg import get_ffmpeg_exe
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "field-mg" / "inputs"
WIDTH, HEIGHT, FPS, DURATION = 960, 540, 24, 4
INK_REGION = (470, 85, 842, 445)
CASES = {
    "fingerprint": (
        "Fingerprint",
        "BIOMETRIC MARK",
        "Draw the ridges in sequence.",
        "#ebf1fb",
        "#1562af",
        9,
        0.25,
        0.68,
        0.33,
    ),
    "workflow": (
        "Workflow",
        "PROCESS DIAGRAM",
        "Connect two stages in motion.",
        "#edf5ec",
        "#266445",
        3,
        0.16,
        0.96,
        0.53,
    ),
}


def plate(case):
    title, tag, subtitle, _, accent, *_ = case
    im = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(im)
    light, ink = "#f9fcff", "#18304f"
    sans = "/System/Library/Fonts/Avenir Next.ttc"
    mono = "/System/Library/Fonts/Menlo.ttc"
    draw.rounded_rectangle(
        (456, 68, 875, 470), 28, fill=light, outline="#c5d2dc", width=1
    )
    for x in range(481, 856, 21):
        for y in range(93, 454, 21):
            draw.ellipse((x, y, x + 1, y + 1), fill="#c8d3de")
    draw.rounded_rectangle((80, 94, 263, 129), 16, outline=accent)
    draw.text((96, 102), tag, font=ImageFont.truetype(mono, 14), fill=accent)
    draw.text((75, 176), title, font=ImageFont.truetype(sans, 63, index=1), fill=ink)
    draw.text((82, 270), subtitle, font=ImageFont.truetype(sans, 19), fill=ink)
    draw.line((82, 428, 378, 428), fill="#a4b2c4")
    draw.text(
        (82, 441), "VECTOR WRITE-ON", font=ImageFont.truetype(mono, 14), fill=accent
    )
    encoded = io.BytesIO()
    im.save(encoded, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode(
        "ascii"
    )


def state(page):
    response = page.request.get("/api/state")
    assert response.ok
    return response.json()


def command(page, cmd, dry_run=False, revision=None):
    response = page.request.post(
        "/api/command",
        data={
            "revision": state(page)["revision"] if revision is None else revision,
            "command": cmd,
            "dryRun": dry_run,
        },
    )
    assert response.ok, response.text()
    received = response.json()
    if not dry_run:
        page.wait_for_function(
            "(revision) => window.multiplane.getState()?.revision >= revision",
            arg=received["revision"],
        )
    return received


def ink(project):
    return next(layer for layer in project["layers"] if layer["kind"] == "write-on")


def download(page, action, destination):
    page.locator("[data-act=export]").click()
    with page.expect_download(timeout=120000) as result:
        page.locator(f"[data-act={action}]").click()
    result.value.save_as(destination)
    expect(page.locator("#dialog")).to_be_hidden()


def differences(first, second, box=INK_REGION):
    delta = (
        ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
        .crop(box)
        .convert("L")
    )
    return sum(delta.histogram()[24:])


def verify_frames(archive, output):
    frame_dir = output / "frames"
    frame_dir.mkdir()
    with ZipFile(archive) as zipped:
        names = [f"frame-{i:06}.png" for i in range(FPS * DURATION)]
        assert zipped.namelist() == names
        zipped.extractall(frame_dir, members=names)
    with Image.open(frame_dir / names[0]) as im:
        reference = im.convert("RGB")
    history = []
    for name in names:
        with Image.open(frame_dir / name) as im:
            assert im.size == (WIDTH, HEIGHT)
            history.append(differences(reference, im))
    assert history[0] == 0 and history[-1] > 1000
    assert len(set(history)) > 30
    assert all(a <= b for a, b in zip(history, history[1:]))
    assert history[-12:] == [history[-1]] * 12
    film = output / "film.mp4"
    ffmpeg = get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(frame_dir / "frame-%06d.png"),
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(film),
        ],
        check=True,
    )
    subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(film), "-f", "null", "-"], check=True
    )
    with Image.open(frame_dir / names[-1]) as im:
        im.convert("RGB").save(output / "still.jpg", quality=94)
    return {
        "frame_count": len(history),
        "fps": FPS,
        "dimensions": [WIDTH, HEIGHT],
        "changed_ink_pixels_per_frame": history,
        "mp4_sha256": hashlib.sha256(film.read_bytes()).hexdigest(),
    }


def run_case(page, key, case, output):
    title, _, _, backdrop, _, count, start, end, sample = case
    output.mkdir()
    old = state(page)
    project = {
        "name": title + " / Write-on",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "duration": DURATION,
        "camera": {"moveX": 0, "moveY": 0, "zoom": 1},
        "lights": [],
        "layers": [],
    }
    setup = {
        "op": "batch",
        "commands": [
            {"op": "project.replace", "project": project},
            {
                "op": "layer.add",
                "layer": {"kind": "solid", "name": "背景色", "color": backdrop},
            },
            {
                "op": "layer.add",
                "layer": {"kind": "image", "name": "文字与版式", "src": plate(case)},
            },
        ],
    }
    command(page, setup, dry_run=True, revision=old["revision"])
    assert state(page)["revision"] == old["revision"]
    command(page, setup, revision=old["revision"])
    expect(page.locator("#project-title")).to_have_text(project["name"])

    page.locator("[data-act=add]").click()
    page.locator("[data-act=repair-mg]").click()
    page.locator("dialog [data-mode]").select_option("stroke")
    png = SOURCE / f"lucide-{key}.png"
    page.locator("dialog input[type=file]").set_input_files(png)
    page.locator("dialog [data-run]").click()
    page.get_by_role("button", name="加入逐笔时间线").click()
    expect(page.locator(".stroke-track")).to_have_count(count)
    initial = ink(state(page)["project"])
    selected = initial["strokes"][1]["id"]
    page.locator(f'.stroke-bar[data-stroke="{selected}"]').click()
    page.get_by_role("button", name="前移一位").click()
    expect(page.locator(".stroke-name").first).to_have_attribute(
        "data-stroke", selected
    )
    form = page.locator("#stroke-timing")
    form.locator("input[name=start]").fill(str(start))
    form.locator("input[name=end]").fill(str(end))
    with page.expect_response("**/api/command") as update:
        form.get_by_role("button", name="应用起止时间").click()
    assert update.value.ok, update.value.text()
    expect(form.locator("input[name=end]")).to_have_value(str(end))
    layer = ink(state(page)["project"])
    assert (layer["strokes"][0]["start"], layer["strokes"][0]["end"]) == (start, end)
    command(
        page,
        {
            "op": "layer.update",
            "id": layer["id"],
            "patch": {"name": "逐笔写入 · " + title, "x": 185, "y": 0, "scale": 0.93},
        },
    )
    command(page, {"op": "transport.seek", "time": sample})
    expect(page.locator(".stroke-name").first).to_have_attribute("aria-pressed", "true")
    download(page, "out-frame", output / "forward.png")
    page.get_by_role("button", name="反转方向").click()
    expect(page.locator(".stroke-name").first).to_contain_text("反向")
    download(page, "out-frame", output / "reversed.png")
    with (
        Image.open(output / "forward.png") as before,
        Image.open(output / "reversed.png") as after,
    ):
        reverse_delta = differences(before, after)
    assert reverse_delta > 30

    download(page, "out-project", output / "project.json")
    expected_project = json.loads((output / "project.json").read_text())
    assert ink(expected_project)["strokes"][0]["reverse"]
    assert expected_project == state(page)["project"]
    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#project-title")).to_have_text(project["name"])
    assert expected_project == state(page)["project"]
    # 清空测试工程并使用正式 UI 导入刚保存的文件。
    command(page, {"op": "project.replace", "project": project})
    page.locator("#file-project").set_input_files(output / "project.json")
    page.locator("dialog [data-act=confirm]").click()
    expect(page.locator(".stroke-track")).to_have_count(count)
    assert expected_project == state(page)["project"]
    expect(page.locator(".stroke-name").first).to_have_attribute(
        "data-stroke", selected
    )
    expect(page.locator(".stroke-name").first).to_contain_text("反向")
    expect(page.locator("#stroke-timing [name=start]")).to_have_value(str(start))
    expect(page.locator("#stroke-timing [name=end]")).to_have_value(str(end))

    command(page, {"op": "transport.seek", "time": 2.17})
    page.screenshot(path=output / "timeline.png", animations="disabled")
    download(page, "out-seq", output / "frames.zip")
    report = verify_frames(output / "frames.zip", output)
    report.update(
        {
            "source_png_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
            "strokes": count,
            "edited_stroke_id": selected,
            "start": start,
            "end": end,
            "reverse": True,
            "direction_changed_pixels_at_same_time": reverse_delta,
            "direction_probe_seconds": sample,
            "sqlite_page_reopen": True,
            "reimported_json": True,
        }
    )
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{key}: {count} strokes, {reverse_delta} direction probe pixels, {report['frame_count']} actual export frames",
        flush=True,
    )


@contextmanager
def isolated_server(studio, log):
    with (
        TemporaryDirectory(prefix="write-on-validation.") as temp,
        log.open("wb") as stream,
    ):
        database = Path(temp) / "studio.sqlite"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                "npm",
                "run",
                "dev",
                "--",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--strictPort",
                "--bypass-lock",
            ],
            cwd=studio,
            env={**os.environ, "MG_STUDIO_FILE": str(database)},
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 20
            while proc.poll() is None and time.monotonic() < deadline:
                if database.is_file():
                    try:
                        with urlopen(url + "/api/state", timeout=1) as response:
                            received = json.load(response)
                        with sqlite3.connect(
                            f"{database.as_uri()}?mode=ro", uri=True
                        ) as db:
                            expected = json.loads(
                                db.execute(
                                    "SELECT json FROM studio WHERE id=1"
                                ).fetchone()[0]
                            )
                        if received != expected:
                            raise RuntimeError("端口服务未读取本次创建的数据库")
                        break
                    except (OSError, URLError, sqlite3.OperationalError):
                        pass
                time.sleep(0.15)
            else:
                raise RuntimeError(f"隔离工作台启动失败，检查 {log}")
            yield url, expected
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)


def main():
    if not __debug__:
        raise RuntimeError("验收依赖断言，请以普通 Python 模式运行")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--studio",
        type=Path,
        required=True,
        help="已安装两份补丁和 npm 依赖的工作台根目录",
    )
    parser.add_argument("--chrome", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.studio / "core" / "write-on.js").is_file():
        raise ValueError("请选择已安装逐笔时间线补丁的 MultiplaneStudio")
    args.output.mkdir(parents=True, exist_ok=False)
    with (
        isolated_server(args.studio, args.output / "server.log") as (
            url,
            expected_state,
        ),
        sync_playwright() as playwright,
    ):
        browser = playwright.chromium.launch(
            executable_path=args.chrome,
            args=["--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(
            base_url=url,
            viewport={"width": 1480, "height": 980},
            accept_downloads=True,
        )
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="domcontentloaded")
        expect(page.locator("#project-title")).not_to_have_text("打开工程…")
        if state(page) != expected_state:
            raise RuntimeError("验收开始前测试库状态发生变化")
        for key, case in CASES.items():
            run_case(page, key, case, args.output / key)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
