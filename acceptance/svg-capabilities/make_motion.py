"""[INPUT] 工作台透明画片及不透明度关键帧采样。
[OUTPUT] 三个镜头并排动效和首末帧差异数据。
[POS] 在固定画板中合成测试动效，并核对终帧。
[PROTOCOL]: Update this header on change, then check AGENTS.md
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

SIZE = (320, 320)
LABELS = {
    "01-logo-reveal": "LOGO REVEAL",
    "03-animated-data": "DATA REVEAL",
    "10-city-parallax": "CITY PARALLAX",
}


def flattened(img):
    bg = Image.new("RGBA", img.size, "#101e31")
    bg.alpha_composite(img)
    return bg.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)


def open_plate(path):
    with Image.open(path) as image:
        return image.convert("RGBA")


def count_changes(a, b):
    return sum(pixel != (0, 0, 0) for pixel in ImageChops.difference(a, b).get_flattened_data())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scenes = {}
    summary = {}
    for name in LABELS:
        spec = json.loads((args.plates / f"{name}-motion.json").read_text())
        plates = [open_plate(args.plates / f"{name}--{row['id']}.png") for row in spec]
        frames = []
        for time in range(36):
            frame = Image.new("RGBA", plates[0].size)
            for row, plate in zip(spec, plates, strict=True):
                alpha = row["opacity"][time]
                if alpha != 1:
                    adjusted = plate.copy()
                    adjusted.putalpha(plate.getchannel("A").point(lambda a: round(a*alpha)))
                else:
                    adjusted = plate
                frame.alpha_composite(adjusted, (round(row["x"][time]), 0))
            frames.append(flattened(frame))
        full = flattened(open_plate(args.plates / f"{name}-full.png"))
        difference = ImageChops.difference(frames[-1], full)
        summary[name] = {
            "frames":len(frames), "fps":16, "animated_groups":[row["id"] for row in spec if min(row["opacity"])<1],
            "translated_groups":[row["id"] for row in spec if any(row["x"])],
            "pixels_changed_first_to_last":count_changes(frames[0], frames[-1]),
            "pixels_differ_from_full_last_frame":count_changes(frames[-1], full),
            "max_rgb_delta_last_frame":max(channel[1] for channel in difference.getextrema()),
        }
        scenes[name] = frames
    combined = []
    font = ImageFont.load_default(size=14)
    for index in range(36):
        frame = Image.new("RGB", (992, 357), "#101e31")
        d = ImageDraw.Draw(frame)
        for column, (name, label) in enumerate(LABELS.items()):
            x = 8 + column*328
            d.text((x+4, 10), label, font=font, fill="#91d9e7")
            frame.paste(scenes[name][index], (x, 30))
        combined.append(frame)
    combined[0].save(args.output / "motion-preview.webp", save_all=True, append_images=combined[1:],
                     duration=63, loop=0, quality=88, method=4)
    (args.output / "motion-checks.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
