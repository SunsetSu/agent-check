"""Generate docs/demo.gif: a terminal-style demo of agent-check.

Dev-only helper (needs Pillow); Pillow is NOT a runtime dependency.
Run: python docs/make_demo_gif.py
"""
from PIL import Image, ImageDraw, ImageFont

W, H = 880, 460
BG = (24, 26, 32)
BAR = (38, 40, 48)
FG = (220, 224, 232)
GREEN = (74, 222, 128)
RED = (248, 113, 113)
CYAN = (103, 232, 249)
DIM = (148, 154, 168)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT = ImageFont.truetype(FONT_PATH, 17)
LINE_H = 26
X0, Y0 = 28, 64

# (text, color) lines; command lines are typed character by character.
SCRIPT = [
    ("$ agent-check run examples/cases.jsonl \\", CYAN, "type"),
    ("    --answers examples/answers.jsonl --baseline report.json", CYAN, "type"),
    ("[PASS] report-total", GREEN, "show"),
    ("[PASS] report-json", GREEN, "show"),
    ("[PASS] no-hallucinated-city", GREEN, "show"),
    ("[PASS] structured-summary", GREEN, "show"),
    ("", FG, "show"),
    ("4/4 passed (100.0%), avg latency 700.0 ms", FG, "show"),
    ("Baseline pass rate: 100.0% -> 100.0%", DIM, "show"),
    ("No case changed status versus baseline.", DIM, "show"),
    ("", FG, "pause"),
    ("# ... after a prompt change, one case silently breaks:", DIM, "show"),
    ("$ agent-check run examples/regression/cases.jsonl \\", CYAN, "type"),
    ("    --answers examples/regression/answers-v2.jsonl \\", CYAN, "type"),
    ("    --baseline report.json", CYAN, "type"),
    ("[FAIL] report-total - no number within 0.01 of 1280", RED, "show"),
    ("REGRESSED (1): report-total", RED, "show"),
    ("exit code 1  ->  CI gate blocks the merge", FG, "show"),
]


def frame(lines, cursor=True):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 40], fill=BAR)
    for i, color in enumerate([(248, 113, 113), (251, 191, 36), (74, 222, 128)]):
        cx = 24 + i * 24
        draw.ellipse([cx - 7, 13, cx + 7, 27], fill=color)
    draw.text((W // 2 - 90, 11), "agent-check — demo", font=FONT, fill=DIM)
    y = Y0
    for text, color in lines[-14:]:
        draw.text((X0, y), text, font=FONT, fill=color)
        y += LINE_H
    if cursor:
        last = lines[-1][0] if lines else ""
        cx = X0 + draw.textlength(last, font=FONT) + 4
        draw.rectangle([cx, y - LINE_H + 3, cx + 9, y - LINE_H + 21], fill=FG)
    return img


def main():
    frames, durations = [], []
    shown = []
    for text, color, kind in SCRIPT:
        if kind == "type":
            for i in range(0, len(text) + 1, 4):
                frames.append(frame(shown + [(text[:i], color)]))
                durations.append(45)
            shown.append((text, color))
            frames.append(frame(shown))
            durations.append(320)
        elif kind == "pause":
            shown.append((text, color))
            frames.append(frame(shown))
            durations.append(900)
        else:
            shown.append((text, color))
            frames.append(frame(shown))
            durations.append(340)
    frames.append(frame(shown, cursor=False))
    durations.append(2600)
    frames[0].save(
        "docs/demo.gif", save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    print(f"wrote docs/demo.gif ({len(frames)} frames)")


if __name__ == "__main__":
    main()
