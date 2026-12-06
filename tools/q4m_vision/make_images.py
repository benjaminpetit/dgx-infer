#!/usr/bin/env python3
"""Phase V: the synthetic image sets of the vision gates (CPU, PIL only, deterministic). Writes PNG files and cases.json into --out.
Sets: `tower` (sizes / aspect ratios for the tower gate, also used as teacher-forced prompts), `tf` (image prompts of the teacher-forced
band: one and two images, text before / after), `vqa` (40 questions with known answers: colour of a shape, a printed word, a count, a number).
usage: make_images.py --out build/q4m/vis/set"""
import argparse
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont

COLOURS = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (40, 70, 220), "yellow": (240, 220, 40), "orange": (245, 140, 20),
           "purple": (140, 50, 180), "black": (15, 15, 15), "white": (250, 250, 250), "pink": (250, 130, 180), "brown": (130, 80, 40)}
WORDS = ["HOUSE", "RIVER", "PLANET", "GARDEN", "WINDOW", "BRIDGE", "ORANGE", "CASTLE", "SILVER", "MARKET"]


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def shape(d, kind, box, col):
    x0, y0, x1, y1 = box
    if kind == "circle":
        d.ellipse(box, fill=col)
    elif kind == "square":
        d.rectangle(box, fill=col)
    else:
        d.polygon([((x0 + x1) // 2, y0), (x1, y1), (x0, y1)], fill=col)


def scene(rng, w, h, n=3):
    """n shapes of distinct kinds and colours on a light background; returns (image, [(kind, colour)])."""
    img = Image.new("RGB", (w, h), (235, 235, 228))
    d = ImageDraw.Draw(img)
    kinds = rng.sample(["circle", "square", "triangle"], n)
    cols = rng.sample(["red", "green", "blue", "yellow", "orange", "purple", "black", "pink"], n)
    s = int(min(w / n, h) * 0.55)
    for i, (k, c) in enumerate(zip(kinds, cols)):
        cx = int((i + 0.5) * w / n)
        cy = h // 2 + rng.randint(-h // 8, h // 8)
        shape(d, k, (cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2), COLOURS[c])
    return img, list(zip(kinds, cols))


def word_img(text, w=448, h=224, fg=(10, 10, 10), bg=(255, 255, 255)):
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    f = font(int(h * 0.38))
    bb = d.textbbox((0, 0), text, font=f)
    d.text(((w - (bb[2] - bb[0])) // 2 - bb[0], (h - (bb[3] - bb[1])) // 2 - bb[1]), text, fill=fg, font=f)
    return img


def count_img(rng, n, w=448, h=448):
    img = Image.new("RGB", (w, h), (245, 245, 245))
    d = ImageDraw.Draw(img)
    col = COLOURS[rng.choice(["red", "blue", "green", "purple"])]
    cells = rng.sample([(i, j) for i in range(3) for j in range(3)], n)
    for i, j in cells:
        cx, cy = int((i + 0.5) * w / 3), int((j + 0.5) * h / 3)
        d.ellipse((cx - 45, cy - 45, cx + 45, cy + 45), fill=col)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(4035)
    cases = {"tower": [], "tf": [], "vqa": []}

    def save(img, name):
        p = os.path.join(a.out, name + ".png")
        img.save(p)
        return name + ".png"

    # ---- tower: sizes and aspect ratios (tokens after the processor: about w*h/1024)
    for i, (w, h) in enumerate([(256, 256), (448, 448), (640, 480), (480, 640), (1024, 768), (512, 1536), (1536, 512), (1280, 1280), (96, 64), (2000, 300),
                                (300, 2000), (1920, 1080)]):
        img, sh = scene(rng, w, h)
        f = save(img, f"tower{i:02d}_{w}x{h}")
        k, c = sh[0]
        cases["tower"].append(dict(name=f"tower{i:02d}", images=[f], parts=["image", f"What colour is the {k}? Answer with one word."], answer=[c]))
    # ---- tf: prompts of the teacher-forced band
    img, sh = scene(rng, 448, 448)
    f0 = save(img, "tf0")
    cases["tf"].append(dict(name="tf0", images=[f0], parts=["image", "Describe this image in two sentences."], think=False))
    img, sh = scene(rng, 1024, 768)
    f1 = save(img, "tf1")
    cases["tf"].append(dict(name="tf1", images=[f1], parts=["Look at the picture below.\n", "image", "\nList every shape with its colour, from left to right."], think=False))
    f2 = save(word_img("GARDEN 2048", 640, 256), "tf2")
    cases["tf"].append(dict(name="tf2", images=[f2], parts=["image", "Read the text in the image and spell it backwards."], think=True))
    img, sh = scene(rng, 640, 480)
    f3a = save(img, "tf3a")
    img, sh = scene(rng, 480, 640)
    f3b = save(img, "tf3b")
    cases["tf"].append(dict(name="tf3", images=[f3a, f3b], parts=["First image:", "image", "Second image:", "image", "Which shapes appear in both images? Explain briefly."], think=False))
    img, sh = scene(rng, 1280, 1280)
    f4 = save(img, "tf4")
    prose = " ".join(f"Note {i}: the committee reviewed item {i * 7 % 13} and postponed the vote." for i in range(60))
    cases["tf"].append(dict(name="tf4", images=[f4], parts=[prose + "\n\n", "image", "\nIgnore the notes. What is in the picture?"], think=False))
    f5 = save(count_img(rng, 5), "tf5")
    cases["tf"].append(dict(name="tf5", images=[f5], parts=["image", "How many circles are there? Think step by step."], think=True))
    # ---- vqa: 40 questions with known answers
    for i in range(10):
        w, h = rng.choice([(448, 448), (640, 480), (800, 600), (512, 384)])
        img, sh = scene(rng, w, h)
        k, c = sh[rng.randrange(len(sh))]
        cases["vqa"].append(dict(name=f"col{i}", images=[save(img, f"vqa_col{i}")], parts=["image", f"What colour is the {k}? Answer with one word."], answer=[c]))
    for i in range(10):
        wd = WORDS[i]
        cases["vqa"].append(dict(name=f"word{i}", images=[save(word_img(wd), f"vqa_word{i}")], parts=["image", "What word is written in the image? Answer with the word only."], answer=[wd.lower()]))
    names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    for i in range(10):
        n = 1 + i % 7
        cases["vqa"].append(dict(name=f"cnt{i}", images=[save(count_img(rng, n), f"vqa_cnt{i}")], parts=["image", "How many circles are in the image? Answer with a number only."], answer=[str(n), names[n]]))
    for i in range(10):
        num = str(rng.randint(100, 99999))
        cases["vqa"].append(dict(name=f"num{i}", images=[save(word_img(num, 512, 256, fg=COLOURS["blue"]), f"vqa_num{i}")], parts=["image", "What number is shown in the image? Answer with the number only."], answer=[num]))
    # ---- desc: long natural answers on the tower / tf images (the second teacher-forced protocol: decode stops at EOS, no forced continuation)
    cases["desc"] = [dict(name="desc_" + c["name"], images=c["images"][:1], parts=["image", "Describe this image in detail."], think=False)
                     for c in cases["tower"] + [cases["tf"][i] for i in (0, 1, 2, 4, 5)]]
    json.dump(cases, open(os.path.join(a.out, "cases.json"), "w"), indent=1)
    print({k: len(v) for k, v in cases.items()})


if __name__ == "__main__":
    main()
