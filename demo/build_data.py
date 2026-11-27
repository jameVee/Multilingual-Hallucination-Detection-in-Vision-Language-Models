"""Build the data for the static showcase site in demo/site/.

Joins the validation split (gold annotator spans) with the predictions of the
final detector J1 (seed 123, thesis_v2/runs/integration/r7/H1_seed123_val_predictions.jsonl),
curates 10 records per language, and writes

    demo/site/data/samples.json
    demo/site/img/<id>.webp      (downsized copies of the SHROOM-Visions images)

Usage:  python demo/build_data.py
The selection is deterministic: it depends only on the input files.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "data" / "val.jsonl"
PRED = ROOT / "thesis_v2" / "runs" / "integration" / "r7" / "H1_seed123_val_predictions.jsonl"
IMAGES = ROOT / "shroom-vis-images"
SITE = Path(__file__).resolve().parent / "site"

LABELS = ["invention", "mischaracterization", "OCR", "miscounting", "other"]
LANGS = ["en", "fr", "it", "zh"]
PER_LANG = 10
MIN_LEN = {"en": 150, "fr": 150, "it": 150, "zh": 60}   # Chinese answers are denser
MAX_LEN = 1100
GOOD = 0.5               # agreement needed for a "showcase" record
GOLD_HARD = 0.5          # a gold character counts as hallucinated when >= half the annotators marked it
MAX_SIDE, QUALITY = 1024, 78


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def char_sets(spans, length, min_prob=0.0):
    sets = {lab: set() for lab in LABELS}
    for s in spans:
        if s["label"] in sets and float(s.get("prob", 1.0)) >= min_prob:
            sets[s["label"]].update(range(max(0, s["start"]), min(length, s["end"])))
    return sets


def agreement(gold, pred, length):
    """Mean per-label character IoU over labels present in gold (hard) or prediction."""
    g = char_sets(gold, length, GOLD_HARD)
    p = char_sets(pred, length)
    ious = [len(g[l] & p[l]) / len(g[l] | p[l]) for l in LABELS if g[l] or p[l]]
    return 1.0 if not ious else sum(ious) / len(ious)


def labels_of(spans, min_prob=0.0):
    return {s["label"] for s in spans if float(s.get("prob", 1.0)) >= min_prob}


def select(cands):
    """10 records for one language: category coverage first, then the best agreement."""
    chosen, images = [], set()

    def take(pool, n=1):
        for r in pool:
            if n == 0:
                break
            if r["id"] in {c["id"] for c in chosen} or r["image_name"] in images:
                continue
            chosen.append(r)
            images.add(r["image_name"])
            n -= 1

    def rank(pool):  # higher agreement first; richer answers (more gold spans) break ties
        return sorted(pool, key=lambda r: (-round(r["_agree"], 1), -len(r["labels"]), r["id"]))

    # records with at least one confident gold span and at least one predicted span
    labelled = [r for r in cands if labels_of(r["labels"], GOLD_HARD) and r["_pred"]]
    # 1. one clean record: no gold spans and nothing predicted, of medium length
    take(sorted((r for r in cands if not r["labels"] and not r["_pred"]),
                key=lambda r: (abs(len(r["response"]) - 400), r["id"])))
    # 2. category coverage: the rarer categories first
    for lab in ["OCR", "miscounting", "other", "mischaracterization", "invention"]:
        pool = [r for r in labelled
                if lab in labels_of(r["labels"], GOLD_HARD) and lab in labels_of(r["_pred"])
                and r["_agree"] >= (0.2 if lab == "other" else GOOD)]   # "other" is rare and rarely matched
        take(rank(pool))
    # 3. one honest partial miss
    take(rank([r for r in labelled if 0.2 <= r["_agree"] <= 0.4]))
    # 4. fill with the best remaining records
    take(rank([r for r in labelled if r["_agree"] >= GOOD]), PER_LANG - len(chosen))
    take(rank(labelled), PER_LANG - len(chosen))          # top up if a language runs short
    return chosen


def save_image(src: Path, dst: Path):
    with Image.open(src) as im:
        im.seek(0)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        im.save(dst, "WEBP", quality=QUALITY, method=6)


def main():
    preds = {r["id"]: r["labels"] for r in read_jsonl(PRED)}
    records = []
    for r in read_jsonl(VAL):
        if r["id"] not in preds or not (MIN_LEN[r["language"]] <= len(r["response"]) <= MAX_LEN):
            continue
        if not (IMAGES / r["image_name"]).is_file():
            continue
        r["_pred"] = preds[r["id"]]
        r["_agree"] = agreement(r["labels"], r["_pred"], len(r["response"]))
        records.append(r)

    img_dir = SITE / "img"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    (SITE / "data").mkdir(parents=True, exist_ok=True)

    out, total_bytes = [], 0
    for lang in LANGS:
        picked = select([r for r in records if r["language"] == lang])
        for r in picked:
            name = f"{r['id']}.webp"
            save_image(IMAGES / r["image_name"], img_dir / name)
            total_bytes += (img_dir / name).stat().st_size
            out.append({
                "id": r["id"], "lang": lang, "question": r["prompt"], "answer": r["response"],
                "image": f"img/{name}",
                "pred": [{k: s[k] for k in ("start", "end", "prob", "label")} for s in r["_pred"]],
                "gold": [{"start": s["start"], "end": s["end"], "prob": round(float(s["prob"]), 3),
                          "label": s["label"]} for s in r["labels"]],
                "agreement": round(r["_agree"], 3),
            })
            print(f"{lang} {r['id']:<20} agree={r['_agree']:.2f} len={len(r['response']):>4} "
                  f"gold={sorted(labels_of(r['labels'], GOLD_HARD))} pred={sorted(labels_of(r['_pred']))}")

    with open(SITE / "data" / "samples.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    cats = set().union(*(labels_of(s["pred"]) for s in out))
    print(f"\n{len(out)} records, categories predicted: {sorted(cats)}, "
          f"images: {total_bytes / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
