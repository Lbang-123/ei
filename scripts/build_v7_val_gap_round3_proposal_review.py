"""Build review sheets for selected round-3 low-confidence localization proposals."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "data_expansion_v7_review" / "v7_val_gap_round3_candidates"
MANIFEST = REPORT / "candidate_manifest.csv"
PROPOSALS = REPORT / "v6_lowconf_proposals"
OUTPUT = REPORT / "proposal_review_sheets"
SELECTED = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 13, 14, 16, 17, 18, 19, 22, 23, 28, 29}


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Proposal review output exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["candidate_index"]) in SELECTED]
    for offset in range(0, len(rows), 20):
        chunk = rows[offset : offset + 20]
        sheet = Image.new("RGB", (1600, 4 * 220), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(chunk):
            path = PROPOSALS / Path(row["image"]).name
            with Image.open(path) as source:
                image = source.convert("RGB")
            image.thumbnail((316, 180), Image.Resampling.LANCZOS)
            x = (index % 5) * 320 + (316 - image.width) // 2
            y = (index // 5) * 220 + 32
            sheet.paste(image, (x, y))
            draw.text(
                ((index % 5) * 320 + 4, (index // 5) * 220 + 5),
                f"{row['candidate_index']} | {row['source_id']} | {row['timestamp_s']}s",
                fill="black",
                font=font(14),
            )
        sheet.save(OUTPUT / f"sheet_{offset // 20 + 1:02d}.jpg", quality=94)
    print(f"wrote {(len(rows) + 19) // 20} proposal sheets for {len(rows)} selected images")


if __name__ == "__main__":
    main()
