import json
import shutil
from pathlib import Path

SOURCE_DIR= Path("data/roboflow/test")
OUTPUT_DIR = Path("data/classified")
BROKEN_LABELS = {"cracked-screen", "damaged"}


#Open archives and build
def build_dataset():
    with open(SOURCE_DIR / "_annotations.coco.json") as f:
        coco = json.load(f)
        category_by_id = {c["id"]: c["name"] for c in coco["categories"]}
        image_by_id = {img["id"]: img["file_name"] for img in coco["images"]}
        labels_by_image = {}
        for ann in coco["annotations"]:
            image_id = ann["image_id"]
            label = category_by_id[ann["category_id"]]
            labels_by_image.setdefault(image_id, set()).add(label)

    (OUTPUT_DIR / "broken").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "not_broken").mkdir(parents=True, exist_ok=True)

    counts = {"broken": 0, "not_broken": 0, "skipped": 0}

    for image_id, filename in image_by_id.items():
        labels = labels_by_image.get(image_id)
        if not labels:
            counts["skipped"] += 1
            continue

        target = "broken" if labels & BROKEN_LABELS else "not_broken"
        src = SOURCE_DIR / filename
        dst = OUTPUT_DIR / target / filename

        if src.exists():
            shutil.copy(src, dst)
            counts[target] += 1
        else:
            counts["skipped"] += 1

    return counts


if __name__ == "__main__":
    counts = build_dataset()
    print(f"broken: {counts['broken']}")
    print(f"not_broken: {counts['not_broken']}")
    print(f"skipped: {counts['skipped']}")