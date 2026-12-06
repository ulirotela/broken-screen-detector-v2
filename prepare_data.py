"""
Builds data/dataset/{train,val}/{black,broken,content} from all the sources.

Sources:
  broken  <- data/classified/broken            (Roboflow, real cracked screens)
  content <- data/classified/not_broken        (Roboflow, real phones with content)
  content <- data/hf_screen_on_off/on           (synthetic, sampled)
  black   <- data/hf_screen_on_off/off          (synthetic, sampled)
  black   <- data/my_photos/negra               (YOUR real photos)
  content <- data/my_photos/contenido           (YOUR real photos)

Your real photos get the prefix "real_". train.py reports accuracy on them
separately, because they are the closest thing to the real demo.
"""
import random
import shutil
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif  # iPhone photos (.heic)

    pillow_heif.register_heif_opener()
except ImportError:
    print("pillow-heif not installed: .heic photos will be skipped")

SEED = 42
SYNTHETIC_PER_CLASS = 80    # how many synthetic images to use per class
REAL_REPEAT = 3             # your real training photos are repeated x3 (augmentation makes each copy different)
REAL_TRAIN_FRACTION = 0.7   # 70% of your photos train, 30% test
OTHER_TRAIN_FRACTION = 0.8

DATA = Path("data")
OUT = DATA / "dataset"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".webp"}

random.seed(SEED)


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        print(f"  (missing folder: {folder})")
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)


def save_image(src: Path, dst: Path) -> bool:
    """Normalise every image: fix rotation, RGB, max 512px, JPEG."""
    try:
        img = Image.open(src)
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((512, 512))
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, "JPEG", quality=90)
        return True
    except Exception as e:
        print(f"  skipped {src.name}: {e}")
        return False


def split_in_blocks(files, train_fraction, block_size=3):
    """Photos taken one after another look almost the same. Keep each block of
    consecutive photos together (all in train or all in val) so the test set
    is not a copy of the training set."""
    files = sorted(files, key=lambda p: p.name)
    blocks = [files[i:i + block_size] for i in range(0, len(files), block_size)]
    random.shuffle(blocks)
    cut = max(1, round(len(blocks) * train_fraction))
    train = [f for b in blocks[:cut] for f in b]
    val = [f for b in blocks[cut:] for f in b]
    return train, val


def add(files, label, prefix, train_fraction, repeat=1, counts=None, by_blocks=False):
    files = list(files)
    if by_blocks:
        train_files, val_files = split_in_blocks(files, train_fraction)
        splits = {"train": train_files, "val": val_files}
    else:
        random.shuffle(files)
        cut = int(len(files) * train_fraction)
        splits = {"train": files[:cut], "val": files[cut:]}
    for split, items in splits.items():
        for i, src in enumerate(items):
            copies = repeat if split == "train" else 1
            for c in range(copies):
                dst = OUT / split / label / f"{prefix}_{i}_{c}.jpg"
                if save_image(src, dst):
                    counts[(split, label)] = counts.get((split, label), 0) + 1


def sample(files, n):
    files = list(files)
    random.shuffle(files)
    return files[:n]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {}

    print("broken (Roboflow)")
    add(list_images(DATA / "classified" / "broken"), "broken", "rf_broken", OTHER_TRAIN_FRACTION, counts=counts)

    print("content (Roboflow)")
    add(list_images(DATA / "classified" / "not_broken"), "content", "rf_content", OTHER_TRAIN_FRACTION, counts=counts)

    print("synthetic (Hugging Face)")
    hf = DATA / "hf_screen_on_off"
    add(sample(list_images(hf / "on"), SYNTHETIC_PER_CLASS), "content", "syn_on", OTHER_TRAIN_FRACTION, counts=counts)
    add(sample(list_images(hf / "off"), SYNTHETIC_PER_CLASS), "black", "syn_off", OTHER_TRAIN_FRACTION, counts=counts)

    print("your real photos")
    add(list_images(DATA / "my_photos" / "negra"), "black", "real_black", REAL_TRAIN_FRACTION, repeat=REAL_REPEAT, counts=counts, by_blocks=True)
    add(list_images(DATA / "my_photos" / "contenido"), "content", "real_content", REAL_TRAIN_FRACTION, repeat=REAL_REPEAT, counts=counts, by_blocks=True)

    print("\nImages per split / class:")
    for split in ("train", "val"):
        for label in ("black", "broken", "content"):
            print(f"  {split:5} {label:8} {counts.get((split, label), 0)}")


if __name__ == "__main__":
    main()
