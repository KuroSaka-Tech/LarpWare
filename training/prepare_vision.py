import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def collect_unique_images(
    src_dir: Path, limit: int, seen_hashes: set[str], rng: random.Random
) -> tuple[list[Path], int]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {src_dir}")
    files = [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    rng.shuffle(files)

    picked: list[Path] = []
    dup_skipped = 0
    for p in files:
        if len(picked) >= limit:
            break
        try:
            digest = hashlib.md5(p.read_bytes()).hexdigest()
        except Exception:
            continue
        if digest in seen_hashes:
            dup_skipped += 1
            continue
        if not is_valid_image(p):
            continue
        seen_hashes.add(digest)
        picked.append(p)
    return picked, dup_skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deduplicated, source-balanced train/val/test ImageFolder dataset."
    )
    parser.add_argument(
        "--split-source",
        action="append",
        required=True,
        help="Format: split,name,real_dir,fake_dir,per_class (split in train|val|test)",
    )
    parser.add_argument("--out-dir", default="data/vision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Delete existing out-dir before building")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    specs = []
    for raw_spec in args.split_source:
        parts = [p.strip() for p in raw_spec.split(",")]
        if len(parts) != 5:
            raise ValueError(
                f"Invalid --split-source '{raw_spec}'. Expected: split,name,real_dir,fake_dir,per_class"
            )
        split, name, real_dir, fake_dir, per_class = (
            parts[0].lower(),
            parts[1],
            Path(parts[2]),
            Path(parts[3]),
            int(parts[4]),
        )
        if split not in SPLIT_ORDER:
            raise ValueError(f"Invalid split '{split}'. Use train, val, or test.")
        specs.append((split, name, real_dir, fake_dir, per_class))

    # Always reserve train hashes before val, and val before test
    specs.sort(key=lambda item: SPLIT_ORDER[item[0]])

    rng = random.Random(args.seed)
    seen_hashes: set[str] = set()
    table: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    total_dups = 0

    for split, name, real_dir, fake_dir, per_class in specs:
        real_imgs, real_dups = collect_unique_images(real_dir, per_class, seen_hashes, rng)
        fake_imgs, fake_dups = collect_unique_images(fake_dir, per_class, seen_hashes, rng)
        total_dups += real_dups + fake_dups

        usable = min(len(real_imgs), len(fake_imgs))
        if usable < per_class:
            print(
                f"[WARN] {split}/{name}: requested {per_class}/class, "
                f"found {usable} unique valid/class (capping evenly)"
            )

        for cls, imgs in (("real", real_imgs[:usable]), ("fake", fake_imgs[:usable])):
            dest = out_dir / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for i, src_path in enumerate(imgs):
                shutil.copy2(src_path, dest / f"{name}__{cls}_{i}{src_path.suffix.lower()}")

        table[name][split] += usable
        print(f"[OK] {split:5s} | {name:12s} | {usable:5d}/class (dups skipped: {real_dups + fake_dups})")

    print("\n=== Prepared 3-Way Balanced Dataset (per class -> total x2) ===")
    totals = {"train": 0, "val": 0, "test": 0}
    for name in sorted(table):
        tr, va, te = table[name]["train"], table[name]["val"], table[name]["test"]
        print(f"  {name:12s} | train: {tr:5d}/cls | val: {va:4d}/cls | test: {te:4d}/cls")
        totals["train"] += tr
        totals["val"] += va
        totals["test"] += te
    print(
        f"  {'TOTAL IMGS':12s} | train: {totals['train'] * 2:5d}     "
        f"| val: {totals['val'] * 2:4d}     | test: {totals['test'] * 2:4d}"
    )
    print(f"  Unique hashes indexed: {len(seen_hashes)} | Total duplicates skipped: {total_dups}")


if __name__ == "__main__":
    main()
