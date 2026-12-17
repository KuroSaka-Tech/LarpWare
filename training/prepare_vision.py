import argparse
import random
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample balanced train/val image splits.")
    parser.add_argument("--raw-dir", default="raw_data", help="Directory containing real/ and fake/ subfolders")
    parser.add_argument("--out-dir", default="data/vision", help="Output directory for ImageFolder splits")
    parser.add_argument("--train-per-class", type=int, default=4000)
    parser.add_argument("--val-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    total_needed = args.train_per_class + args.val_per_class

    for cls in ["real", "fake"]:
        src_dir = Path(args.raw_dir) / cls
        files = [p for p in src_dir.rglob("*") if p.suffix.lower() in EXTS]
        if len(files) < total_needed:
            raise RuntimeError(f"Found only {len(files)} images in {src_dir}, need at least {total_needed}.")

        random.shuffle(files)
        selected = files[:total_needed]
        splits = {
            "train": selected[: args.train_per_class],
            "val": selected[args.train_per_class :],
        }

        for split, subset in splits.items():
            dest = Path(args.out_dir) / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for i, img_path in enumerate(subset):
                shutil.copy2(img_path, dest / f"{cls}_{i}{img_path.suffix.lower()}")

    print(f"Ready: {args.out_dir}/{{train,val}}/{{real,fake}} ({args.train_per_class} train, {args.val_per_class} val per class)")


if __name__ == "__main__":
    main()
