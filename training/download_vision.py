import argparse
import os
import sys
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
KEYWORDS = ("real", "fake", "ai", "synth", "genuine", "manipul", "deepfake", "orig")

DATASETS = {
    "peilwang": "peilwang/deepfake",
    "faces140k": "xhlulu/140k-real-and-fake-faces",
    "cifake": "birdy654/cifake-real-and-ai-generated-synthetic-images",
}


def has_kaggle_auth() -> bool:
    cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    if cfg_dir and (Path(cfg_dir) / "kaggle.json").is_file():
        return True
    if (Path.home() / ".kaggle" / "kaggle.json").is_file():
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    return False


def has_enough_images(root: Path, threshold: int = 50) -> bool:
    if not root.is_dir():
        return False
    count = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTS:
            count += 1
            if count >= threshold:
                return True
    return False


def build_report(raw_dir: Path) -> str:
    lines: list[str] = []
    if not raw_dir.is_dir():
        return f"Directory not found: {raw_dir}"

    for root in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        counts: dict[str, int] = {}
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in EXTS:
                key = p.parent.as_posix()
                counts[key] = counts.get(key, 0) + 1

        lines.append(f"\n=== {root.as_posix()} ===")
        if not counts:
            lines.append("  (no image files found)")
            continue
        for folder, cnt in sorted(counts.items()):
            leaf = Path(folder).name.lower()
            tag = "  <-- likely class dir" if any(k in leaf for k in KEYWORDS) else ""
            lines.append(f"  {cnt:6d}  {folder}{tag}")

    return "\n".join(lines).lstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect Kaggle vision datasets (cross-platform).")
    parser.add_argument("--raw-dir", default="raw_data")
    parser.add_argument("--skip-cifake", action="store_true", help="Skip the 32x32 CIFAKE dataset")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect already-downloaded folders")
    parser.add_argument("--force", action="store_true", help="Re-download even if images already exist")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.inspect_only:
        if not has_kaggle_auth():
            print(
                "[ERROR] Kaggle credentials not found.\n"
                "Place kaggle.json at:\n"
                f"  {Path.home() / '.kaggle' / 'kaggle.json'}\n"
                "Or set KAGGLE_USERNAME and KAGGLE_KEY environment variables.",
                file=sys.stderr,
            )
            sys.exit(1)

        # Import only after auth check because kaggle/__init__.py auto-authenticates on import
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        selected = {k: v for k, v in DATASETS.items() if not (args.skip_cifake and k == "cifake")}
        for key, slug in selected.items():
            dest = raw_dir / f"dl_{key}"
            dest.mkdir(parents=True, exist_ok=True)
            if not args.force and has_enough_images(dest, threshold=50):
                print(f"[SKIP] {slug} already extracted at {dest.as_posix()} (use --force to re-download)")
                continue
            print(f"\n[DOWNLOAD] {slug} -> {dest.as_posix()} ...")
            api.dataset_download_files(slug, path=str(dest), unzip=True, quiet=False)

    report = build_report(raw_dir)
    print("\n" + report)

    report_path = raw_dir / "inspect_report.txt"
    report_path.write_text(report + "\n", encoding="utf-8")
    print(f"\n[SAVED] Folder report written to {report_path.as_posix()}")


if __name__ == "__main__":
    main()
