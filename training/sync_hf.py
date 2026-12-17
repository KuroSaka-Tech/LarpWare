import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download


def load_dotenv_file(env_path: Path = Path(".env")) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def resolve_credentials(args: argparse.Namespace) -> tuple[str, str | None]:
    repo_id = (args.repo_id or os.environ.get("HF_REPO_ID") or "").strip()
    token = (args.token or os.environ.get("HF_TOKEN") or "").strip() or None
    if not repo_id or "/" not in repo_id:
        print(
            "[ERROR] Missing valid Hugging Face repo ID (format: 'username-or-org/repo-name').\n"
            "Set HF_REPO_ID in .env or pass --repo-id.",
            file=sys.stderr,
        )
        sys.exit(1)
    return repo_id, token


def upload_vision(args: argparse.Namespace) -> None:
    repo_id, token = resolve_credentials(args)
    weights_path = Path(args.file)
    if not weights_path.is_file():
        print(f"[ERROR] Vision weights not found: {weights_path}", file=sys.stderr)
        sys.exit(1)

    api = HfApi(token=token)
    if not api.repo_exists(repo_id=repo_id, repo_type="model"):
        api.create_repo(repo_id=repo_id, repo_type="model", private=not args.public, exist_ok=True)

    size_mb = weights_path.stat().st_size / (1024 * 1024)
    print(f"[UPLOAD] {weights_path.name} ({size_mb:.1f} MB) -> {repo_id}")
    api.upload_file(
        path_or_fileobj=str(weights_path),
        path_in_repo=weights_path.name,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload fine-tuned vision_convnext_tiny weights",
    )

    try:
        import torch

        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        meta = {
            "model_name": ckpt.get("model_name"),
            "img_size": ckpt.get("img_size"),
            "class_to_idx": ckpt.get("class_to_idx"),
            "val_acc": ckpt.get("val_acc"),
            "macro_source_acc": ckpt.get("macro_source_acc"),
            "source_val_acc": ckpt.get("source_val_acc"),
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(meta, tmp, indent=2)
            tmp_path = Path(tmp.name)
        try:
            api.upload_file(
                path_or_fileobj=str(tmp_path),
                path_in_repo="vision_meta.json",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Update vision_meta.json",
            )
            print(f"[META] Uploaded vision_meta.json: {meta}")
        finally:
            tmp_path.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[WARN] Skipped vision_meta.json export ({exc})")

    print(f"[DONE] Vision weights synced to https://huggingface.co/{repo_id}")


def upload_text(args: argparse.Namespace) -> None:
    repo_id, token = resolve_credentials(args)
    folder = Path(args.dir)
    if not folder.is_dir() or not any(folder.iterdir()):
        print(f"[ERROR] Text weights folder missing or empty: {folder}", file=sys.stderr)
        sys.exit(1)

    api = HfApi(token=token)
    if not api.repo_exists(repo_id=repo_id, repo_type="model"):
        api.create_repo(repo_id=repo_id, repo_type="model", private=not args.public, exist_ok=True)

    print(f"[UPLOAD] {folder.as_posix()} -> {repo_id}/text_distilbert")
    api.upload_folder(
        folder_path=str(folder),
        path_in_repo="text_distilbert",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload fine-tuned text_distilbert weights",
    )
    print(f"[DONE] Text weights synced to https://huggingface.co/{repo_id}")


def download_weights(args: argparse.Namespace) -> None:
    repo_id, token = resolve_credentials(args)
    out_dir = Path(args.weights_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DOWNLOAD] {repo_id} -> {out_dir.as_posix()} ...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(out_dir),
        token=token,
    )

    print("\n=== Synced Files ===")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and ".cache" not in p.parts:
            mb = p.stat().st_size / (1024 * 1024)
            print(f"  {mb:6.1f} MB  {p.relative_to(out_dir).as_posix()}")


def main() -> None:
    load_dotenv_file()

    parser = argparse.ArgumentParser(description="Sync trained Larpware weights with Hugging Face Hub.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("upload-vision", "upload-text", "download"):
        sp = sub.add_parser(name)
        sp.add_argument("--repo-id", default=None, help="Override HF_REPO_ID")
        sp.add_argument("--token", default=None, help="Override HF_TOKEN")
        if name == "upload-vision":
            sp.add_argument("--file", default="weights/vision_convnext_tiny.pth")
            sp.add_argument("--public", action="store_true", help="Create repo as public if missing")
        elif name == "upload-text":
            sp.add_argument("--dir", default="weights/text_distilbert")
            sp.add_argument("--public", action="store_true", help="Create repo as public if missing")
        elif name == "download":
            sp.add_argument("--weights-dir", default="weights")

    args = parser.parse_args()
    if args.cmd == "upload-vision":
        upload_vision(args)
    elif args.cmd == "upload-text":
        upload_text(args)
    elif args.cmd == "download":
        download_weights(args)


if __name__ == "__main__":
    main()
