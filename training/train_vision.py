import argparse
import io
import json
import os
import random
from collections import defaultdict
from pathlib import Path
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


class RandomJPEGCompression:
    def __init__(self, p: float = 0.35, min_q: int = 40, max_q: int = 92):
        self.p = p
        self.min_q = min_q
        self.max_q = max_q

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.min_q, self.max_q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class SourceImageFolder(datasets.ImageFolder):
    def __getitem__(self, index: int):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        source = Path(path).name.split("__", 1)[0]
        return sample, target, source


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    fake_idx: int,
    real_idx: int,
) -> dict:
    model.eval()
    correct, total = 0, 0
    src_correct: dict[str, int] = defaultdict(int)
    src_total: dict[str, int] = defaultdict(int)
    tp = fn = fp = tn = 0

    with torch.no_grad():
        for imgs, labels, sources in loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs).argmax(dim=1)
            preds_cpu = preds.cpu().tolist()
            labels_cpu = labels.cpu().tolist()
            for s, p, y in zip(sources, preds_cpu, labels_cpu):
                hit = int(p == y)
                correct += hit
                total += 1
                src_correct[s] += hit
                src_total[s] += 1
                if y == fake_idx and p == fake_idx:
                    tp += 1
                elif y == fake_idx and p == real_idx:
                    fn += 1
                elif y == real_idx and p == fake_idx:
                    fp += 1
                elif y == real_idx and p == real_idx:
                    tn += 1

    overall_acc = correct / max(total, 1)
    src_accs = {s: round(src_correct[s] / src_total[s], 4) for s in sorted(src_total)}
    macro_source_acc = sum(src_accs.values()) / max(len(src_accs), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)

    return {
        "acc": round(overall_acc, 4),
        "macro_source_acc": round(macro_source_acc, 4),
        "source_acc": src_accs,
        "fake_precision": round(precision, 4),
        "fake_recall": round(recall, 4),
        "fake_f1": round(f1, 4),
        "confusion_matrix_fake_real": [[tp, fn], [fp, tn]],
        "total": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ConvNeXt-Tiny with train/val/test evaluation.")
    parser.add_argument("--data-dir", default="data/vision")
    parser.add_argument("--save-path", default="weights/vision_convnext_tiny.pth")
    parser.add_argument("--eval-out", default="weights/vision_eval.json")
    parser.add_argument("--model-name", default="convnext_tiny")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.eval_out) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
        RandomJPEGCompression(p=0.35, min_q=40, max_q=92),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = SourceImageFolder(f"{args.data_dir}/train", transform=train_tf)
    val_ds = SourceImageFolder(f"{args.data_dir}/val", transform=eval_tf)
    test_path = Path(args.data_dir) / "test"
    has_test = test_path.is_dir() and any(test_path.iterdir())
    test_ds = SourceImageFolder(str(test_path), transform=eval_tf) if has_test else None

    fake_idx = train_ds.class_to_idx["fake"]
    real_idx = train_ds.class_to_idx["real"]
    print(
        f"Device: {device} | Class mapping: {train_ds.class_to_idx} | "
        f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds) if test_ds else 0}"
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=use_amp
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp
    )
    test_loader = (
        DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp
        )
        if test_ds is not None
        else None
    )

    model = timm.create_model(args.model_name, pretrained=True, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_val_metrics: dict = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * imgs.size(0)

        scheduler.step()

        val_metrics = evaluate_loader(model, val_loader, device, use_amp, fake_idx, real_idx)
        src_report = " | ".join(f"{s}: {a:.4f}" for s, a in val_metrics["source_acc"].items())
        print(
            f"Epoch {epoch} | Loss: {train_loss / len(train_ds):.4f} | "
            f"Val Overall: {val_metrics['acc']:.4f} | Macro-Src: {val_metrics['macro_source_acc']:.4f} "
            f"| [{src_report}]"
        )

        if val_metrics["macro_source_acc"] > best_score:
            best_score = val_metrics["macro_source_acc"]
            best_val_metrics = val_metrics
            torch.save(
                {
                    "model_name": args.model_name,
                    "img_size": args.img_size,
                    "class_to_idx": train_ds.class_to_idx,
                    "val_acc": val_metrics["acc"],
                    "macro_source_acc": val_metrics["macro_source_acc"],
                    "source_val_acc": val_metrics["source_acc"],
                    "state_dict": model.state_dict(),
                },
                args.save_path,
            )
            print(f"  -> Saved best checkpoint (Val Macro-Src: {best_score:.4f}) to {args.save_path}")

    report = {
        "model_name": args.model_name,
        "img_size": args.img_size,
        "class_to_idx": train_ds.class_to_idx,
        "val": best_val_metrics,
        "test": None,
    }

    if test_loader is not None:
        ckpt = torch.load(args.save_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        test_metrics = evaluate_loader(model, test_loader, device, use_amp, fake_idx, real_idx)
        report["test"] = test_metrics

        ckpt["test_acc"] = test_metrics["acc"]
        ckpt["macro_source_test_acc"] = test_metrics["macro_source_acc"]
        ckpt["source_test_acc"] = test_metrics["source_acc"]
        ckpt["test_fake_f1"] = test_metrics["fake_f1"]
        torch.save(ckpt, args.save_path)

        cm = test_metrics["confusion_matrix_fake_real"]
        src_report = " | ".join(f"{s}: {a:.4f}" for s, a in test_metrics["source_acc"].items())
        print("\n=== Final Holdout Test Evaluation (Best Val Checkpoint) ===")
        print(
            f"  Test Overall: {test_metrics['acc']:.4f} | "
            f"Macro-Src: {test_metrics['macro_source_acc']:.4f} | [{src_report}]"
        )
        print(
            f"  FAKE class -> Precision: {test_metrics['fake_precision']:.4f} | "
            f"Recall: {test_metrics['fake_recall']:.4f} | F1: {test_metrics['fake_f1']:.4f}"
        )
        print("  Confusion Matrix (rows=TRUE, cols=PRED):")
        print(f"    TRUE fake -> pred fake: {cm[0][0]:5d} | pred real: {cm[0][1]:5d}")
        print(f"    TRUE real -> pred fake: {cm[1][0]:5d} | pred real: {cm[1][1]:5d}")
    else:
        print("\n[INFO] No data/vision/test directory found; skipped final holdout evaluation.")

    Path(args.eval_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SAVED] Evaluation report written to {args.eval_out}")


if __name__ == "__main__":
    main()
