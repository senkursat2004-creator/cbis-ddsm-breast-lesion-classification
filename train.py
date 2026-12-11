"""
CBIS-DDSM 4 Sınıflı Meme Lezyonu Sınıflandırması - Model Eğitim Betiği
=====================================================================
Üç modeli (DenseNet121, EfficientNetB0, DenseNet121 + CBAM) aynı veri ayrımı
ve aynı hiperparametrelerle eğitir:
  - Optimizer : Adam (lr=0.0001)
  - Loss      : Sınıf ağırlıklı CrossEntropyLoss (yalnızca train setinden)
  - AMP       : CUDA üzerinde otomatik karma duyarlılık (RTX 3050 4 GB VRAM dostu)
  - Callbacks : ModelCheckpoint (en düşük val_loss) + EarlyStopping
  - Loglar    : Epoch bazlı CSV geçmişi ve eğitim süresi özeti (JSON)

Kullanım:
    # Tek model eğitimi:
    python train.py --model densenet121 --epochs 40 --batch-size 16

    # Üç modeli sırayla aynı ayarlarla eğitmek için:
    python train.py --model all --epochs 40 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from dataset import create_dataloaders, load_class_weights
from models import SUPPORTED_MODELS, build_model, count_parameters


def set_seed(seed: int = 42) -> None:
    """Tekrarlanabilirlik için tüm rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def format_duration(seconds: float) -> str:
    """Saniyeyi 'XX dk YY sn' biçiminde okunabilir metne dönüştürür."""
    total_sec = int(round(seconds))
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours} sa {mins:02d} dk {secs:02d} sn"
    return f"{mins} dk {secs:02d} sn"


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    """Tek bir eğitim epoch'unu çalıştırır ve (loss, accuracy) döndürür."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float, float]:
    """Doğrulama kümesinde (val_loss, val_acc, val_macro_f1) hesaplar."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return running_loss / total, correct / total, macro_f1


def train_model(
    model_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    """Belirtilen modeli eğitir, en iyi ağırlıkları ve logları kaydeder."""
    set_seed(args.seed)

    loaders = create_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )

    model = build_model(
        model_name=model_name,
        num_classes=4,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)
    total_params, trainable_params = count_parameters(model)

    if args.no_class_weights:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    else:
        class_weights = load_class_weights(args.splits_dir, device=device)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=args.label_smoothing,
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)

    ckpt_dir = args.output_dir / "checkpoints"
    log_dir = args.output_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = ckpt_dir / f"{model_name}_best.pth"
    history_csv_path = log_dir / f"{model_name}_history.csv"
    summary_json_path = log_dir / f"{model_name}_train_summary.json"

    print("\n" + "=" * 78)
    print(f"MODEL EĞİTİMİ BAŞLIYOR: {model_name}")
    print(
        f"Cihaz: {device} | AMP: {use_amp} | Epochs: {args.epochs} | "
        f"Batch: {args.batch_size} | LR: {args.lr} | Parametre: {total_params:,}"
    )
    print("=" * 78)

    history_rows: List[Dict[str, object]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_val_acc = 0.0
    best_val_f1 = -1.0
    no_improve_epochs = 0

    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )
        val_loss, val_acc, val_f1 = validate_one_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step(val_f1)
        ep_sec = time.perf_counter() - ep_start

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "lr": current_lr,
                "epoch_sec": round(ep_sec, 2),
            }
        )

        marker = ""
        if val_f1 > best_val_f1 + 1e-4:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve_epochs = 0
            marker = " * (EN İYİ F1)"

            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "num_classes": 4,
                    "dropout": args.dropout,
                    "image_size": args.image_size,
                    "state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
        else:
            no_improve_epochs += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:5.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
            f"LR: {current_lr:.1e}{marker}"
        )

        # Her epoch sonunda geçmişi diske yaz (kesinti olursa veri kaybı olmaz)
        pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

        if no_improve_epochs >= args.patience:
            print(
                f"\n[EarlyStopping] {args.patience} epoch boyunca val_macro_f1 iyileşmedi. "
                f"Eğitim Epoch {epoch}'te durduruldu."
            )
            break

    total_duration_sec = time.perf_counter() - train_start

    summary: Dict[str, object] = {
        "model_name": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_params": total_params,
        "trainable_params": trainable_params,
        "epochs_configured": args.epochs,
        "epochs_ran": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": round(best_val_acc, 6),
        "best_val_macro_f1": round(best_val_f1, 6),
        "training_time_sec": round(total_duration_sec, 2),
        "training_time_str": format_duration(total_duration_sec),
        "hyperparams": {
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "label_smoothing": args.label_smoothing,
            "patience": args.patience,
            "monitor": "val_macro_f1",
            "image_size": args.image_size,
            "use_class_weights": not args.no_class_weights,
            "use_amp": use_amp,
            "seed": args.seed,
        },
        "checkpoint_path": str(best_ckpt_path.resolve()),
        "history_csv_path": str(history_csv_path.resolve()),
    }

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"\n[TAMAMLANDI] {model_name} | En İyi Epoch: {best_epoch} | "
        f"Val Loss: {best_val_loss:.4f} | Val Acc: {best_val_acc:.4f} | "
        f"Süre: {format_duration(total_duration_sec)}"
    )
    print(f"  Ağırlık dosyası: {best_ckpt_path}")
    print(f"  Geçmiş CSV     : {history_csv_path}")

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CBIS-DDSM 4 sınıflı meme lezyonu modelleri eğitim betiği."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=[*SUPPORTED_MODELS, "all"],
        help="Eğitilecek model adı veya tüm modeller için 'all' (varsayılan: all).",
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_to_train = list(SUPPORTED_MODELS) if args.model == "all" else [args.model]
    summaries = []
    for m_name in models_to_train:
        summaries.append(train_model(m_name, args, device))

    print("\n" + "=" * 78)
    print("EĞİTİM ÖZETİ")
    print("=" * 78)
    for s in summaries:
        print(
            f"  {s['model_name']:16s} | En İyi Epoch: {s['best_epoch']:2d}/{s['epochs_ran']:2d} | "
            f"Val Loss: {s['best_val_loss']:.4f} | Val Acc: {s['best_val_acc']:.4f} | "
            f"Süre: {s['training_time_str']}"
        )


if __name__ == "__main__":
    main()
