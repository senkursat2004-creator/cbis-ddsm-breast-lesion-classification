"""
CBIS-DDSM 4 Sınıflı Meme Lezyonu Sınıflandırması - Değerlendirme & Görselleştirme
=================================================================================
Eğitilen modellerin en iyi ağırlıklarını (.pth) test seti üzerinde tek seferde
değerlendirir ve proje raporu için tüm çıktıları üretir:
  1. Her model için Eğitim/Doğrulama Kayıp (Loss) ve Doğruluk (Accuracy) grafikleri
  2. Her model için 4x4 Confusion Matrix (hem adet hem satır yüzdesi)
  3. Her model için Genel Accuracy, 4 sınıf ayrı Precision/Recall/F1-Score ve Macro F1-Score
  4. Üç modelin karşılaştırma tablosu (CSV + Markdown) ve karşılaştırma çubuk grafiği
  5. En çok karıştırılan sınıf çiftlerinin otomatik özeti (JSON)

Kullanım:
    python evaluate.py --splits-dir data/splits --output-dir outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from dataset import CLASS_NAMES, create_dataloaders
from models import SUPPORTED_MODELS, build_model


DISPLAY_NAMES: Dict[str, str] = {
    "densenet121": "DenseNet121",
    "efficientnet_b0": "EfficientNetB0",
    "densenet121_cbam": "DenseNet121 + CBAM",
}

SHORT_CLASS_LABELS: List[str] = [
    "Benign\nMass",
    "Malignant\nMass",
    "Benign\nCalc.",
    "Malignant\nCalc.",
]


@torch.no_grad()
def predict_on_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test seti üzerinde (y_true, y_pred, y_prob) döndürür."""
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_targets.extend(labels.numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.append(probs.cpu().numpy())

    return (
        np.array(all_targets, dtype=int),
        np.array(all_preds, dtype=int),
        np.vstack(all_probs),
    )


def plot_training_curves(
    history_csv: Path,
    model_name: str,
    save_path: Path,
    best_epoch: int | None = None,
) -> None:
    """Eğitim ve doğrulama Loss + Accuracy eğrilerini yan yana çizer."""
    if not history_csv.is_file():
        return

    df = pd.read_csv(history_csv)
    title_name = DISPLAY_NAMES.get(model_name, model_name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    # Loss eğrisi
    axes[0].plot(df["epoch"], df["train_loss"], label="Eğitim Kaybı", linewidth=2)
    axes[0].plot(df["epoch"], df["val_loss"], label="Doğrulama Kaybı", linewidth=2)
    if best_epoch is not None:
        axes[0].axvline(
            best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"En İyi Epoch ({best_epoch})"
        )
    axes[0].set_title(f"{title_name} - Kayıp (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Accuracy eğrisi
    axes[1].plot(df["epoch"], df["train_acc"] * 100.0, label="Eğitim Doğruluğu", linewidth=2)
    axes[1].plot(df["epoch"], df["val_acc"] * 100.0, label="Doğrulama Doğruluğu", linewidth=2)
    if best_epoch is not None:
        axes[1].axvline(
            best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"En İyi Epoch ({best_epoch})"
        )
    axes[1].set_title(f"{title_name} - Doğruluk (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Doğruluk (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    save_path: Path,
) -> None:
    """4x4 Confusion Matrix grafiğini adet ve satır yüzdesiyle çizer."""
    title_name = DISPLAY_NAMES.get(model_name, model_name)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=300)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=SHORT_CLASS_LABELS,
        yticklabels=SHORT_CLASS_LABELS,
        cbar=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"{title_name} - Test Seti Karışıklık Matrisi (4×4)", pad=12)
    ax.set_xlabel("Tahmin Edilen Sınıf")
    ax.set_ylabel("Gerçek Sınıf")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(comparison_df: pd.DataFrame, save_path: Path) -> None:
    """Üç modelin Accuracy, Macro Precision, Macro Recall ve Macro F1 skorlarını karşılaştırır."""
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    for idx, row in comparison_df.iterrows():
        values = [float(row[m]) * 100.0 for m in metrics]
        offset = (idx - (len(comparison_df) - 1) / 2.0) * width
        bars = ax.bar(x + offset, values, width=width, label=row["Model"])
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Skor (%)")
    ax.set_ylim(0, 108)
    ax.set_title("CBIS-DDSM 4 Sınıflı Test Seti Model Karşılaştırması")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def get_top_confusions(cm: np.ndarray, top_k: int = 3) -> List[Dict[str, object]]:
    """En çok karıştırılan (gerçek != tahmin) sınıf çiftlerini döndürür."""
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_class": CLASS_NAMES[i],
                        "predicted_class": CLASS_NAMES[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_k]


def evaluate_single_model(
    model_name: str,
    args: argparse.Namespace,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, object] | None:
    """Tek bir modeli checkpoint'ten yükler, test eder, grafik ve tablolarını kaydeder."""
    ckpt_path = args.output_dir / "checkpoints" / f"{model_name}_best.pth"
    if not ckpt_path.is_file():
        print(f"[ATLANDI] Checkpoint bulunamadı: {ckpt_path}")
        return None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = build_model(
        model_name=model_name,
        num_classes=int(ckpt.get("num_classes", 4)),
        pretrained=False,
        dropout=float(ckpt.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    y_true, y_pred, _ = predict_on_loader(model, test_loader, device)

    acc = float(accuracy_score(y_true, y_pred))
    prec_c, rec_c, f1_c, supp_c = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    # Eğitim özeti varsa süreyi ve en iyi epoch'u oku
    train_summary_path = args.output_dir / "logs" / f"{model_name}_train_summary.json"
    training_time_str = "-"
    training_time_sec = None
    best_epoch = ckpt.get("epoch")
    if train_summary_path.is_file():
        with open(train_summary_path, "r", encoding="utf-8") as f:
            ts = json.load(f)
        training_time_str = ts.get("training_time_str", "-")
        training_time_sec = ts.get("training_time_sec")
        best_epoch = ts.get("best_epoch", best_epoch)

    fig_dir = args.output_dir / "figures"
    rep_dir = args.output_dir / "reports"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    # Sınıf bazlı tablo kaydet
    per_class_rows = []
    for i in range(4):
        per_class_rows.append(
            {
                "Sınıf No": i,
                "Sınıf Adı": CLASS_NAMES[i],
                "Precision": round(float(prec_c[i]), 4),
                "Recall": round(float(rec_c[i]), 4),
                "F1-Score": round(float(f1_c[i]), 4),
                "Örnek Sayısı": int(supp_c[i]),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(rep_dir / f"{model_name}_per_class_metrics.csv", index=False)

    # Grafikler
    history_csv = args.output_dir / "logs" / f"{model_name}_history.csv"
    plot_training_curves(
        history_csv=history_csv,
        model_name=model_name,
        save_path=fig_dir / f"{model_name}_curves.png",
        best_epoch=best_epoch,
    )
    plot_confusion_matrix(
        cm=cm,
        model_name=model_name,
        save_path=fig_dir / f"{model_name}_confusion_matrix.png",
    )

    top_confusions = get_top_confusions(cm, top_k=3)

    print("\n" + "=" * 78)
    print(f"TEST SONUÇLARI: {DISPLAY_NAMES.get(model_name, model_name)}")
    print("=" * 78)
    print(
        f"Accuracy: {acc:.4f} | Macro Precision: {macro_prec:.4f} | "
        f"Macro Recall: {macro_rec:.4f} | Macro F1: {macro_f1:.4f} | "
        f"Eğitim Süresi: {training_time_str}"
    )
    print("\nSınıf Bazlı Metrikler:")
    print(per_class_df.to_string(index=False))
    print("\nEn Çok Karıştırılan Sınıf Çiftleri:")
    for pair in top_confusions:
        print(
            f"  Gerçek: {pair['true_class']:24s} -> "
            f"Tahmin: {pair['predicted_class']:24s} ({pair['count']} örnek)"
        )

    return {
        "model_key": model_name,
        "Model": DISPLAY_NAMES.get(model_name, model_name),
        "Accuracy": round(acc, 4),
        "Macro Precision": round(float(macro_prec), 4),
        "Macro Recall": round(float(macro_rec), 4),
        "Macro F1-Score": round(float(macro_f1), 4),
        "Eğitim Süresi": training_time_str,
        "training_time_sec": training_time_sec,
        "best_epoch": best_epoch,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_rows,
        "top_confusions": top_confusions,
    }


def write_comparison_markdown(comparison_df: pd.DataFrame, md_path: Path) -> None:
    """Proje dokümanı Bölüm 9 formatında Markdown karşılaştırma tablosu yazar."""
    headers = ["Performans Ölçütü"] + comparison_df["Model"].tolist()
    metric_keys = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-Score",
        "Eğitim Süresi",
    ]

    lines = [
        "# Modellerin Test Seti Performans Karşılaştırması",
        "",
        "| " + " | ".join(headers) + " |",
        "| :--- | " + " | ".join([":---:"] * len(comparison_df)) + " |",
    ]

    for m_key in metric_keys:
        vals = []
        for _, row in comparison_df.iterrows():
            v = row[m_key]
            vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append(f"| {m_key} | " + " | ".join(vals) + " |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CBIS-DDSM eğitilmiş modellerini test seti üzerinde değerlendirir."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=[*SUPPORTED_MODELS, "all"],
        help="Değerlendirilecek model adı veya tümü için 'all' (varsayılan: all).",
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders = create_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )
    test_loader = loaders["test"]

    models_to_eval = list(SUPPORTED_MODELS) if args.model == "all" else [args.model]
    results = []
    for m_name in models_to_eval:
        res = evaluate_single_model(m_name, args, test_loader, device)
        if res is not None:
            results.append(res)

    if not results:
        print("\nDeğerlendirilecek eğitilmiş model bulunamadı. Önce train.py çalıştırın.")
        return

    rep_dir = args.output_dir / "reports"
    fig_dir = args.output_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    comp_cols = [
        "Model",
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-Score",
        "Eğitim Süresi",
    ]
    comparison_df = pd.DataFrame([{c: r[c] for c in comp_cols} for r in results])
    comparison_df.to_csv(rep_dir / "model_comparison_table.csv", index=False)
    write_comparison_markdown(comparison_df, rep_dir / "model_comparison_table.md")

    with open(rep_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if len(comparison_df) >= 2:
        plot_model_comparison(comparison_df, fig_dir / "model_comparison_bar.png")

    print("\n" + "=" * 78)
    print("GENEL KARŞILAŞTIRMA TABLOSU (Bölüm 9)")
    print("=" * 78)
    print(comparison_df.to_string(index=False))
    print(f"\nTüm rapor ve grafikler kaydedildi: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
