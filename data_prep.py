"""
CBIS-DDSM 4 Sınıflı Meme Lezyonu Sınıflandırması - Veri Hazırlama ve Hasta Bazlı Bölme
======================================================================================
Bu betik:
1. Mass ve Calcification train/test CSV dosyalarını birleştirir.
2. dicom_info.csv (veya doğrudan jpeg/ klasörü) üzerinden gerçek ROI (cropped image)
   dosya yollarını eşleştirir; binary mask dosyalarının yanlışlıkla seçilmesini engeller.
3. 4 sınıfı oluşturur:
   - 0: Benign Mass
   - 1: Malignant Mass
   - 2: Benign Calcification
   - 3: Malignant Calcification
4. patient_id bazlı (veri sızıntısız) ve sınıf dağılımını koruyan (StratifiedGroupKFold)
   %70 Eğitim / %15 Doğrulama / %15 Test ayrımını yapar.
5. Rapor için sınıf dağılımı tablosunu ve yalnızca eğitim setinden hesaplanan
   sınıf ağırlıklarını (class_weights.json) kaydeder.

Kullanım:
    python data_prep.py --data-dir "C:/veri/cbis-ddsm" --output-dir "data/splits"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


CLASS_NAMES: Dict[int, str] = {
    0: "Benign Mass",
    1: "Malignant Mass",
    2: "Benign Calcification",
    3: "Malignant Calcification",
}

CASE_CSV_SPECS: List[Tuple[str, str]] = [
    ("mass_case_description_train_set.csv", "mass"),
    ("mass_case_description_test_set.csv", "mass"),
    ("calc_case_description_train_set.csv", "calcification"),
    ("calc_case_description_test_set.csv", "calcification"),
]


def find_csv_and_jpeg_dirs(data_dir: Path) -> Tuple[Path, Path]:
    """Veri seti kök dizininde csv/ ve jpeg/ klasörlerini bulur."""
    csv_dir = data_dir / "csv"
    jpeg_dir = data_dir / "jpeg"

    if not csv_dir.is_dir():
        # Bazı indirmelerde CSV'ler doğrudan kök klasörde olabilir
        if (data_dir / "mass_case_description_train_set.csv").is_file():
            csv_dir = data_dir
        else:
            raise FileNotFoundError(
                f"CSV klasörü veya metadata dosyaları bulunamadı: {data_dir}\n"
                "Beklenen yapı: <data-dir>/csv/*.csv ve <data-dir>/jpeg/<UID>/*.jpg"
            )

    if not jpeg_dir.is_dir():
        raise FileNotFoundError(
            f"JPEG görüntü klasörü bulunamadı: {jpeg_dir}\n"
            "Kaggle 'awsaf49/cbis-ddsm-breast-cancer-image-dataset' veri setini "
            "indirdikten sonra klasör yolunu --data-dir ile belirtin."
        )

    return csv_dir, jpeg_dir


def extract_series_uid(dcm_path: object) -> Optional[str]:
    """
    CBIS-DDSM CSV'lerindeki DICOM yolundan SeriesInstanceUID değerini çıkarır.
    Örnek:
        Mass-Training_P_00001_LEFT_CC_1/<StudyUID>/<SeriesUID>/000000.dcm
    """
    if pd.isna(dcm_path):
        return None
    cleaned = str(dcm_path).strip().replace("\\", "/")
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) < 2:
        return None
    # Sondan ikinci eleman SeriesInstanceUID'dir (son eleman .dcm dosyası)
    if parts[-1].lower().endswith(".dcm"):
        return parts[-2]
    return parts[-1]


def build_dicom_lookup(csv_dir: Path, jpeg_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """
    dicom_info.csv varsa SeriesInstanceUID -> gerçek cropped image yolu haritası kurar.
    Dönüş:
        cropped_map: Yalnızca SeriesDescription == 'cropped images' olan eşleşmeler
        any_jpeg_map: Herhangi bir SeriesInstanceUID için yedek eşleşme
    """
    cropped_map: Dict[str, Path] = {}
    any_jpeg_map: Dict[str, Path] = {}

    dicom_info_path = csv_dir / "dicom_info.csv"
    if dicom_info_path.is_file():
        dicom_df = pd.read_csv(dicom_info_path)
        for _, row in dicom_df.iterrows():
            raw_img_path = str(row.get("image_path", "")).strip().replace("\\", "/")
            series_uid = str(row.get("SeriesInstanceUID", "")).strip()
            series_desc = str(row.get("SeriesDescription", "")).strip().lower()

            if not raw_img_path or not series_uid:
                continue

            # Kaggle dicom_info.csv yolları genellikle "../jpeg/<UID>/<file>.jpg" şeklindedir
            if "jpeg/" in raw_img_path:
                rel_after_jpeg = raw_img_path.split("jpeg/", 1)[1]
                resolved = jpeg_dir / rel_after_jpeg
            else:
                resolved = jpeg_dir / Path(raw_img_path).name

            if resolved.is_file():
                if "cropped" in series_desc:
                    cropped_map[series_uid] = resolved
                if series_uid not in any_jpeg_map:
                    any_jpeg_map[series_uid] = resolved

    return cropped_map, any_jpeg_map


def resolve_cropped_image_path(
    row: pd.Series,
    jpeg_dir: Path,
    cropped_map: Dict[str, Path],
    any_jpeg_map: Dict[str, Path],
) -> Optional[Path]:
    """
    Bir vaka satırı için gerçek cropped ROI görüntüsünün diskteki yolunu bulur.
    CBIS-DDSM'de bazı satırlarda 'cropped image file path' ile 'ROI mask file path'
    yer değiştirmiş olabildiğinden her iki UID de dicom_info'daki 'cropped images'
    etiketine göre kontrol edilir.
    """
    cropped_uid = extract_series_uid(row.get("cropped image file path"))
    roi_mask_uid = extract_series_uid(row.get("ROI mask file path"))

    # 1. Öncelik: dicom_info.csv'de açıkça 'cropped images' olarak işaretli dosya
    if cropped_uid and cropped_uid in cropped_map:
        return cropped_map[cropped_uid]
    if roi_mask_uid and roi_mask_uid in cropped_map:
        return cropped_map[roi_mask_uid]

    # 2. Yedek: cropped_uid klasöründe tek veya ilk uygun JPEG'i bul
    if cropped_uid:
        if cropped_uid in any_jpeg_map:
            return any_jpeg_map[cropped_uid]
        uid_folder = jpeg_dir / cropped_uid
        if uid_folder.is_dir():
            jpgs = sorted(uid_folder.glob("*.jpg"))
            if jpgs:
                return jpgs[0]

    return None


def map_label(
    abnormality_type: str,
    pathology_raw: object,
    merge_without_callback: bool = True,
) -> Optional[Tuple[int, str]]:
    """
    Patoloji ve lezyon türünü 0..3 sınıf etiketine dönüştürür.
    """
    if pd.isna(pathology_raw):
        return None
    pathology = str(pathology_raw).strip().upper()

    if pathology == "BENIGN_WITHOUT_CALLBACK":
        if merge_without_callback:
            pathology = "BENIGN"
        else:
            return None

    if pathology not in {"BENIGN", "MALIGNANT"}:
        return None

    if abnormality_type == "mass":
        label = 0 if pathology == "BENIGN" else 1
    elif abnormality_type == "calcification":
        label = 2 if pathology == "BENIGN" else 3
    else:
        return None

    return label, CLASS_NAMES[label]


def load_and_merge_metadata(
    csv_dir: Path,
    jpeg_dir: Path,
    merge_without_callback: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """4 CSV dosyasını okur, ROI görüntüleriyle eşleştirir ve tek DataFrame'de birleştirir."""
    cropped_map, any_jpeg_map = build_dicom_lookup(csv_dir, jpeg_dir)

    records: List[Dict[str, object]] = []
    stats = {
        "total_raw_rows": 0,
        "benign_without_callback_rows": 0,
        "skipped_label_rows": 0,
        "missing_image_rows": 0,
        "duplicate_image_rows": 0,
    }

    for filename, lesion_type in CASE_CSV_SPECS:
        csv_path = csv_dir / filename
        if not csv_path.is_file():
            raise FileNotFoundError(f"Beklenen CSV dosyası bulunamadı: {csv_path}")

        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        stats["total_raw_rows"] += len(df)

        for _, row in df.iterrows():
            raw_patho = str(row.get("pathology", "")).strip().upper()
            if raw_patho == "BENIGN_WITHOUT_CALLBACK":
                stats["benign_without_callback_rows"] += 1

            mapped = map_label(
                abnormality_type=lesion_type,
                pathology_raw=raw_patho,
                merge_without_callback=merge_without_callback,
            )
            if mapped is None:
                stats["skipped_label_rows"] += 1
                continue

            img_path = resolve_cropped_image_path(row, jpeg_dir, cropped_map, any_jpeg_map)
            if img_path is None:
                stats["missing_image_rows"] += 1
                continue

            label_id, class_name = mapped
            records.append(
                {
                    "patient_id": str(row["patient_id"]).strip(),
                    "lesion_type": lesion_type,
                    "pathology_raw": raw_patho,
                    "label": label_id,
                    "class_name": class_name,
                    "image_path": str(img_path.resolve()),
                    "source_csv": filename,
                    "breast_side": str(row.get("left or right breast", "")).strip(),
                    "image_view": str(row.get("image view", "")).strip(),
                    "abnormality_id": row.get("abnormality id", np.nan),
                }
            )

    merged_df = pd.DataFrame(records)
    if merged_df.empty:
        raise RuntimeError(
            "Hiçbir görüntü yolu eşleştirilemedi! --data-dir klasör yapısını kontrol edin."
        )

    before_dedup = len(merged_df)
    merged_df = merged_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    stats["duplicate_image_rows"] = before_dedup - len(merged_df)

    return merged_df, stats


def split_patient_level(
    df: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    StratifiedGroupKFold (20 katman) kullanarak:
      - 14 katman (~%70) -> Eğitim (train)
      -  3 katman (~%15) -> Doğrulama (val)
      -  3 katman (~%15) -> Test (test)
    şeklinde hasta bazlı ve sınıf dengesini koruyan bölme yapar.
    """
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold_ids = np.zeros(len(df), dtype=int)

    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df, y=df["label"], groups=df["patient_id"])
    ):
        fold_ids[val_idx] = fold_idx

    train_df = df[fold_ids < 14].copy().reset_index(drop=True)
    val_df = df[(fold_ids >= 14) & (fold_ids < 17)].copy().reset_index(drop=True)
    test_df = df[fold_ids >= 17].copy().reset_index(drop=True)

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # Veri sızıntısı (patient leakage) doğrulaması
    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    test_patients = set(test_df["patient_id"])

    assert train_patients.isdisjoint(val_patients), "HATA: Train ve Val arasında ortak hasta var!"
    assert train_patients.isdisjoint(test_patients), "HATA: Train ve Test arasında ortak hasta var!"
    assert val_patients.isdisjoint(test_patients), "HATA: Val ve Test arasında ortak hasta var!"

    return train_df, val_df, test_df


def build_distribution_table(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Rapor için sınıf bazlı görüntü ve hasta dağılım tablosu üretir."""
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    total_images = len(all_df)

    rows = []
    for label_id, class_name in CLASS_NAMES.items():
        tr_sub = train_df[train_df["label"] == label_id]
        va_sub = val_df[val_df["label"] == label_id]
        te_sub = test_df[test_df["label"] == label_id]
        all_sub = all_df[all_df["label"] == label_id]

        rows.append(
            {
                "Sınıf No": label_id,
                "Sınıf Adı": class_name,
                "Eğitim (Görüntü)": len(tr_sub),
                "Doğrulama (Görüntü)": len(va_sub),
                "Test (Görüntü)": len(te_sub),
                "Toplam (Görüntü)": len(all_sub),
                "Oran (%)": round(100.0 * len(all_sub) / total_images, 2),
                "Toplam Hasta": all_sub["patient_id"].nunique(),
            }
        )

    rows.append(
        {
            "Sınıf No": "-",
            "Sınıf Adı": "TOPLAM",
            "Eğitim (Görüntü)": len(train_df),
            "Doğrulama (Görüntü)": len(val_df),
            "Test (Görüntü)": len(test_df),
            "Toplam (Görüntü)": total_images,
            "Oran (%)": 100.0,
            "Toplam Hasta": all_df["patient_id"].nunique(),
        }
    )

    return pd.DataFrame(rows)


def compute_train_class_weights(train_df: pd.DataFrame) -> Dict[str, object]:
    """
    Yalnızca eğitim seti üzerinden dengeli sınıf ağırlıklarını hesaplar:
        weight_c = N_train / (num_classes * count_c)
    """
    num_classes = len(CLASS_NAMES)
    total_train = len(train_df)
    counts = train_df["label"].value_counts().to_dict()

    weights_list: List[float] = []
    weights_by_class: Dict[str, float] = {}

    for label_id, class_name in CLASS_NAMES.items():
        c_count = counts.get(label_id, 0)
        if c_count == 0:
            raise ValueError(f"Eğitim setinde '{class_name}' (sınıf {label_id}) için örnek yok!")
        w = total_train / (num_classes * c_count)
        weights_list.append(round(float(w), 6))
        weights_by_class[class_name] = round(float(w), 6)

    return {
        "weights_ordered": weights_list,
        "weights_by_class": weights_by_class,
        "formula": "N_train / (num_classes * count_c)",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CBIS-DDSM metadata birleştirme, ROI eşleştirme ve hasta bazlı bölme."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="CBIS-DDSM veri setinin kök dizini (içinde csv/ ve jpeg/ klasörleri olmalı).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/splits"),
        help="Oluşturulan CSV ve rapor dosyalarının kaydedileceği klasör (varsayılan: data/splits).",
    )
    parser.add_argument(
        "--exclude-without-callback",
        action="store_true",
        help="Verilirse BENIGN_WITHOUT_CALLBACK örnekleri dışlanır (varsayılan: BENIGN ile birleştirilir).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Tekrarlanabilirlik için rastgelelik tohumu (varsayılan: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_without_callback = not args.exclude_without_callback

    csv_dir, jpeg_dir = find_csv_and_jpeg_dirs(args.data_dir)
    print(f"[1/4] Veri dizini doğrulandı:\n  CSV : {csv_dir}\n  JPEG: {jpeg_dir}")

    merged_df, stats = load_and_merge_metadata(
        csv_dir=csv_dir,
        jpeg_dir=jpeg_dir,
        merge_without_callback=merge_without_callback,
    )
    print("\n[2/4] Metadata birleştirme ve ROI eşleştirme özeti:")
    print(f"  Toplam ham CSV satırı         : {stats['total_raw_rows']}")
    print(
        f"  BENIGN_WITHOUT_CALLBACK sayısı: {stats['benign_without_callback_rows']} "
        f"({'BENIGN ile birleştirildi' if merge_without_callback else 'dışlandı'})"
    )
    print(f"  Atlanan etiket satırı         : {stats['skipped_label_rows']}")
    print(f"  Diskte bulunamayan görüntü    : {stats['missing_image_rows']}")
    print(f"  Tekrar eden yol (elenen)      : {stats['duplicate_image_rows']}")
    print(f"  Kullanılabilir ROI görüntüsü  : {len(merged_df)}")
    print(f"  Benzersiz hasta sayısı        : {merged_df['patient_id'].nunique()}")

    train_df, val_df, test_df = split_patient_level(merged_df, seed=args.seed)
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    print("\n[3/4] Hasta bazlı bölme tamamlandı (0 ortak hasta doğrulandı):")
    print(
        f"  Train: {len(train_df):4d} görüntü ({100*len(train_df)/len(all_df):5.2f}%) | "
        f"{train_df['patient_id'].nunique():4d} hasta"
    )
    print(
        f"  Val  : {len(val_df):4d} görüntü ({100*len(val_df)/len(all_df):5.2f}%) | "
        f"{val_df['patient_id'].nunique():4d} hasta"
    )
    print(
        f"  Test : {len(test_df):4d} görüntü ({100*len(test_df)/len(all_df):5.2f}%) | "
        f"{test_df['patient_id'].nunique():4d} hasta"
    )

    dist_df = build_distribution_table(train_df, val_df, test_df)
    class_weights = compute_train_class_weights(train_df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(args.output_dir / "all_data.csv", index=False)
    train_df.to_csv(args.output_dir / "train.csv", index=False)
    val_df.to_csv(args.output_dir / "val.csv", index=False)
    test_df.to_csv(args.output_dir / "test.csv", index=False)
    dist_df.to_csv(args.output_dir / "class_distribution.csv", index=False)

    with open(args.output_dir / "class_weights.json", "w", encoding="utf-8") as f:
        json.dump(class_weights, f, indent=2, ensure_ascii=False)

    summary = {
        "data_dir": str(args.data_dir.resolve()),
        "seed": args.seed,
        "merge_benign_without_callback": merge_without_callback,
        "stats": stats,
        "split_counts": {
            "train_images": len(train_df),
            "val_images": len(val_df),
            "test_images": len(test_df),
            "train_patients": int(train_df["patient_id"].nunique()),
            "val_patients": int(val_df["patient_id"].nunique()),
            "test_patients": int(test_df["patient_id"].nunique()),
        },
        "class_weights": class_weights,
    }
    with open(args.output_dir / "prep_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n[4/4] Sınıf Dağılımı Tablosu (Rapor için):")
    print(dist_df.to_string(index=False))

    print("\nEğitim Seti Sınıf Ağırlıkları (CrossEntropyLoss için):")
    for cname, w in class_weights["weights_by_class"].items():
        print(f"  {cname:24s}: {w:.4f}")

    print(f"\nTüm çıktılar kaydedildi: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
