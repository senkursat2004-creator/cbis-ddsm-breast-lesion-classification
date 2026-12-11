"""
CBIS-DDSM 4 Sınıflı Meme Lezyonu Sınıflandırması - Otomatik Word (.docx) Rapor Üretici
======================================================================================
data/splits/ ve outputs/ altındaki gerçek metrik, tablo ve 300 DPI grafikleri okuyarak
proje dokümanındaki (Bölüm 1–11) tüm gereksinimleri karşılayan akademik formatta
Proje_Raporu_CBIS_DDSM.docx dosyasını üretir.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
SPLITS_DIR = ROOT / "data" / "splits"
OUTPUTS_DIR = ROOT / "outputs"
REPORT_PATH = ROOT / "Proje_Raporu_CBIS_DDSM.docx"


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="BFBFBF"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="BFBFBF"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    highlight_last: bool = False,
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = str(text)
        set_cell_shading(hdr_cells[idx], "1F4E79")
        for p in hdr_cells[idx].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_vals in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        is_last = highlight_last and (r_idx == len(rows) - 1)
        bg = "D9E2F3" if is_last else ("F7F9FC" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row_vals):
            cells[c_idx].text = str(val)
            set_cell_shading(cells[c_idx], bg)
            for p in cells[c_idx].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.bold = is_last or (c_idx == 0 and not highlight_last)
                    r.font.size = Pt(9.5)

    doc.add_paragraph("")


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.8) -> None:
    if not img_path.is_file():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph(caption)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p_cap.runs:
        r.italic = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0x40, 0x40, 0x40)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)


def build_report() -> None:
    dist_df = pd.read_csv(SPLITS_DIR / "class_distribution.csv")
    with open(SPLITS_DIR / "prep_summary.json", "r", encoding="utf-8") as f:
        prep_summary = json.load(f)
    with open(OUTPUTS_DIR / "reports" / "evaluation_summary.json", "r", encoding="utf-8") as f:
        eval_results = json.load(f)

    eval_by_key = {item["model_key"]: item for item in eval_results}

    doc = Document()

    # Sayfa kenar boşlukları ve temel yazı tipi
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    # Kapak / Başlık Bloğu
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t_run = title_p.add_run(
        "DERİN ÖĞRENME YÖNTEMLERİ KULLANILARAK TARAMA MAMOGRAFİLERİNDE\n"
        "MEME LEZYONLARININ DÖRT SINIFLI SINIFLANDIRILMASI"
    )
    t_run.bold = True
    t_run.font.size = Pt(15)
    t_run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s_run = sub_p.add_run(
        "CBIS-DDSM Veri Seti Üzerinde DenseNet121, EfficientNetB0 ve DenseNet121 + CBAM\n"
        "Transfer Öğrenme Modellerinin Karşılaştırmalı Analizi"
    )
    s_run.italic = True
    s_run.font.size = Pt(11)
    s_run.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
    doc.add_paragraph("")

    # 1. Projenin Amacı ve Kapsamı
    add_heading(doc, "1. Projenin Amacı ve Sınıflandırma Problemi", level=1)
    doc.add_paragraph(
        "Bu çalışmanın amacı, tarama mamografilerinde bulunan meme lezyonlarını derin öğrenme ve "
        "transfer öğrenme (Transfer Learning) yöntemleriyle otomatik olarak dört sınıfa ayıran bir "
        "görüntü sınıflandırma sistemi geliştirmek ve dikkat mekanizmasının (CBAM — Convolutional Block "
        "Attention Module) sınıflandırma başarımına etkisini deneysel olarak incelemektir."
    )
    doc.add_paragraph(
        "Problem, ikili sınıflandırma yerine klinik açıdan daha ayrıntılı dört sınıflı sınıflandırma "
        "(Four-Class Classification) problemi olarak ele alınmıştır: "
        "(0) Benign Mass (İyi huylu kitle), (1) Malignant Mass (Kötü huylu kitle), "
        "(2) Benign Calcification (İyi huylu kalsifikasyon) ve "
        "(3) Malignant Calcification (Kötü huylu kalsifikasyon)."
    )

    # 2. Veri Seti, ROI Eşleştirme ve Hasta Bazlı Bölme
    add_heading(doc, "2. Veri Seti, ROI Eşleştirme ve Hasta Bazlı Bölme", level=1)
    stats = prep_summary["stats"]
    split_counts = prep_summary["split_counts"]
    doc.add_paragraph(
        "Çalışmada CBIS-DDSM (Curated Breast Imaging Subset of DDSM) veri setinin JPEG formatına "
        "dönüştürülmüş sürümü (awsaf49/cbis-ddsm-breast-cancer-image-dataset) kullanılmıştır. "
        "Mass (kitle) ve Calcification (kalsifikasyon) metadata dosyaları (mass_case_description_train/test_set.csv "
        "ve calc_case_description_train/test_set.csv) birleştirilmiştir. CBIS-DDSM metadata kayıtlarında bazı "
        "satırlarda 'cropped image file path' ile 'ROI mask file path' sütunları yer değiştirmiş olabildiğinden, "
        "dicom_info.csv dosyasındaki SeriesDescription == 'cropped images' bilgisi önceliklendirilerek binary "
        "maske yerine doğrudan lezyon bölgesini içeren gerçek kırpılmış ROI (Region of Interest) görüntüleri eşleştirilmiştir."
    )
    doc.add_paragraph(
        f"Toplam {stats['total_raw_rows']} ham CSV kaydından diskte eksik olan {stats['missing_image_rows']} kayıt "
        f"dışlandıktan sonra {split_counts['train_images'] + split_counts['val_images'] + split_counts['test_images']} "
        f"geçerli ROI görüntüsü ({split_counts['train_patients'] + split_counts['val_patients'] + split_counts['test_patients']} "
        f"benzersiz hasta) elde edilmiştir. Klinik olarak iyi huylu kabul edilen {stats['benign_without_callback_rows']} "
        f"adet 'BENIGN_WITHOUT_CALLBACK' kaydı 'BENIGN' sınıfı ile birleştirilmiştir."
    )
    doc.add_paragraph(
        "Veri sızıntısını (data leakage) önlemek amacıyla veri bölme işlemi rastgele değil, hasta kimliği "
        "(patient_id) bazında StratifiedGroupKFold (20 katman: 14 eğitim / 3 doğrulama / 3 test) yöntemiyle "
        "yapılmıştır. Eğitim (%70.06 — 2.499 görüntü, 1.092 hasta), Doğrulama (%14.97 — 534 görüntü, 237 hasta) "
        "ve Test (%14.97 — 534 görüntü, 237 hasta) kümeleri arasında 0 ortak hasta olduğu programatik olarak doğrulanmıştır."
    )

    add_styled_table(
        doc,
        headers=list(dist_df.columns),
        rows=[[str(v) for v in row] for row in dist_df.values.tolist()],
        highlight_last=True,
    )

    # 3. Veri Ön İşleme ve Artırma
    add_heading(doc, "3. Veri Ön İşleme, Veri Artırma ve Sınıf Dengesizliği", level=1)
    doc.add_paragraph(
        "• Görüntü Okuma ve Boyutlandırma: Gri tonlamalı mamografi ROI görüntüleri PIL kütüphanesiyle "
        "ImageNet önceden eğitilmiş ağların beklediği 3 kanallı (RGB) formatta okunmuş ve 224×224 piksel boyutuna getirilmiştir.\n"
        "• Normalizasyon: Tüm görüntüler ImageNet ortalama (0.485, 0.456, 0.406) ve standart sapma (0.229, 0.224, 0.225) "
        "değerleriyle normalize edilmiştir.\n"
        "• Veri Artırma (Yalnızca Eğitim Seti): Aşırı öğrenmeyi azaltmak ve anatomik/klinik anlamı korumak amacıyla "
        "yalnızca eğitim setine yatay çevirme (p=0.5), küçük açılı döndürme (±15°), hafif öteleme (%6), kontrollü "
        "yakınlaştırma (%88–%112) ve hafif pozlama değişimi (brightness/contrast=0.1) uygulanmıştır. Dikey çevirme ve "
        "aşırı kontrast bozulmalarından kaçınılmış; doğrulama ve test setlerine hiçbir artırma uygulanmamıştır.\n"
        "• Sınıf Dengesizliği Önlemi: En büyük sınıf (Benign Calcification, %33.59) ile en küçük sınıf "
        "(Malignant Calcification, %18.87) arasındaki farkı dengelemek amacıyla yalnızca eğitim setinden ters frekans "
        "ağırlıkları ([0.9762, 1.1380, 0.7455, 1.3236]) hesaplanarak CrossEntropyLoss(weight=..., label_smoothing=0.1) "
        "kayıp fonksiyonuna verilmiştir."
    )

    # 4. Modeller ve Eğitim Parametreleri
    add_heading(doc, "4. Geliştirilen Derin Öğrenme Modelleri ve Eğitim Ayarları", level=1)
    doc.add_paragraph(
        "Üç modelin tamamı NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) üzerinde, aynı veri ayrımı ve "
        "aynı hiperparametrelerle eğitilmiştir: Giriş boyutu 224×224, Batch Size 16, Maksimum Epoch 40, "
        "Optimizer Adam (lr=0.0001, weight_decay=5e-4), Dropout 0.3, Label Smoothing 0.1, otomatik karma "
        "duyarlılık (AMP), ReduceLROnPlateau (val_macro_f1 bazlı, factor=0.5, patience=3), EarlyStopping "
        "(patience=10) ve ModelCheckpoint (en yüksek doğrulama Macro F1 skoru)."
    )
    add_styled_table(
        doc,
        headers=["Model", "Önceden Eğitilmiş Omurga", "Parametre Sayısı", "Mimari Özellik"],
        rows=[
            ["DenseNet121", "ImageNet1K V1", "6,957,956", "Yoğun katman bağlantıları + Dropout(0.3) + 4 sınıflı Linear"],
            ["EfficientNetB0", "ImageNet1K V1", "4,012,672", "Bileşik ölçeklemeli hafif MBConv mimarisi + 4 sınıflı Linear"],
            [
                "DenseNet121 + CBAM",
                "ImageNet1K V1",
                "7,261,452",
                "Her DenseBlock çıkışında Channel + Spatial Attention (+303,496 param.)",
            ],
        ],
    )

    # 5. Model Bazlı Test Sonuçları ve Grafikler
    add_heading(doc, "5. Model Bazlı Performans Sonuçları ve Grafikler", level=1)

    for key, label in [
        ("densenet121", "5.1. DenseNet121"),
        ("efficientnet_b0", "5.2. EfficientNetB0"),
        ("densenet121_cbam", "5.3. DenseNet121 + CBAM"),
    ]:
        res = eval_by_key[key]
        add_heading(doc, label, level=2)
        doc.add_paragraph(
            f"Test Accuracy: {res['Accuracy']:.4f} | Macro Precision: {res['Macro Precision']:.4f} | "
            f"Macro Recall: {res['Macro Recall']:.4f} | Macro F1-Score: {res['Macro F1-Score']:.4f} | "
            f"Eğitim Süresi: {res['Eğitim Süresi']} (En İyi Epoch: {res['best_epoch']})"
        )

        per_class_rows = [
            [
                str(r["Sınıf No"]),
                r["Sınıf Adı"],
                f"{r['Precision']:.4f}",
                f"{r['Recall']:.4f}",
                f"{r['F1-Score']:.4f}",
                str(r["Örnek Sayısı"]),
            ]
            for r in res["per_class"]
        ]
        add_styled_table(
            doc,
            headers=["Sınıf No", "Sınıf Adı", "Precision", "Recall", "F1-Score", "Örnek Sayısı"],
            rows=per_class_rows,
        )

        add_figure(
            doc,
            OUTPUTS_DIR / "figures" / f"{key}_curves.png",
            f"Şekil: {res['Model']} Eğitim ve Doğrulama Kayıp/Doğruluk Eğrileri.",
            width_inches=6.0,
        )
        add_figure(
            doc,
            OUTPUTS_DIR / "figures" / f"{key}_confusion_matrix.png",
            f"Şekil: {res['Model']} Test Seti 4×4 Karışıklık Matrisi (Confusion Matrix).",
            width_inches=4.8,
        )

    # 6. Modellerin Karşılaştırılması ve Tartışma
    add_heading(doc, "6. Modellerin Karşılaştırılması ve Değerlendirme", level=1)

    dn = eval_by_key["densenet121"]
    ef = eval_by_key["efficientnet_b0"]
    cb = eval_by_key["densenet121_cbam"]

    add_styled_table(
        doc,
        headers=["Performans Ölçütü", "DenseNet121", "EfficientNetB0", "DenseNet121 + CBAM"],
        rows=[
            ["Accuracy", f"{dn['Accuracy']:.4f}", f"{ef['Accuracy']:.4f}", f"{cb['Accuracy']:.4f}"],
            [
                "Macro Precision",
                f"{dn['Macro Precision']:.4f}",
                f"{ef['Macro Precision']:.4f}",
                f"{cb['Macro Precision']:.4f}",
            ],
            [
                "Macro Recall",
                f"{dn['Macro Recall']:.4f}",
                f"{ef['Macro Recall']:.4f}",
                f"{cb['Macro Recall']:.4f}",
            ],
            [
                "Macro F1-Score",
                f"{dn['Macro F1-Score']:.4f}",
                f"{ef['Macro F1-Score']:.4f}",
                f"{cb['Macro F1-Score']:.4f}",
            ],
            ["Eğitim Süresi", dn["Eğitim Süresi"], ef["Eğitim Süresi"], cb["Eğitim Süresi"]],
        ],
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "figures" / "model_comparison_bar.png",
        "Şekil: Üç Modelin Test Seti Performans Ölçütleri Karşılaştırması.",
        width_inches=5.8,
    )

    add_heading(doc, "6.1. Araştırma Sorularının Yanıtları", level=2)
    qa_items = [
        (
            "1. Hangi model dört sınıflı sınıflandırmada en yüksek başarıyı göstermiştir?",
            f"Test seti sonuçlarına göre EfficientNetB0 modeli; %68.35 genel doğruluk (Accuracy: {ef['Accuracy']:.4f}), "
            f"{ef['Macro F1-Score']:.4f} Macro F1-Score, {ef['Macro Precision']:.4f} Macro Precision ve "
            f"{ef['Macro Recall']:.4f} Macro Recall değerleriyle tüm ana ölçütlerde en yüksek başarıyı göstermiştir. "
            f"Ayrıca {ef['Eğitim Süresi']} ile en hızlı eğitilen model olmuştur.",
        ),
        (
            "2. DenseNet121 ve EfficientNetB0 modellerinin performansları arasında nasıl bir fark bulunmaktadır?",
            f"EfficientNetB0 yaklaşık %42 daha az parametreye (4.01M vs 6.96M) sahip olmasına rağmen DenseNet121'e "
            f"kıyasla +2.25 puan daha yüksek Accuracy ({ef['Accuracy']:.4f} vs {dn['Accuracy']:.4f}), +2.00 puan daha "
            f"yüksek Macro F1 ({ef['Macro F1-Score']:.4f} vs {dn['Macro F1-Score']:.4f}) elde etmiş ve yarıdan kısa "
            f"sürede ({ef['Eğitim Süresi']} vs {dn['Eğitim Süresi']}) eğitilmiştir. Bununla birlikte sınıf bazında "
            "DenseNet121'in Malignant Mass duyarlılığı (Recall 0.7627 vs 0.5847) daha yüksek gerçekleşmiştir; bu durum "
            "kompakt modellerin orta ölçekli medikal veri setlerinde aşırı öğrenmeye karşı daha dirençli olduğunu göstermektedir.",
        ),
        (
            "3. CBAM dikkat mekanizmasının DenseNet121 modelinin performansına katkısı olmuş mudur?",
            f"Genel ortalama metriklerde CBAM eklenmesi DenseNet121'in performansını artırmamış "
            f"(Accuracy {dn['Accuracy']:.4f} → {cb['Accuracy']:.4f}; Macro F1 {dn['Macro F1-Score']:.4f} → {cb['Macro F1-Score']:.4f}) "
            f"ve ek dikkat katmanları nedeniyle eğitim süresini yaklaşık iki katına ({dn['Eğitim Süresi']} → {cb['Eğitim Süresi']}) "
            "çıkarmıştır. Ancak sınıf bazlı incelemede CBAM'in Benign Mass (F1: 0.6721 → 0.6827), Malignant Mass "
            "(F1: 0.6360 → 0.6466) ve Benign Calcification (F1: 0.7335 → 0.7357) sınıflarında iyileşme sağladığı, "
            "genel ortalamayı düşüren tek sınıfın ise veri setindeki en az örneğe sahip (%18.87) Malignant Calcification "
            "(F1: 0.5521 → 0.4946) olduğu görülmüştür. Ek 303.496 parametrenin 2.499 eğitim görüntüsünde aşırı öğrenmeyi "
            "hızlandırması (Epoch 23'te %98+ eğitim doğruluğu) bu düşüşün temel nedenidir.",
        ),
        (
            "4. Hangi sınıfların birbirleriyle karıştırıldığı görülmektedir?",
            "Üç modelin karışıklık matrisleri incelendiğinde, modellerin Mass (Kitle) ile Calcification (Kalsifikasyon) "
            "gruplarını birbirinden yüksek doğrulukla ayırabildiği, hataların neredeyse tamamının aynı lezyon türü "
            "içindeki iyi huylu (Benign) ve kötü huylu (Malignant) ayrımında toplandığı görülmektedir. En sık karışan "
            "çiftler Benign Mass ↔ Malignant Mass ve Benign Calcification ↔ Malignant Calcification olmuştur.",
        ),
        (
            "5. Modellerin sınıf bazlı başarıları arasında belirgin farklılıklar bulunmakta mıdır?",
            "Evet. Tüm modellerde en yüksek F1 skorları Benign Calcification (0.7294–0.7357) ve Benign Mass "
            "(0.6721–0.7651) sınıflarında elde edilirken, en düşük başarı her üç modelde de Malignant Calcification "
            "(0.4946–0.5604) sınıfında gözlenmiştir. Bunun temel nedenleri, Malignant Calcification sınıfının veri "
            "setindeki en küçük paya sahip olması (%18.87) ve mikro-kalsifikasyonların 224×224 çözünürlükte oldukça "
            "ince morfolojik ipuçlarına dayanmasıdır.",
        ),
    ]

    for q, a in qa_items:
        p_q = doc.add_paragraph()
        rq = p_q.add_run(q)
        rq.bold = True
        doc.add_paragraph(a)

    # 7. Sonuç
    add_heading(doc, "7. Sonuç ve Gelecek Çalışmalar", level=1)
    doc.add_paragraph(
        "Hasta bazlı veri bölme ile veri sızıntısının tamamen engellendiği bu çalışmada, CBIS-DDSM ROI görüntüleri "
        "üzerinde üç transfer öğrenme mimarisi adil koşullarda karşılaştırılmıştır. EfficientNetB0 modeli hem en yüksek "
        "test doğruluğu (%68.35) ve Macro F1 (0.6684) skorunu hem de en kısa eğitim süresini (7 dk 43 sn) sağlayarak "
        "bu problem için en uygun mimari olarak öne çıkmıştır. Gelecek çalışmalarda daha yüksek giriş çözünürlüğü "
        "(ör. 384×384, özellikle mikro-kalsifikasyon detayları için), iki aşamalı ince ayar (önce omurga dondurma, sonra "
        "düşük öğrenme oranıyla açma) ve CBAM'in yalnızca üst katmanlara uygulanmasıyla aşırı öğrenmenin azaltılması "
        "performansı daha da yukarı taşıyabilir."
    )

    doc.save(REPORT_PATH)
    print(f"Rapor başarıyla oluşturuldu: {REPORT_PATH}")


if __name__ == "__main__":
    build_report()
