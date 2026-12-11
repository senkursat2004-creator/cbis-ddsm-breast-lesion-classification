# CBIS-DDSM Meme Lezyonlarının Dört Sınıflı Sınıflandırılması (Derin Öğrenme & CBAM)

Bu proje, **CBIS-DDSM** (Curated Breast Imaging Subset of DDSM) tarama mamografisi ROI görüntüleri üzerinde **Transfer Öğrenme (Transfer Learning)** ve **CBAM (Convolutional Block Attention Module)** dikkat mekanizmasını kullanarak dört sınıflı meme lezyonu sınıflandırması yapan modüler bir PyTorch çalışmasıdır.

**Geliştirici:** [senkursat2004-creator](https://github.com/senkursat2004-creator)

---

## Sınıflandırma Problemi (4 Sınıf)

| Sınıf No | Sınıf Adı | Açıklama | Toplam ROI | Eğitim (%70) | Doğrulama (%15) | Test (%15) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | Benign Mass | İyi huylu kitle | 912 | 640 | 136 | 136 |
| 1 | Malignant Mass | Kötü huylu kitle | 784 | 549 | 117 | 118 |
| 2 | Benign Calcification | İyi huylu kalsifikasyon | 1.198 | 838 | 180 | 180 |
| 3 | Malignant Calcification | Kötü huylu kalsifikasyon | 673 | 472 | 101 | 100 |
| **-** | **TOPLAM** | **1.566 benzersiz hasta** | **3.567** | **2.499** | **534** | **534** |

- **Veri Sızıntısı Önlemi:** Veri seti `patient_id` bazında `StratifiedGroupKFold` ile bölünmüş, Eğitim / Doğrulama / Test kümeleri arasında **0 ortak hasta** olduğu programatik olarak doğrulanmıştır.
- **Patoloji Etiketleme:** `BENIGN_WITHOUT_CALLBACK` (682 örnek) kayıtları `BENIGN` sınıfına dahil edilmiştir.
- **ROI Eşleştirme:** `dicom_info.csv` içindeki `SeriesDescription == 'cropped images'` bilgisi önceliklendirilerek binary maske yerine gerçek kırpılmış lezyon görüntüleri kullanılmıştır.

---

## Karşılaştırılan Modeller ve Test Sonuçları

Üç model de aynı hasta bazlı veri ayrımı ve aynı hiperparametrelerle (`224×224`, `Adam lr=0.0001`, `weight_decay=5e-4`, `batch_size=16`, `dropout=0.3`, sınıf ağırlıklı `CrossEntropyLoss` + `label_smoothing=0.1`, `AMP`, `EarlyStopping`) **NVIDIA GeForce RTX 3050 Laptop GPU** üzerinde eğitilmiştir.

| Performans Ölçütü | DenseNet121 | EfficientNetB0 | DenseNet121 + CBAM |
| :--- | :---: | :---: | :---: |
| **Accuracy** | `0.6610` | **`0.6835`** | `0.6592` |
| **Macro Precision** | `0.6595` | **`0.6695`** | `0.6475` |
| **Macro Recall** | `0.6517` | **`0.6730`** | `0.6410` |
| **Macro F1-Score** | `0.6484` | **`0.6684`** | `0.6399` |
| **Eğitim Süresi** | `16 dk 08 sn` | **`7 dk 43 sn`** | `33 dk 14 sn` |

![Model Karşılaştırması](outputs/figures/model_comparison_bar.png)

### Temel Bulgular
- **En başarılı model:** **EfficientNetB0** (`%68.35` Accuracy, `0.6684` Macro F1) daha az parametreyle (4.01M vs 6.96M) hem en yüksek doğruluğa hem de en kısa eğitim süresine ulaşmıştır.
- **CBAM etkisi:** Genel ortalamada CBAM eklenmesi puanı artırmasa da (`Macro F1: 0.6399` vs `0.6484`), sınıf bazında *Benign Mass*, *Malignant Mass* ve *Benign Calcification* F1 skorlarını yükseltmiş; düşüş yalnızca en az örneğe sahip *Malignant Calcification* sınıfında aşırı öğrenme kaynaklı yaşanmıştır.
- **Hata örüntüsü:** Her 3 model de *Mass* ile *Calcification* ayrımını güçlü şekilde yaparken, karışıklıkların büyük bölümü aynı lezyon türü içindeki *Benign ↔ Malignant* ayrımında toplanmıştır.

---

## Klasör Yapısı

```text
.
├── data_prep.py                 # CSV birleştirme, ROI eşleştirme, hasta bazlı %70/%15/%15 bölme
├── dataset.py                   # PyTorch Dataset, 224x224 RGB ön işleme, yalnızca train augmentation
├── models.py                    # DenseNet121, EfficientNetB0, DenseNet121 + CBAM
├── train.py                     # Eğitim döngüsü, AMP, EarlyStopping, ModelCheckpoint, loglama
├── evaluate.py                  # Test metrikleri, 4x4 Confusion Matrix, grafik ve karşılaştırma tablosu
├── generate_report.py           # Otomatik Word (.docx) proje raporu üretici
├── Proje_Raporu_CBIS_DDSM.docx  # Tüm tablo ve grafikleri içeren proje raporu
├── requirements.txt
├── data/
│   └── splits/                  # train/val/test CSV'leri, sınıf dağılımı ve sınıf ağırlıkları
└── outputs/
    ├── figures/                 # Loss/Accuracy eğrileri, 4x4 Confusion Matrix ve karşılaştırma grafiği
    ├── logs/                    # Epoch bazlı CSV geçmişleri ve eğitim özeti JSON'ları
    └── reports/                 # Sınıf bazlı metrikler ve Bölüm 9 karşılaştırma tabloları
```

---

## Kurulum ve Çalıştırma

### 1. Gereksinimlerin Kurulumu
CUDA destekli PyTorch kurulumu (ör. CUDA 12.4) ve diğer paketler:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Veri Setinin Hazırlanması
Kaggle üzerindeki [`awsaf49/cbis-ddsm-breast-cancer-image-dataset`](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset) veri setini `data/cbis-ddsm/` klasörüne çıkarın ve çalıştırın:
```bash
python data_prep.py --data-dir data/cbis-ddsm --output-dir data/splits
```

### 3. Modellerin Eğitilmesi
```bash
# Tüm modelleri sırayla eğitmek için:
python train.py --model all --epochs 40 --batch-size 16 --lr 0.0001 --patience 10

# Veya tek tek:
python train.py --model densenet121
python train.py --model efficientnet_b0
python train.py --model densenet121_cbam
```

### 4. Test Değerlendirmesi, Grafikler ve Rapor
```bash
python evaluate.py --model all
python generate_report.py
```
