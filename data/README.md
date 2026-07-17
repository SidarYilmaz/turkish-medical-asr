# Veri Seti

Bu proje için üretilen sentetik tıbbi diktasyon ses veri seti, dosya boyutu nedeniyle bu
repoda değil Kaggle'da barındırılmaktadır:

**Kaggle:** [https://www.kaggle.com/datasets/sidarylmaz/trke-tbbi-dikte-sentetik-ses-veri-seti]
KVKK sebebi ile verisetinde sadece sentetik sesler mevcuttur. 

## Veri seti hakkında

- **Kaynak:** Türkçe tıbbi diktasyon metinlerinden XTTS-v2 ile üretilmiş sentetik konuşma
- **Format:** `manifest.jsonl` (`audio`, `text`, `ref`, `pitch` alanları) + `.wav` ses dosyaları
- **Augmentation:** 8kHz telefon bant genişliği efekti + 5 farklı pitch varyasyonu
- **Üretim scripti:** [`../scripts/xtts_pc.py`](../scripts/xtts_pc.py)

## Yerel kullanım

Veri setini Kaggle'dan indirdikten sonra bu klasöre (`data/`) çıkarabilir veya
`notebooks/whisper_finetune_tr_medical_asr.ipynb` içindeki yükleme hücresine
doğrudan Colab üzerinden yükleyebilirsin.
