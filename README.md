# Turkish Medical ASR — Whisper Fine-Tuning Pipeline

Turkish medical speech-to-text pipeline built on Whisper, fine-tuned with synthetic dictation
data. Target deployment is offline inference on a Hailo-8 / Hailo-8L AI accelerator.

## Pipeline

```
metinler.txt (tıbbi diktasyon metinleri)
        │
        ▼
scripts/xtts_pc.py            ── XTTS-v2 ile sentetik ses üretimi (4 referans ses,
        │                        5 pitch varyasyonu, 8kHz telefon efekti augmentation)
        ▼
dataset_500/ (audio + manifest.jsonl)
        │
        ▼
notebooks/whisper_finetune_tr_medical_asr.ipynb   ── whisper-base + LoRA fine-tuning,
        │                                             gerçek kayıtlarla baseline karşılaştırma
        ▼
whisper-base-tr-medical/ (fine-tuned model)
```

## İçerik

| Yol | Açıklama |
|---|---|
| `scripts/xtts_pc.py` | Sentetik tıbbi diktasyon ses veri seti üretim scripti (XTTS-v2, PC/GPU) |
| `notebooks/whisper_finetune_tr_medical_asr.ipynb` | Whisper-base LoRA fine-tuning notebook'u (Google Colab) |
| `data/README.md` | Veri seti açıklaması ve Kaggle linki |

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

**1. Sentetik veri üretimi (yerel PC/GPU):**
```bash
cd scripts
python xtts_pc.py
```
Girdi olarak `metinler.txt` (her satır bir dikte cümlesi) ve `referans_sesler/` (4 referans ses
dosyası) klasörünü bekler. Çıktı: `dataset_500/` (ses dosyaları + `manifest.jsonl`).

**2. Fine-tuning (Google Colab):**
`notebooks/whisper_finetune_tr_medical_asr.ipynb` dosyasını Colab'da aç, GPU runtime seç,
hücreleri sırayla çalıştır. Detaylı adımlar notebook içinde.

## Veri Seti

Eğitim verisi olarak kullanılan sentetik ses veri seti Kaggle üzerinde barındırılmaktadır:
**[Kaggle veri seti linkini buraya ekle]**

Detaylar için [`data/README.md`](data/README.md).

## Model

- **Base model:** `openai/whisper-base` (74M parametre)
- **Fine-tuning:** LoRA (`r=32`, `alpha=64`)
- **Hedef donanım:** Hailo-8 / Hailo-8L (ayrı bir adımda ONNX → HEF derlemesi yapılır)

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
