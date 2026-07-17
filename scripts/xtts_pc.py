"""
XTTS-v2 ile Sentetik Tibbi Ses Uretimi (PC / RTX 3050)
--------------------------------------------------------
Kullanim:
    (xtts) ortami aktifken:
    python xtts_pc.py

Klasor yapisi (bu script ile ayni klasorde olmali):
    metinler.txt        <- 500 satir, her satir bir dikte metni
    referans_sesler/    <- 4 ses dosyan (wav/mp3), klonlama icin

Cikti:
    dataset_500/temiz/       <- XTTS ham cikti (16kHz)
    dataset_500/bozuk/       <- 8kHz telefon efektli + pitch varyasyonlu (fine-tuning icin bu kullanilir)
    dataset_500/manifest.jsonl

Not: Script yarida kesilirse (PC kapanir, Ctrl+C vb.) tekrar calistirinca
kaldigi yerden devam eder - onceden uretilmis sesleri tekrar uretmez.
"""

import os
import json
import random
import glob
import time

import torch
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, lfilter

# ------------------------------------------------------------
# 0) Yeni torch surumlerinde XTTS yuklerken weights_only hatasini onle
# ------------------------------------------------------------
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig

torch.serialization.add_safe_globals(
    [XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs]
)
_orig_load = torch.load


def _patched_load(*a, **k):
    k["weights_only"] = False
    return _orig_load(*a, **k)


torch.load = _patched_load

from TTS.api import TTS  # noqa: E402  (patch'ten sonra import edilmeli)

# ------------------------------------------------------------
# 1) Ayarlar
# ------------------------------------------------------------
METIN_DOSYASI = "metinler.txt"
REFERANS_KLASOR = "referans_sesler"
CIKTI_KLASOR = "dataset_500"  # yeni, bos klasor: eski 210'luk uretimle karismaz

os.environ["COQUI_TOS_AGREED"] = "1"

# ------------------------------------------------------------
# 2) Metinleri yukle
# ------------------------------------------------------------
with open(METIN_DOSYASI, encoding="utf-8") as f:
    metinler = [s.strip() for s in f if s.strip()]
print(f"{len(metinler)} metin yuklendi.")

# ------------------------------------------------------------
# 3) Referans sesleri hazirla (16kHz mono, normalize)
# ------------------------------------------------------------
referanslar = glob.glob(os.path.join(REFERANS_KLASOR, "*"))
ref_clean_dir = os.path.join(CIKTI_KLASOR, "ref_clean")
os.makedirs(ref_clean_dir, exist_ok=True)

temiz_referanslar = []
for r in referanslar:
    try:
        y, _ = librosa.load(r, sr=16000, mono=True)
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y)) * 0.95
        out = os.path.join(ref_clean_dir, os.path.splitext(os.path.basename(r))[0] + ".wav")
        sf.write(out, y, 16000)
        temiz_referanslar.append(out)
    except Exception as e:
        print("Atlandi:", r, e)
print(f"{len(temiz_referanslar)} referans hazir.")

# ------------------------------------------------------------
# 4) XTTS-v2 modelini yukle
# ------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {device}")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

# ------------------------------------------------------------
# 5) Augmentation (8kHz telefon efekti + pitch varyasyonu)
# ------------------------------------------------------------
# 0 = degisiklik yok (orijinal), + = incelt, - = kalinlastir.
PITCH_VARYASYONLARI = [0, 3, -3, 5, -5]


def bandpass(y, sr, low=300, high=3400):
    nyq = sr / 2
    b, a = butter(4, [low / nyq, min(high / nyq, 0.99)], btype="band")
    return lfilter(b, a, y)


def telefon_efekti(y, sr):
    y = bandpass(y, sr)
    snr = random.uniform(15, 30)
    sg = np.mean(y ** 2)
    gg = sg / (10 ** (snr / 10)) if sg > 0 else 0
    y = y + np.random.normal(0, np.sqrt(gg) if gg > 0 else 0, len(y))
    if random.random() < 0.3:
        y = np.clip(y, -0.8, 0.8)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y)) * 0.9
    return y


def gercekci_boz(temiz_path, out_path, pitch_yaritonu=0, hedef_sr=8000):
    y, _ = librosa.load(temiz_path, sr=16000, mono=True)
    if pitch_yaritonu != 0:
        y = librosa.effects.pitch_shift(y, sr=16000, n_steps=pitch_yaritonu)
    y = telefon_efekti(y, 16000)
    y8 = librosa.resample(y, orig_sr=16000, target_sr=hedef_sr)
    sf.write(out_path, y8, hedef_sr)


# ------------------------------------------------------------
# 6) Uretim dongusu (500 metin icin: kaldigi yerden devam edebilir)
# ------------------------------------------------------------
out_temiz = os.path.join(CIKTI_KLASOR, "temiz")
out_bozuk = os.path.join(CIKTI_KLASOR, "bozuk")
os.makedirs(out_temiz, exist_ok=True)
os.makedirs(out_bozuk, exist_ok=True)

manifest_path = os.path.join(CIKTI_KLASOR, "manifest.jsonl")

# Ses havuzu: SADECE senin 4 referansin, XTTS'in hazir sesleri YOK.
# 4 referans x 5 pitch varyasyonu = 20 farkli "ses karakteri" kombinasyonu.
kombinasyonlar = [(r, p) for r in temiz_referanslar for p in PITCH_VARYASYONLARI]
print(f"\nToplam kombinasyon: {len(kombinasyonlar)} "
      f"({len(temiz_referanslar)} referans x {len(PITCH_VARYASYONLARI)} pitch varyasyonu)")

# Daha once uretilmis olanlari atla (script yarida kesilip tekrar
# calistirilirsa bastan baslamasin).
manifest = []
tamamlanan_indeksler = set()
if os.path.exists(manifest_path):
    with open(manifest_path, encoding="utf-8") as f:
        for satir in f:
            try:
                kayit = json.loads(satir)
                manifest.append(kayit)
                idx = int(os.path.splitext(os.path.basename(kayit["audio"]))[0].split("_")[1])
                tamamlanan_indeksler.add(idx)
            except Exception:
                continue
    if tamamlanan_indeksler:
        print(f"Onceki calismadan {len(tamamlanan_indeksler)} ses zaten var, atlanacak.")

baslangic = time.time()
for i, metin in enumerate(metinler):
    if i in tamamlanan_indeksler:
        continue
    try:
        ref, pitch = kombinasyonlar[i % len(kombinasyonlar)]  # dengeli dagit
        tpath = os.path.join(out_temiz, f"syn_{i:04d}.wav")
        bpath = os.path.join(out_bozuk, f"syn_{i:04d}.wav")

        tts.tts_to_file(text=metin, speaker_wav=ref, language="tr", file_path=tpath)
        gercekci_boz(tpath, bpath, pitch_yaritonu=pitch)

        kayit = {
            "audio": bpath,
            "text": metin,
            "ref": os.path.basename(ref),
            "pitch": pitch,
        }
        manifest.append(kayit)

        # her uretimden sonra manifest'e ekle (kesinti olursa veri kaybolmasin)
        with open(manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(kayit, ensure_ascii=False) + "\n")

        if (i + 1) % 10 == 0:
            gecen = time.time() - baslangic
            print(f"{i + 1}/{len(metinler)} tamamlandi ({gecen:.0f} sn)")
    except Exception as e:
        print(f"{i} atlandi:", e)

print(f"\nToplam {len(manifest)} ses+metin cifti uretildi.")
print(f"Cikti klasoru: {os.path.abspath(CIKTI_KLASOR)}")
