"""Membuat dua notebook Colab untuk VLM Qwen3-VL (pengenalan isyarat BISINDO):

    Latih_VLM_Qwen3.ipynb       latih + evaluasi pada data uji Kaggle (+ uji pengguna di sesi yang sama)
    Uji_Pengguna_VLM.ipynb      muat adaptor hasil latih, lalu uji pada video rekaman sendiri

    python buat_notebook_vlm.py
"""

import nbformat as nbf

SEL = []

# 40 kata dataset (= nama folder Kaggle = isi kamus web), diurutkan seperti sorted() pada notebook latih.
# Urutan ini masuk ke prompt, jadi harus sama persis antara pelatihan dan pengujian.
KATA_40 = sorted([
    "Halo", "Apa Kabar", "Selamat Pagi", "Selamat Siang", "Selamat Sore", "Selamat Malam", "Terima Kasih",
    "Apa", "Bagaimana", "Berapa", "Dimana", "Kapan", "Kemana", "Siapa",
    "Saya", "Kamu", "Dia", "Kami", "Kita", "Kalian", "Mereka",
    "Makan", "Minum", "Mandi", "Tidur", "Duduk", "Berdiri", "Belajar", "Membaca", "Menulis", "Melihat",
    "Baik", "Senang", "Sedih", "Marah", "Bingung", "Sabar", "Ramah", "Tinggi", "Pendek",
])


def md(teks):
    SEL.append(nbf.v4.new_markdown_cell(teks.strip()))


def code(teks):
    SEL.append(nbf.v4.new_code_cell(teks.strip().replace("__KATA_40__", repr(KATA_40))))


# ---------- kode yang dipakai kedua notebook ----------

KODE_GRID = """
import threading, urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

POSE_MODEL = Path(os.environ.get("VLM_POSE_MODEL", "pose_landmarker_lite.task"))
if POTONG_TUBUH and not POSE_MODEL.exists():
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                               "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task", POSE_MODEL)
_lokal = threading.local()   # MediaPipe tidak aman dipakai bersama antar-thread: 1 detektor per thread

def _pose():
    if not hasattr(_lokal, "p"):
        _lokal.p = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.IMAGE, num_poses=1))
    return _lokal.p

TITIK_TUBUH_ATAS = range(0, 23)   # titik wajah, bahu, siku, pergelangan, dan jari pada MediaPipe Pose

def kotak_tubuh(frame_bgr, aspek):
    \"\"\"Kotak (x, y, w, h) yang memuat wajah + kedua tangan di semua frame, dengan rasio = aspek.\"\"\"
    h, w = frame_bgr[0].shape[:2]
    xs, ys = [], []
    for f in frame_bgr:
        rgb = np.ascontiguousarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        r = _pose().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if r.pose_landmarks:
            for i in TITIK_TUBUH_ATAS:
                t = r.pose_landmarks[0][i]
                if (t.visibility or 0) > 0.5:
                    xs.append(min(max(t.x, 0), 1) * w); ys.append(min(max(t.y, 0), 1) * h)
    if len(xs) < 5:
        return None                      # tubuh tidak terdeteksi -> pakai frame penuh
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = x0 - 0.15 * bw, x1 + 0.15 * bw
    y0, y1 = y0 - 0.35 * bh, y1 + 0.15 * bh   # titik wajah berhenti di alis: beri ruang untuk kepala
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if bw / bh < aspek:
        bw = bh * aspek
    else:
        bh = bw / aspek
    bw, bh = min(bw, w), min(bh, h)
    x = int(max(0, min(w - bw, cx - bw / 2))); y = int(max(0, min(h - bh, cy - bh / 2)))
    return x, y, int(bw), int(bh)

def buat_grid(path_video, n=N_FRAME, kolom=KOLOM_GRID, sel=UKURAN_SEL):
    cap = cv2.VideoCapture(str(path_video))
    frame = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if max(f.shape[:2]) > 640:       # video HP (mis. 1080p) diperkecil dulu agar hemat memori
            s = 640 / max(f.shape[:2])
            f = cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
        frame.append(f)
    cap.release()
    if not frame:
        raise ValueError(f"video kosong: {path_video}")
    # buang bagian diam di awal/akhir: cari rentang frame yang berbeda dari posisi awal (tangan sudah bergerak)
    kecil = [cv2.cvtColor(cv2.resize(f, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frame]
    beda = np.array([np.abs(k - kecil[0]).mean() for k in kecil])
    aktif = np.where(beda > 0.25 * beda.max())[0] if beda.max() > 0 else np.array([])
    awal, akhir = (aktif[0], aktif[-1]) if len(aktif) else (0, len(frame) - 1)
    awal, akhir = max(0, awal - 2), min(len(frame) - 1, akhir + 2)
    if akhir - awal + 1 < n:
        awal, akhir = 0, len(frame) - 1
    idx = np.linspace(awal, akhir, n).round().astype(int)
    W, H = sel
    pilih = [frame[j] for j in idx]
    kotak = kotak_tubuh(pilih, W / H) if POTONG_TUBUH else None
    if kotak:
        x, y, bw, bh = kotak
        pilih = [f[y:y + bh, x:x + bw] for f in pilih]
    baris = (n + kolom - 1) // kolom
    kanvas = np.zeros((baris * H, kolom * W, 3), np.uint8)
    for i, f in enumerate(pilih):
        r, c = divmod(i, kolom)
        kanvas[r*H:(r+1)*H, c*W:(c+1)*W] = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(kanvas, cv2.COLOR_BGR2RGB))
"""

KODE_PREDIKSI = """
PERTANYAAN = (
    "Gambar ini berisi 8 frame berurutan dari satu video (baris atas dari kiri ke kanan, lalu baris bawah dari kiri ke kanan). "
    "Seseorang sedang memperagakan satu isyarat Bahasa Isyarat Indonesia (BISINDO). "
    "Isyarat apa yang diperagakan? Pilih tepat satu dari daftar berikut: " + ", ".join(KATA) + ". "
    "Jawab hanya dengan kata dari daftar, tanpa penjelasan.")

def pesan(jawaban=None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PERTANYAAN}]}]
    if jawaban is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": jawaban}]})
    return m

TEKS_PROMPT = processor.apply_chat_template(pesan(), tokenize=False, add_generation_prompt=True)
print(TEKS_PROMPT)

_KATA_NORMAL = {k.lower(): k for k in KATA}

def cocokkan(teks):
    \"\"\"Jawaban bebas VLM -> salah satu dari 40 kata (atau None bila tidak cocok).\"\"\"
    t = re.sub(r"[^a-z ]", " ", teks.lower())
    t = re.sub(r"\\s+", " ", t).strip()
    if t in _KATA_NORMAL:
        return _KATA_NORMAL[t]
    dekat = difflib.get_close_matches(t, list(_KATA_NORMAL), n=1, cutoff=0.75)
    return _KATA_NORMAL[dekat[0]] if dekat else None

@torch.no_grad()
def prediksi(gambar, n_kandidat=3):
    \"\"\"list gambar PIL -> list (teks mentah, [kandidat unik dari 40 kata])\"\"\"
    model.eval()
    processor.tokenizer.padding_side = "left"
    inp = processor(text=[TEKS_PROMPT] * len(gambar), images=gambar, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=8, do_sample=False, num_beams=n_kandidat,
                         num_return_sequences=n_kandidat)
    teks = processor.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
    hasil = []
    for i in range(len(gambar)):
        mentah = teks[i * n_kandidat:(i + 1) * n_kandidat]
        kandidat = []
        for t in mentah:
            k = cocokkan(t)
            if k and k not in kandidat:
                kandidat.append(k)
        hasil.append((mentah[0], kandidat))
    return hasil
"""


MD_UJI_PENGGUNA = """
## Uji pengguna: video rekaman sendiri

Data uji Kaggle diperagakan oleh orang yang sama dengan data latih, dengan kamera dan latar yang sama. Uji ini
melihat apakah model **tetap mengenali isyarat bila diperagakan orang lain dengan kamera dan latar berbeda**,
yaitu kondisi nyata pengguna web.

**Cara merekam**
- Tonton video isyarat di kamus web, lalu peragakan ulang. **Satu video = satu kata** (40 kata tersedia).
- HP diletakkan diam (meja/tripod). Kepala sampai pinggang dan kedua tangan harus terlihat. Cahaya cukup, latar polos.
- Awali dan akhiri dengan tangan diam di bawah. Durasi 2–4 detik. Boleh mendatar atau tegak.

**Penamaan** (label diambil otomatis dari nama file atau nama folder)
- `Makan_1.mp4`, `Terima Kasih_2.mov`, atau taruh di folder bernama kata: `Makan/IMG_1234.MOV`
- Lebih dari satu peserta: tambahkan kode responden, `R01_Makan_1.mp4` atau folder `R01/`. Jangan pakai nama asli.

**Tempat file:** Google Drive `MyDrive/TA_VLM/video_uji_pengguna/`. Bila folder itu kosong, notebook meminta
unggah langsung (boleh beberapa video sekaligus atau satu file `.zip`).
"""

KODE_UJI_MUAT = """
import shutil
EKSTENSI_VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}

def video_di(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EKSTENSI_VIDEO
                  and not p.name.startswith(".") and "__MACOSX" not in p.parts)

if not video_di(FOLDER_VIDEO_SAYA) and DI_COLAB:
    from google.colab import files
    print(f"{FOLDER_VIDEO_SAYA} belum berisi video. Unggah video rekaman (beberapa file sekaligus atau satu .zip):")
    FOLDER_VIDEO_SAYA = Path("video_uji_pengguna"); FOLDER_VIDEO_SAYA.mkdir(exist_ok=True)
    for nama in files.upload():
        if nama.lower().endswith(".zip"):
            shutil.unpack_archive(nama, FOLDER_VIDEO_SAYA); os.remove(nama)
        else:
            shutil.move(nama, FOLDER_VIDEO_SAYA / nama)

def _token(teks):
    \"\"\"Pecah nama file jadi kata; buang angka urut dan kode responden (R01).\"\"\"
    return [t for t in re.split(r"[^A-Za-z0-9]+", teks) if t and not t.isdigit() and not re.fullmatch(r"[Rr]\\d+", t)]

def kata_dari_path(p):
    for teks in [p.stem, p.parent.name]:          # nama file dulu, lalu nama folder
        tok = _token(teks)
        k = cocokkan(" ".join(tok)) if tok else None
        if k:
            return k
    return None

def peserta_dari_path(p):
    for teks in [p.stem, *reversed(p.relative_to(FOLDER_VIDEO_SAYA).parent.parts)]:
        for t in re.split(r"[^A-Za-z0-9]+", teks):
            if re.fullmatch(r"[Rr]\\d+", t):
                return t.upper()
    return "-"

FOLDER_UJI_SAYA = FOLDER_HASIL / "uji_pengguna"
UJI_SAYA = []
for i, v in enumerate(video_di(FOLDER_VIDEO_SAYA)):
    rel = v.relative_to(FOLDER_VIDEO_SAYA)
    UJI_SAYA.append({"file": str(rel), "video": v, "kata": kata_dari_path(v), "peserta": peserta_dari_path(v),
                     "grid": FOLDER_UJI_SAYA / "grid" / (re.sub(r"[^A-Za-z0-9]+", "_", str(rel.with_suffix(""))) + ".jpg")})
assert UJI_SAYA, f"tidak ada video di {FOLDER_VIDEO_SAYA}"

berlabel = [d for d in UJI_SAYA if d["kata"]]
print(f"{len(UJI_SAYA)} video, {len(berlabel)} berlabel, {len({d['kata'] for d in berlabel})} kata berbeda, "
      f"peserta: {sorted({d['peserta'] for d in UJI_SAYA})}")
for d in UJI_SAYA:
    if not d["kata"]:
        print("  tanpa label (tetap ditebak, tidak dihitung akurasinya):", d["file"])
"""

KODE_UJI_JALANKAN = """
BANDING_ZERO_SHOT = True    # juga tebak dengan model asli tanpa adaptor, untuk melihat efek fine-tuning

detik_grid = []
for d in tqdm(UJI_SAYA, desc="grid"):
    t0 = time.time()
    g = buat_grid(d["video"])
    detik_grid.append(time.time() - t0)
    d["grid"].parent.mkdir(parents=True, exist_ok=True)
    g.save(d["grid"], quality=90)

def tebak_semua(data, nama):
    hasil = []
    for i in tqdm(range(0, len(data), BATCH_EVAL), desc=nama):
        hasil += prediksi([Image.open(d["grid"]).convert("RGB") for d in data[i:i + BATCH_EVAL]])
    return hasil

if ADA_CUDA:
    torch.cuda.reset_peak_memory_stats()
for d, (mentah, kandidat) in zip(UJI_SAYA, tebak_semua(UJI_SAYA, "LoRA")):
    d["jawaban_lora"], d["kandidat_lora"] = mentah, kandidat
if BANDING_ZERO_SHOT and hasattr(model, "disable_adapter"):
    with model.disable_adapter():
        for d, (mentah, kandidat) in zip(UJI_SAYA, tebak_semua(UJI_SAYA, "zero-shot")):
            d["jawaban_zero_shot"], d["kandidat_zero_shot"] = mentah, kandidat

# waktu respons seperti di web: 1 video masuk -> grid -> jawaban (tanpa batch)
contoh = UJI_SAYA[0]
t0 = time.time(); prediksi([buat_grid(contoh["video"])]); detik_respons = time.time() - t0
print(f"waktu respons 1 video (buat grid + tebak): {detik_respons:.2f} detik")
"""

KODE_UJI_LAPORAN = """
import pandas as pd
from IPython.display import display

def ringkas(data, kunci):
    data = [d for d in data if d["kata"] and kunci in d]
    if not data:
        return None
    return {"akurasi_top1": round(float(np.mean([bool(d[kunci]) and d[kunci][0] == d["kata"] for d in data])), 4),
            "akurasi_top3": round(float(np.mean([d["kata"] in d[kunci][:3] for d in data])), 4),
            "jumlah_video": len(data)}

M_SAYA = {
    "lora": ringkas(UJI_SAYA, "kandidat_lora"),
    "zero_shot": ringkas(UJI_SAYA, "kandidat_zero_shot"),
    "detik_buat_grid_rata2": round(float(np.mean(detik_grid)), 2),
    "detik_respons_1_video": round(detik_respons, 2),
    "memori_gpu_puncak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if ADA_CUDA else None,
    "jumlah_video": len(UJI_SAYA), "jumlah_berlabel": sum(bool(d["kata"]) for d in UJI_SAYA),
    "peserta": sorted({d["peserta"] for d in UJI_SAYA}),
}

def persen(m, k):
    return f"{m[k]:.2%}" if m else "-"

kaggle = METRIK.get("lora_uji"); kaggle_zs = METRIK.get("zero_shot")
print(f"{'Data uji':42} {'Top-1':>8} {'Top-3':>8} {'video':>6}")
print(f"{'Kaggle (orang & kamera dataset), LoRA':42} {persen(kaggle, 'akurasi_top1'):>8} {persen(kaggle, 'akurasi_top3'):>8} {kaggle['jumlah_uji'] if kaggle else '-':>6}")
print(f"{'Rekaman sendiri, LoRA':42} {persen(M_SAYA['lora'], 'akurasi_top1'):>8} {persen(M_SAYA['lora'], 'akurasi_top3'):>8} {M_SAYA['jumlah_berlabel']:>6}")
if M_SAYA["zero_shot"]:
    print(f"{'Kaggle, zero-shot':42} {persen(kaggle_zs, 'akurasi_top1'):>8} {persen(kaggle_zs, 'akurasi_top3'):>8}")
    print(f"{'Rekaman sendiri, zero-shot':42} {persen(M_SAYA['zero_shot'], 'akurasi_top1'):>8} {persen(M_SAYA['zero_shot'], 'akurasi_top3'):>8}")
print(f"waktu respons 1 video: {M_SAYA['detik_respons_1_video']} detik | memori GPU puncak: {M_SAYA['memori_gpu_puncak_gb']} GB")

TABEL = pd.DataFrame([{
    "peserta": d["peserta"], "file": d["file"], "kata sebenarnya": d["kata"] or "(tanpa label)",
    "tebakan": d["kandidat_lora"][0] if d["kandidat_lora"] else f"(tidak valid: {d['jawaban_lora']!r})",
    "top-3": ", ".join(d["kandidat_lora"]),
    "benar top-1": "" if not d["kata"] else "ya" if d["kandidat_lora"][:1] == [d["kata"]] else "tidak",
    "benar top-3": "" if not d["kata"] else "ya" if d["kata"] in d["kandidat_lora"][:3] else "tidak",
    **({"tebakan zero-shot": ", ".join(d["kandidat_zero_shot"]) or d["jawaban_zero_shot"]} if "kandidat_zero_shot" in d else {}),
} for d in UJI_SAYA])
display(TABEL)

berlabel = [d for d in UJI_SAYA if d["kata"]]
if len({d["peserta"] for d in berlabel}) > 1:
    print("\\nAkurasi per peserta:")
    for r in sorted({d["peserta"] for d in berlabel}):
        print(f"  {r:6} {ringkas([d for d in berlabel if d['peserta'] == r], 'kandidat_lora')}")
from collections import Counter
salah = Counter((d["kata"], d["kandidat_lora"][0] if d["kandidat_lora"] else "(tidak valid)")
                for d in berlabel if d["kandidat_lora"][:1] != [d["kata"]])
if salah:
    print("\\nSalah tebak (sebenarnya -> tebakan):")
    for (a, b), n in salah.most_common():
        print(f"  {a:>15} -> {b}  ({n}x)")

# galeri grid: hijau = benar, merah = salah, abu-abu = tanpa label
tampil = UJI_SAYA[:60]
kol = 3; brs = -(-len(tampil) // kol)
fig = plt.figure(figsize=(15, 3.6 * brs))
for i, d in enumerate(tampil):
    ax = fig.add_subplot(brs, kol, i + 1); ax.imshow(Image.open(d["grid"])); ax.axis("off")
    tebak = d["kandidat_lora"][0] if d["kandidat_lora"] else "?"
    warna = "gray" if not d["kata"] else "green" if tebak == d["kata"] else "red"
    ax.set_title(f"{d['peserta']} | {d['kata'] or '?'} -> {tebak}", color=warna, fontsize=10)
plt.tight_layout(); plt.savefig(FOLDER_UJI_SAYA / "galeri_uji_pengguna.png", dpi=110, bbox_inches="tight"); plt.show()

TABEL.to_csv(FOLDER_UJI_SAYA / "uji_pengguna.csv", index=False)
(FOLDER_UJI_SAYA / "uji_pengguna.json").write_text(json.dumps({
    "model": MODEL_ID, "metrik": M_SAYA,
    "pembanding_kaggle": {"lora": kaggle, "zero_shot": kaggle_zs},
    "video": [{k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()} for d in UJI_SAYA],
}, indent=1, ensure_ascii=False))
print("tersimpan di", FOLDER_UJI_SAYA)

if DI_COLAB:
    from google.colab import files
    arsip = shutil.make_archive(f"uji_pengguna_{TAG}", "zip", FOLDER_UJI_SAYA)
    if PAKAI_DRIVE:
        shutil.copy(arsip, FOLDER_DRIVE)
        print("salinan di Google Drive:", FOLDER_DRIVE / Path(arsip).name)
    files.download(arsip)
"""

MD_UJI_TAFSIR = """
**Membaca hasil.** Akurasi pada rekaman sendiri biasanya lebih rendah dari data uji Kaggle, karena peraga, kamera,
cahaya, dan latarnya berbeda dari data latih (*domain shift*). Selisih ini adalah temuan yang perlu ditulis di Bab 4,
bukan kesalahan. Lihat galeri: bila banyak yang salah pada isyarat yang mirip (mis. Kami/Kita/Kalian) atau bila
tangan terpotong atau gelap, itu bahan pembahasan. Simpan `uji_pengguna.csv` dan `galeri_uji_pengguna.png`
untuk lampiran.
"""


md("""
# Vision-Language Model (VLM) untuk Mengenali Isyarat BISINDO — Qwen3-VL

Notebook ini menguji **Vision-Language Model** dari Hugging Face untuk mengenali 40 isyarat kata BISINDO,
lalu membandingkannya dengan model BiGRU buatan sendiri (`Latih_Model_Isyarat.ipynb`).

| Tahap | Isi | Keluaran |
|---|---|---|
| 1. Data | 2.000 video *BISINDO 40 Kata* (Kaggle) → tiap video diringkas jadi **1 gambar grid 8 frame**, dipotong di area tubuh atas (wajah + tangan) | `grid_vlm/` |
| 2. Zero-shot | Qwen3-VL **tanpa dilatih**, hanya diberi pertanyaan + daftar 40 kata | akurasi top-1 / top-3 |
| 3. Fine-tuning | **QLoRA**: model dikuantisasi 4-bit, hanya adaptor LoRA kecil di bagian bahasa yang dilatih | adaptor LoRA |
| 4. Evaluasi | data uji yang sama (320 video) untuk zero-shot, LoRA, dan BiGRU | tabel perbandingan |
| 5. Berat model | ukuran file, memori GPU, token per gambar, detik per video | bahan diskusi "akurat vs ringan" |
| 6. Uji pengguna | video rekaman sendiri (meniru kamus) ditebak model hasil latih | akurasi kondisi nyata |

**Model:** keluarga Qwen3-VL (Apache 2.0). Pilih lewat `PILIH_MODEL` di sel Konfigurasi:
`"2B"` (ringan, default), `"4B"`, atau `"8B"` (butuh GPU L4/A100). Jalankan notebook sekali untuk 2B dan sekali untuk
4B, lalu bandingkan file `metrik_vlm.json` keduanya.

**Kenapa dipotong di area tubuh atas:** VLM membaca detail isyarat dari bentuk tangan dan ekspresi wajah. Dengan
memotong gambar di sekitar wajah dan tangan (dicari otomatis dengan MediaPipe Pose), bagian penting tampil lebih
besar **tanpa** memperbesar gambar atau model. Detail naik, beban tetap sama.

**Cara pakai di Colab:** *Runtime → Change runtime type → GPU (T4 cukup, L4/A100 lebih cepat)* → *Runtime → Run all*.
Perkiraan waktu di T4 untuk 2B: siapkan data ±10 menit, zero-shot ±10 menit, latih LoRA 2 epoch ±45 menit (4B kira-kira 2×).

Split data sama dengan model BiGRU (berdasarkan nomor video): train 001–035, validasi 036–042, uji 043–050.

**Google Drive:** di awal notebook meminta izin Google Drive. Hasil (adaptor + metrik) disalin ke
`MyDrive/TA_VLM/` agar tidak hilang saat sesi Colab berakhir, dan bisa dipakai lagi oleh `Uji_Pengguna_VLM.ipynb`
untuk menguji video rekaman tanpa melatih ulang.
""")

md("## 0. Persiapan")

code("""
import sys, subprocess
DI_COLAB = "google.colab" in sys.modules
if DI_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "transformers", "peft", "accelerate", "bitsandbytes", "kagglehub", "mediapipe"], check=True)
""")

code("""
import os, re, json, time, random, difflib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
from sklearn.metrics import f1_score, confusion_matrix

# ---------------- Konfigurasi ----------------
PILIH_MODEL = "2B"        # "2B" (ringan), "4B", atau "8B"
MODEL_ID   = os.environ.get("VLM_MODEL") or f"Qwen/Qwen3-VL-{PILIH_MODEL}-Instruct"
UJI_CEPAT  = os.environ.get("VLM_UJI_CEPAT") == "1"   # hanya untuk uji kode (sampel sangat sedikit)

KATA_40    = __KATA_40__
N_FRAME    = 8            # frame per video yang dimasukkan ke grid
KOLOM_GRID = 4            # grid 4 kolom x 2 baris
POTONG_TUBUH = True       # potong di area wajah + tangan (MediaPipe Pose) agar detail isyarat lebih besar
# lebar x tinggi tiap frame: potongan tubuh berbentuk tegak (3:4), frame penuh mendatar (4:3, video asli 400x300).
# Jumlah piksel sama, jadi beban VLM (token gambar) hampir sama.
UKURAN_SEL = (168, 224) if POTONG_TUBUH else (224, 168)

PAKAI_4BIT = True         # QLoRA (hanya berlaku bila ada GPU CUDA)
EPOCH      = 2
LR         = 2e-4
LORA_R     = 16
BATCH      = 2
AKUMULASI  = 8            # batch efektif = BATCH x AKUMULASI = 16
BATCH_EVAL = 8

HF_USER      = "ISI_USERNAME_HF"   # isi bila ingin mengunggah adaptor ke Hugging Face
UNGGAH_KE_HF = False
SIMPAN_KE_DRIVE = True    # salin hasil ke Google Drive (MyDrive/TA_VLM) + ambil video uji pengguna dari sana

VARIAN_GRID  = "potong" if POTONG_TUBUH else "penuh"
TAG          = f"{MODEL_ID.split('/')[-1]}_{VARIAN_GRID}"
FOLDER_GRID  = Path(os.environ.get("VLM_FOLDER_GRID", "grid_vlm")) / VARIAN_GRID
FOLDER_HASIL = Path(os.environ.get("VLM_FOLDER_HASIL", "hasil_vlm")) / TAG
FOLDER_HASIL.mkdir(parents=True, exist_ok=True)

PAKAI_DRIVE  = DI_COLAB and SIMPAN_KE_DRIVE
FOLDER_DRIVE = Path("/content/drive/MyDrive/TA_VLM")
if PAKAI_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    (FOLDER_DRIVE / "video_uji_pengguna").mkdir(parents=True, exist_ok=True)   # tempat video rekaman
FOLDER_VIDEO_SAYA = Path(os.environ.get("VLM_VIDEO_SAYA")
                         or (FOLDER_DRIVE / "video_uji_pengguna" if PAKAI_DRIVE else "video_uji_pengguna"))

ADA_CUDA = torch.cuda.is_available()
if ADA_CUDA:
    DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
else:
    DTYPE = torch.float32
random.seed(42); torch.manual_seed(42)
print("model:", MODEL_ID, "| GPU:", torch.cuda.get_device_name(0) if ADA_CUDA else "tidak ada (CPU)", "| dtype:", DTYPE)
""")

md("""
## 1. Data: video → grid 8 frame

VLM menerima gambar. Bagian diam di awal dan akhir video dibuang (dideteksi dari perbedaan frame terhadap posisi
awal), lalu diambil 8 frame dengan jarak sama dari bagian yang bergerak dan disusun
menjadi satu gambar grid (baris atas kiri→kanan, lalu baris bawah). Cara ini sama dengan gambar referensi pada
RAG multimodal di aplikasi web, dan jauh lebih hemat token daripada mengirim 8 gambar terpisah.
""")

code("""
if os.environ.get("VLM_VIDEO_DIR"):
    VIDEO_DIR = Path(os.environ["VLM_VIDEO_DIR"])
else:
    import kagglehub
    VIDEO_DIR = Path(kagglehub.dataset_download("anggiyohanespardede/bisindo-40-kata-mp4")) / "raw_video"

def split_dari_nomor(n):
    return "train" if n <= 35 else "validation" if n <= 42 else "test"

DATA = []
for folder in sorted(p for p in VIDEO_DIR.iterdir() if p.is_dir()):
    for v in sorted(folder.glob("*.mp4")):
        nomor = int(re.search(r"_(\\d+)\\.mp4$", v.name).group(1))
        DATA.append({"video": v, "kata": folder.name, "nomor": nomor, "split": split_dari_nomor(nomor),
                     "grid": FOLDER_GRID / folder.name / f"{nomor:03d}.jpg"})
KATA = sorted({d["kata"] for d in DATA})
assert KATA == KATA_40, "daftar kata berubah: samakan KATA_40 di buat_notebook_vlm.py"
print(len(DATA), "video,", len(KATA), "kata")
print({s: sum(d["split"] == s for d in DATA) for s in ["train", "validation", "test"]})
""")

code(KODE_GRID)

code("""
def siapkan(d):
    if not d["grid"].exists():
        d["grid"].parent.mkdir(parents=True, exist_ok=True)
        buat_grid(d["video"]).save(d["grid"], quality=90)

with ThreadPoolExecutor(8) as ex:
    list(tqdm(ex.map(siapkan, DATA), total=len(DATA), desc="grid"))

TRAIN = [d for d in DATA if d["split"] == "train"]
VAL   = [d for d in DATA if d["split"] == "validation"]
TEST  = [d for d in DATA if d["split"] == "test"]
if UJI_CEPAT:
    TRAIN, VAL, TEST = random.sample(TRAIN, 16), VAL[:4], random.sample(TEST, 8)

contoh = random.Random(1).choice(TEST)
plt.figure(figsize=(12, 4)); plt.imshow(Image.open(contoh["grid"])); plt.axis("off")
plt.title(f"Contoh grid: {contoh['kata']} (video {contoh['nomor']:03d})"); plt.show()
""")

md("""
## 2. Model dan prompt

Pertanyaan menyertakan daftar 40 kata supaya jawaban VLM bisa dicocokkan. Untuk **top-3**, model menghasilkan
3 jawaban terbaik dengan *beam search*.
""")

code("""
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

processor = AutoProcessor.from_pretrained(MODEL_ID)
kwargs = {"dtype": DTYPE}
if ADA_CUDA:
    kwargs["device_map"] = "auto"
    if PAKAI_4BIT:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=DTYPE, llm_int8_skip_modules=["visual", "lm_head"])
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)

def ukuran_file_gb(repo):
    \"\"\"Ukuran bobot asli model di Hugging Face (file .safetensors).\"\"\"
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, files_metadata=True)
        return round(sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors")) / 1e9, 2)
    except Exception:
        return None

BERAT = {
    "parameter_miliar": round(sum(p.numel() for p in model.parameters()) / 1e9 * (2 if kwargs.get("quantization_config") else 1), 2),
    "ukuran_file_asli_gb": ukuran_file_gb(MODEL_ID),
    "memori_model_dimuat_gb": round(model.get_memory_footprint() / 1e9, 2),
}
print(BERAT, "(parameter 4-bit dihitung 2 per byte)" if kwargs.get("quantization_config") else "")
""")

code(KODE_PREDIKSI)

code("""
_cek = processor(text=[TEKS_PROMPT], images=[Image.open(DATA[0]["grid"]).convert("RGB")], return_tensors="pt")
_merge = getattr(processor.image_processor, "merge_size", 2)
BERAT["token_per_gambar"] = int(_cek["image_grid_thw"].prod().item() // (_merge ** 2)) if "image_grid_thw" in _cek else None
BERAT["token_per_permintaan"] = int(_cek["input_ids"].shape[1])
print("token gambar:", BERAT["token_per_gambar"], "| token total per permintaan:", BERAT["token_per_permintaan"])

def evaluasi(data, nama):
    if ADA_CUDA:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    baris = []
    for i in tqdm(range(0, len(data), BATCH_EVAL), desc=nama):
        bagian = data[i:i + BATCH_EVAL]
        for d, (mentah, kandidat) in zip(bagian, prediksi([Image.open(d["grid"]).convert("RGB") for d in bagian])):
            baris.append({"kata": d["kata"], "nomor": d["nomor"], "jawaban_mentah": mentah, "kandidat": kandidat})
    benar = [b["kata"] for b in baris]
    top1 = [b["kandidat"][0] if b["kandidat"] else "(tidak valid)" for b in baris]
    m = {
        "akurasi_top1": round(float(np.mean([a == b for a, b in zip(benar, top1)])), 4),
        "akurasi_top3": round(float(np.mean([b["kata"] in b["kandidat"][:3] for b in baris])), 4),
        "f1_makro": round(float(f1_score(benar, top1, labels=KATA, average="macro", zero_division=0)), 4),
        "jawaban_tidak_valid": round(float(np.mean([t == "(tidak valid)" for t in top1])), 4),
        "jumlah_uji": len(baris),
        "detik_per_video": round((time.time() - t0) / max(len(baris), 1), 2),
        "memori_gpu_puncak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if ADA_CUDA else None,
    }
    print(nama, m)
    return m, baris
""")

md("""
## 3. Zero-shot (tanpa pelatihan)

VLM umum belum pernah diajari BISINDO, jadi akurasi zero-shot diperkirakan rendah. Hasil ini menjadi *baseline*
untuk menunjukkan seberapa besar pengaruh fine-tuning.
""")

code("""
m_zeroshot, baris_zeroshot = evaluasi(TEST, "zero-shot")
for b in baris_zeroshot[:8]:
    print(f"{b['kata']:>15} -> {b['jawaban_mentah']!r:25} kandidat={b['kandidat']}")
""")

md("""
## 4. Fine-tuning QLoRA

Bobot asli model dibekukan (dan dikuantisasi 4-bit di GPU). Yang dilatih hanya adaptor LoRA pada lapisan atensi
dan MLP bagian **bahasa**; *vision encoder* tidak diubah. *Loss* hanya dihitung pada jawaban (nama isyarat).
""")

code("""
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments

if ADA_CUDA and PAKAI_4BIT:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
lora = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=r".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
model = get_peft_model(model, lora)
model.print_trainable_parameters()

PENANDA_ASISTEN = processor.tokenizer.encode("<|im_start|>assistant\\n", add_special_tokens=False)

def posisi_jawaban(ids):
    n = len(PENANDA_ASISTEN)
    for i in range(len(ids) - n, -1, -1):
        if ids[i:i + n] == PENANDA_ASISTEN:
            return i + n
    raise ValueError("penanda asisten tidak ditemukan")

def kolasi(contoh):
    processor.tokenizer.padding_side = "right"
    teks = [processor.apply_chat_template(pesan(d["kata"]), tokenize=False) for d in contoh]
    gambar = [Image.open(d["grid"]).convert("RGB") for d in contoh]
    b = processor(text=teks, images=gambar, padding=True, return_tensors="pt")
    label = b["input_ids"].clone()
    label[b["attention_mask"] == 0] = -100
    for i, ids in enumerate(b["input_ids"].tolist()):
        label[i, :posisi_jawaban(ids)] = -100     # loss hanya pada jawaban
    b["labels"] = label
    return b

# cek: bagian yang dihitung loss-nya harus berupa nama isyarat saja
cek = kolasi(TRAIN[:1])
print("target loss:", repr(processor.tokenizer.decode(cek["input_ids"][0][cek["labels"][0] != -100])))
""")

code("""
args = TrainingArguments(
    output_dir="ckpt_vlm", per_device_train_batch_size=BATCH, gradient_accumulation_steps=AKUMULASI,
    num_train_epochs=EPOCH, max_steps=4 if UJI_CEPAT else -1, learning_rate=LR,
    lr_scheduler_type="cosine", warmup_steps=0 if UJI_CEPAT else 10, logging_steps=1 if UJI_CEPAT else 10,
    save_strategy="no", report_to="none", remove_unused_columns=False,
    bf16=ADA_CUDA and DTYPE == torch.bfloat16, fp16=ADA_CUDA and DTYPE == torch.float16,
    gradient_checkpointing=ADA_CUDA, gradient_checkpointing_kwargs={"use_reentrant": False},
    dataloader_num_workers=0,
)
trainer = Trainer(model=model, args=args, train_dataset=TRAIN, data_collator=kolasi)
t0 = time.time()
trainer.train()
menit_latih = round((time.time() - t0) / 60, 1)
print("lama pelatihan:", menit_latih, "menit")

log = [x for x in trainer.state.log_history if "loss" in x]
plt.figure(figsize=(6, 3)); plt.plot([x["step"] for x in log], [x["loss"] for x in log], marker="o")
plt.xlabel("step"); plt.ylabel("loss"); plt.title("Kurva loss fine-tuning QLoRA"); plt.grid(alpha=.3)
plt.savefig(FOLDER_HASIL / "kurva_loss_vlm.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("## 5. Evaluasi setelah fine-tuning dan perbandingan")

code("""
m_val, _ = evaluasi(VAL, "LoRA (validasi)")
m_lora, baris_lora = evaluasi(TEST, "LoRA (uji)")

cm = confusion_matrix([b["kata"] for b in baris_lora],
                      [b["kandidat"][0] if b["kandidat"] else "(tidak valid)" for b in baris_lora], labels=KATA)
plt.figure(figsize=(11, 9)); plt.imshow(cm, cmap="Blues")
plt.xticks(range(len(KATA)), KATA, rotation=90, fontsize=7); plt.yticks(range(len(KATA)), KATA, fontsize=7)
plt.xlabel("prediksi"); plt.ylabel("sebenarnya"); plt.title("Confusion matrix Qwen3-VL + LoRA (data uji)")
plt.colorbar(); plt.savefig(FOLDER_HASIL / "confusion_vlm.png", dpi=150, bbox_inches="tight"); plt.show()

salah = [b for b in baris_lora if not b["kandidat"] or b["kandidat"][0] != b["kata"]]
print(len(salah), "salah tebak; contoh:")
for b in salah[:10]:
    print(f"  {b['kata']:>15} -> {b['kandidat']}")
""")

code("""
BIGRU = {"akurasi_top1": 0.9844, "f1_makro": 0.9845}   # dari Latih_Model_Isyarat.ipynb (hasil_model/metrik.json)
for p in [Path("hasil_model/metrik.json"), Path("../model-isyarat/hasil_model/metrik.json")]:
    if p.exists():
        k = json.loads(p.read_text())["kata"]["dengan_wajah"]
        BIGRU = {"akurasi_top1": k["akurasi"], "f1_makro": k["f1_makro"]}
        break

nama = MODEL_ID.split("/")[-1]
print(f"{'Model':38} {'Top-1':>7} {'Top-3':>7} {'F1 makro':>9} {'detik/video':>12}")
print(f"{nama + ' zero-shot':38} {m_zeroshot['akurasi_top1']:7.2%} {m_zeroshot['akurasi_top3']:7.2%} {m_zeroshot['f1_makro']:9.4f} {m_zeroshot['detik_per_video']:12}")
print(f"{nama + ' + LoRA':38} {m_lora['akurasi_top1']:7.2%} {m_lora['akurasi_top3']:7.2%} {m_lora['f1_makro']:9.4f} {m_lora['detik_per_video']:12}")
print(f"{'BiGRU fitur MediaPipe (model sendiri)':38} {BIGRU['akurasi_top1']:7.2%} {'-':>7} {BIGRU['f1_makro']:9.4f} {'real-time':>12}")

BERAT["memori_gpu_puncak_gb"] = m_lora["memori_gpu_puncak_gb"]
BERAT["detik_per_video"] = m_lora["detik_per_video"]
print("\\nBerat model:")
for k, v in BERAT.items():
    print(f"  {k:24} {v}")
print("  pembanding BiGRU         file 2,2 MB, jalan di browser (tanpa server)")

METRIK = {
    "model": MODEL_ID, "uji_cepat": UJI_CEPAT, "berat": BERAT,
    "pengaturan": {"n_frame": N_FRAME, "grid": f"{KOLOM_GRID}x{-(-N_FRAME // KOLOM_GRID)}", "ukuran_sel": UKURAN_SEL,
                   "potong_tubuh": POTONG_TUBUH,
                   "kuantisasi_4bit": ADA_CUDA and PAKAI_4BIT, "epoch": EPOCH, "lr": LR, "lora_r": LORA_R,
                   "batch_efektif": BATCH * AKUMULASI, "jumlah_latih": len(TRAIN), "menit_latih": menit_latih,
                   "gpu": torch.cuda.get_device_name(0) if ADA_CUDA else "cpu"},
    "zero_shot": m_zeroshot, "lora_validasi": m_val, "lora_uji": m_lora, "bigru_pembanding": BIGRU,
}
(FOLDER_HASIL / "metrik_vlm.json").write_text(json.dumps(METRIK, indent=2, ensure_ascii=False))
(FOLDER_HASIL / "prediksi_uji.json").write_text(json.dumps(
    {"zero_shot": baris_zeroshot, "lora": baris_lora}, indent=1, ensure_ascii=False))
print("tersimpan:", FOLDER_HASIL / "metrik_vlm.json")
""")

md("## 6. Simpan adaptor dan coba satu video")

code("""
model.save_pretrained(FOLDER_HASIL / "adaptor_lora")
processor.save_pretrained(FOLDER_HASIL / "adaptor_lora")
mb = sum(f.stat().st_size for f in (FOLDER_HASIL / "adaptor_lora").glob("adapter_model*")) / 1e6
METRIK["berat"]["ukuran_adaptor_lora_mb"] = round(mb, 1)
(FOLDER_HASIL / "metrik_vlm.json").write_text(json.dumps(METRIK, indent=2, ensure_ascii=False))
print(f"adaptor LoRA: {FOLDER_HASIL / 'adaptor_lora'} ({mb:.1f} MB)")

if UNGGAH_KE_HF:
    from huggingface_hub import login, HfApi
    login()
    repo = f"{HF_USER}/bisindo-vlm-{MODEL_ID.split('/')[-1].lower()}-lora"
    HfApi().create_repo(repo, exist_ok=True)
    HfApi().upload_folder(folder_path=FOLDER_HASIL, repo_id=repo, commit_message="Adaptor LoRA + metrik")
    print("Terunggah: https://huggingface.co/" + repo)

if DI_COLAB:
    import shutil
    from google.colab import files
    arsip = shutil.make_archive(f"hasil_vlm_{TAG}", "zip", FOLDER_HASIL)
    if PAKAI_DRIVE:
        shutil.copy(arsip, FOLDER_DRIVE)
        print("salinan di Google Drive:", FOLDER_DRIVE / Path(arsip).name)
    files.download(arsip)
""")

code("""
def tebak_video(path_video):
    grid = buat_grid(path_video)
    mentah, kandidat = prediksi([grid])[0]
    plt.figure(figsize=(12, 4)); plt.imshow(grid); plt.axis("off")
    plt.title(f"Tebakan VLM: {', '.join(kandidat) or mentah}"); plt.show()
    return kandidat

d = random.Random(7).choice(TEST)
print("sebenarnya:", d["kata"], "| tebakan:", tebak_video(d["video"]))
""")

md("## 7. " + MD_UJI_PENGGUNA.strip().removeprefix("## ") + '''

Bagian ini memakai model yang baru dilatih di atas. Bila video belum siap, lewati saja: nanti uji dengan
`Uji_Pengguna_VLM.ipynb`, yang memuat adaptor dari Google Drive tanpa melatih ulang.''')
code(KODE_UJI_MUAT)
code(KODE_UJI_JALANKAN)
code(KODE_UJI_LAPORAN)
md(MD_UJI_TAFSIR)

def tulis(nama):
    nb = nbf.v4.new_notebook()
    nb["cells"] = SEL
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                      "language_info": {"name": "python"}, "accelerator": "GPU",
                      "colab": {"provenance": [], "gpuType": "T4"}}
    nbf.write(nb, nama)
    print(f"{nama}: {len(SEL)} sel")


tulis("Latih_VLM_Qwen3.ipynb")

# =====================================================================
# Notebook 2: Uji_Pengguna_VLM.ipynb (tanpa melatih ulang)
# =====================================================================
SEL = []

md("""
# Uji Pengguna VLM Qwen3-VL: Video Rekaman Sendiri

Notebook ini memuat model hasil `Latih_VLM_Qwen3.ipynb` (Qwen3-VL + adaptor LoRA) **tanpa melatih ulang**, lalu
menebak isyarat pada video yang direkam sendiri dengan meniru video di kamus web.

**Yang dibutuhkan**
1. File hasil latih `hasil_vlm_Qwen3-VL-2B-Instruct_potong.zip` (atau 4B). Notebook latih otomatis menyalinnya ke
   Google Drive `MyDrive/TA_VLM/`. Bila tidak ada di sana, notebook meminta unggah.
2. Video rekaman di Google Drive `MyDrive/TA_VLM/video_uji_pengguna/` (atau diunggah saat diminta).

**Cara pakai:** *Runtime → Change runtime type → GPU (T4)* → atur `PILIH_MODEL` → *Runtime → Run all*.
Uji 40 video dengan 2B di T4 sekitar 3–5 menit, ditambah ±3 menit memuat model.

**Hasil:** tabel tebakan per video, akurasi top-1/top-3 dibanding data uji Kaggle, waktu respons, dan galeri grid.
Semuanya diunduh sebagai `uji_pengguna_*.zip` dan disalin ke Google Drive.
""")

code("""
import sys, subprocess
DI_COLAB = "google.colab" in sys.modules
if DI_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "transformers", "peft", "accelerate", "bitsandbytes", "mediapipe"], check=True)
""")

code("""
import os, re, json, time, random, difflib, shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm

# ---------------- Konfigurasi ----------------
PILIH_MODEL = "2B"        # model yang diuji: "2B" atau "4B" (harus sudah dilatih)
PAKAI_DRIVE = DI_COLAB    # ambil hasil latih dan video dari Google Drive
BATCH_EVAL  = 8

FOLDER_DRIVE = Path("/content/drive/MyDrive/TA_VLM")
if PAKAI_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    (FOLDER_DRIVE / "video_uji_pengguna").mkdir(parents=True, exist_ok=True)   # tempat video rekaman
SUMBER_HASIL = Path(os.environ.get("VLM_SUMBER_HASIL")
                    or FOLDER_DRIVE / f"hasil_vlm_Qwen3-VL-{PILIH_MODEL}-Instruct_potong.zip")
FOLDER_VIDEO_SAYA = Path(os.environ.get("VLM_VIDEO_SAYA")
                         or (FOLDER_DRIVE / "video_uji_pengguna" if PAKAI_DRIVE else "video_uji_pengguna"))

if not SUMBER_HASIL.exists() and DI_COLAB:
    from google.colab import files
    print(f"{SUMBER_HASIL} tidak ditemukan. Unggah file hasil_vlm_*.zip dari notebook latih:")
    SUMBER_HASIL = Path(next(iter(files.upload())))
if SUMBER_HASIL.is_file():                     # file .zip -> ekstrak
    FOLDER_HASIL = Path("hasil_latih") / SUMBER_HASIL.stem
    shutil.unpack_archive(SUMBER_HASIL, FOLDER_HASIL)
else:                                          # sudah berupa folder
    FOLDER_HASIL = SUMBER_HASIL

# pengaturan grid dan model diambil dari hasil latih agar sama persis dengan saat pelatihan
METRIK = json.loads((FOLDER_HASIL / "metrik_vlm.json").read_text())
ATUR = METRIK["pengaturan"]
MODEL_ID     = METRIK["model"]
N_FRAME      = ATUR["n_frame"]
KOLOM_GRID   = int(ATUR["grid"].split("x")[0])
UKURAN_SEL   = tuple(ATUR["ukuran_sel"])
POTONG_TUBUH = ATUR["potong_tubuh"]
PAKAI_4BIT   = ATUR["kuantisasi_4bit"]
TAG          = f"{MODEL_ID.split('/')[-1]}_{'potong' if POTONG_TUBUH else 'penuh'}"
KATA         = __KATA_40__

ADA_CUDA = torch.cuda.is_available()
if ADA_CUDA:
    DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
else:
    DTYPE = torch.float32
print("model:", MODEL_ID, "| GPU:", torch.cuda.get_device_name(0) if ADA_CUDA else "tidak ada (CPU)")
print("akurasi pada data uji Kaggle saat dilatih:", METRIK.get("lora_uji", {}).get("akurasi_top1"))
""")

md("## 1. Muat model + adaptor LoRA")

code("""
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID)
kwargs = {"dtype": DTYPE}
if ADA_CUDA:
    kwargs["device_map"] = "auto"
    if PAKAI_4BIT:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=DTYPE, llm_int8_skip_modules=["visual", "lm_head"])
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)
model = PeftModel.from_pretrained(model, FOLDER_HASIL / "adaptor_lora")
model.eval()
print("memori model:", round(model.get_memory_footprint() / 1e9, 2), "GB")
""")

code(KODE_GRID)
code(KODE_PREDIKSI)

md(MD_UJI_PENGGUNA.replace("## Uji pengguna:", "## 2. Video uji pengguna:"))
code(KODE_UJI_MUAT)
md("## 3. Tebak semua video")
code(KODE_UJI_JALANKAN)
md("## 4. Hasil")
code(KODE_UJI_LAPORAN)
md(MD_UJI_TAFSIR)

tulis("Uji_Pengguna_VLM.ipynb")
