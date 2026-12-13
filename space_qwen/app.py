"""Server Qwen3-VL-2B + adaptor LoRA untuk mengenali isyarat kata BISINDO.

Bisa dijalankan sebagai Hugging Face Space, atau di Google Colab (Server_Qwen_Colab.ipynb) dengan link publik
sementara (BAGIKAN=1).

Alur sama dengan pelatihan (Latih_VLM_Qwen3.ipynb):
frame video -> buang bagian diam -> 8 frame -> potong area wajah + tangan (MediaPipe Pose) -> grid 4x2
-> Qwen3-VL menebak 3 kata teratas (beam search) + peluang tiap jawaban.

Endpoint:
- halaman demo: unggah / rekam video, klik "Kenali"
- API `/kenali` untuk web kamus: masukan daftar gambar (data URL JPEG, urut waktu), keluaran JSON
"""

import base64
import difflib
import os
import re
import threading
import time
import urllib.request

import cv2
import gradio as gr
import mediapipe as mp
import numpy as np
import spaces
import torch
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-VL-2B-Instruct")
ADAPTOR = os.environ.get("ADAPTOR", "adaptor_lora")    # repo model HF atau folder lokal
N_FRAME, KOLOM, SEL = 8, 4, (168, 224)                  # harus sama dengan pelatihan
MAKS_GAMBAR = 32
# Peluang jawaban teratas (0–1). Di bawah BATAS_DITEMUKAN, hasil dinyatakan "entri tidak ditemukan".
BATAS_TINGGI, BATAS_SEDANG, BATAS_DITEMUKAN = 0.80, 0.50, 0.35

KATA = sorted([
    "Halo", "Apa Kabar", "Selamat Pagi", "Selamat Siang", "Selamat Sore", "Selamat Malam", "Terima Kasih",
    "Apa", "Bagaimana", "Berapa", "Dimana", "Kapan", "Kemana", "Siapa",
    "Saya", "Kamu", "Dia", "Kami", "Kita", "Kalian", "Mereka",
    "Makan", "Minum", "Mandi", "Tidur", "Duduk", "Berdiri", "Belajar", "Membaca", "Menulis", "Melihat",
    "Baik", "Senang", "Sedih", "Marah", "Bingung", "Sabar", "Ramah", "Tinggi", "Pendek",
])
PERTANYAAN = (
    "Gambar ini berisi 8 frame berurutan dari satu video (baris atas dari kiri ke kanan, lalu baris bawah dari kiri ke kanan). "
    "Seseorang sedang memperagakan satu isyarat Bahasa Isyarat Indonesia (BISINDO). "
    "Isyarat apa yang diperagakan? Pilih tepat satu dari daftar berikut: " + ", ".join(KATA) + ". "
    "Jawab hanya dengan kata dari daftar, tanpa penjelasan.")

# ---------------- model ----------------
PERANGKAT = "cuda" if torch.cuda.is_available() else "cpu"
if PERANGKAT == "cuda":   # T4 (Colab) belum mendukung bfloat16 secara native -> float16
    DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
else:
    DTYPE = torch.float32
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=DTYPE)
model = PeftModel.from_pretrained(model, ADAPTOR).merge_and_unload()   # LoRA digabung: lebih cepat
model.to(PERANGKAT).eval()
TEKS_PROMPT = processor.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PERTANYAAN}]}],
    tokenize=False, add_generation_prompt=True)

# ---------------- grid (sama dengan notebook pelatihan) ----------------
POSE_MODEL = "pose_landmarker_lite.task"
if not os.path.exists(POSE_MODEL):
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                               "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task", POSE_MODEL)
_lokal = threading.local()


def _pose():
    if not hasattr(_lokal, "p"):
        _lokal.p = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=vision.RunningMode.IMAGE, num_poses=1))
    return _lokal.p


def kotak_tubuh(frame_bgr, aspek):
    """Kotak (x, y, w, h) yang memuat wajah + kedua tangan di semua frame; None bila tubuh tidak terdeteksi."""
    h, w = frame_bgr[0].shape[:2]
    xs, ys = [], []
    for f in frame_bgr:
        r = _pose().detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                    data=np.ascontiguousarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))))
        if r.pose_landmarks:
            for t in r.pose_landmarks[0][:23]:
                if (t.visibility or 0) > 0.5:
                    xs.append(min(max(t.x, 0), 1) * w)
                    ys.append(min(max(t.y, 0), 1) * h)
    if len(xs) < 5:
        return None
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = x0 - 0.15 * bw, x1 + 0.15 * bw
    y0, y1 = y0 - 0.35 * bh, y1 + 0.15 * bh
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if bw / bh < aspek:
        bw = bh * aspek
    else:
        bh = bw / aspek
    bw, bh = min(bw, w), min(bh, h)
    x = int(max(0, min(w - bw, cx - bw / 2)))
    y = int(max(0, min(h - bh, cy - bh / 2)))
    return x, y, int(bw), int(bh)


def kecilkan(f, maks=640):
    if max(f.shape[:2]) > maks:
        s = maks / max(f.shape[:2])
        f = cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return f


def buat_grid(frame):
    """list frame BGR (urut waktu) -> (grid PIL, tubuh_terdeteksi)."""
    frame = [kecilkan(f) for f in frame]
    if len(frame) > 1:   # buang bagian diam di awal/akhir
        kecil = [cv2.cvtColor(cv2.resize(f, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frame]
        beda = np.array([np.abs(k - kecil[0]).mean() for k in kecil])
        aktif = np.where(beda > 0.25 * beda.max())[0] if beda.max() > 0 else np.array([])
        awal, akhir = (aktif[0], aktif[-1]) if len(aktif) else (0, len(frame) - 1)
        tepi = 2 if len(frame) >= 30 else 1
        awal, akhir = max(0, awal - tepi), min(len(frame) - 1, akhir + tepi)
        if akhir - awal + 1 < min(N_FRAME, len(frame)):
            awal, akhir = 0, len(frame) - 1
    else:
        awal = akhir = 0
    pilih = [frame[j] for j in np.linspace(awal, akhir, N_FRAME).round().astype(int)]
    W, H = SEL
    kotak = kotak_tubuh(pilih, W / H)
    if kotak:
        x, y, bw, bh = kotak
        pilih = [f[y:y + bh, x:x + bw] for f in pilih]
    kanvas = np.zeros((2 * H, KOLOM * W, 3), np.uint8)
    for i, f in enumerate(pilih):
        r, c = divmod(i, KOLOM)
        kanvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(kanvas, cv2.COLOR_BGR2RGB)), kotak is not None


# ---------------- tebakan ----------------
_KATA_NORMAL = {k.lower(): k for k in KATA}


def cocokkan(teks):
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", teks.lower())).strip()
    if t in _KATA_NORMAL:
        return _KATA_NORMAL[t]
    dekat = difflib.get_close_matches(t, list(_KATA_NORMAL), n=1, cutoff=0.75)
    return _KATA_NORMAL[dekat[0]] if dekat else None


@spaces.GPU(duration=30)   # dipakai bila Space memakai ZeroGPU; di CPU tidak berpengaruh
@torch.no_grad()
def tebak(grid, n=3):
    """grid PIL -> [(kata, peluang)] urut dari yang paling mungkin, + teks mentah jawaban teratas."""
    inp = processor(text=[TEKS_PROMPT], images=[grid], return_tensors="pt").to(PERANGKAT)
    out = model.generate(**inp, max_new_tokens=8, do_sample=False, num_beams=n, num_return_sequences=n,
                         output_scores=True, return_dict_in_generate=True)
    panjang = inp["input_ids"].shape[1]
    skor = model.compute_transition_scores(out.sequences, out.scores, out.beam_indices, normalize_logits=False)
    peluang = skor.float().sum(dim=1).exp().tolist()       # peluang tiap jawaban lengkap
    teks = processor.batch_decode(out.sequences[:, panjang:], skip_special_tokens=True)
    hasil = {}
    for t, p in zip(teks, peluang):
        k = cocokkan(t)
        if k:
            hasil[k] = hasil.get(k, 0.0) + p
    return sorted(hasil.items(), key=lambda x: -x[1]), teks[0]


def keyakinan(p):
    return "tinggi" if p >= BATAS_TINGGI else "sedang" if p >= BATAS_SEDANG else "rendah"


def kenali_frame(frame):
    t0 = time.time()
    grid, tubuh = buat_grid(frame)
    kandidat, mentah = tebak(grid)
    if not tubuh:
        hasil = "kabur"               # wajah/tangan tidak terdeteksi: isyarat tidak terlihat jelas
    elif not kandidat or kandidat[0][1] < BATAS_DITEMUKAN:
        hasil = "tidak_ditemukan"     # model tidak cukup yakin pada kata mana pun di kamus
    else:
        hasil = "dikenali"
    return grid, {
        "hasil": hasil,
        "kandidat": [{"kata": k, "peluang": round(p, 4), "keyakinan": keyakinan(p)} for k, p in kandidat],
        "tubuh_terdeteksi": tubuh,
        "jawaban_mentah": mentah,
        "detik": round(time.time() - t0, 2),
        "model": f"{MODEL_ID} + LoRA",
        "perangkat": PERANGKAT,
    }


# ---------------- endpoint ----------------
def kenali(gambar: list[str]) -> dict:
    """API untuk web: daftar data URL gambar (1 foto, atau beberapa frame video urut waktu) -> hasil JSON."""
    if not gambar or len(gambar) > MAKS_GAMBAR:
        raise gr.Error(f"Kirim 1–{MAKS_GAMBAR} gambar.")
    frame = []
    for g in gambar:
        try:
            data = base64.b64decode(g.split(",", 1)[-1], validate=True)
        except ValueError:
            data = b""
        f = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if f is None:
            raise gr.Error("Gambar tidak dapat dibaca.")
        frame.append(f)
    _, hasil = kenali_frame(frame)
    return hasil


def kenali_video(path):
    if not path:
        raise gr.Error("Unggah atau rekam video isyarat dulu.")
    cap = cv2.VideoCapture(path)
    frame = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frame.append(kecilkan(f))
    cap.release()
    if not frame:
        raise gr.Error("Video tidak dapat dibaca.")
    grid, hasil = kenali_frame(frame)
    judul = {"dikenali": "Dikenali", "kabur": "Gambar kabur: wajah/tangan tidak terdeteksi",
             "tidak_ditemukan": "Entri tidak ditemukan (model tidak yakin)"}[hasil["hasil"]]
    return grid, {k["kata"]: k["peluang"] for k in hasil["kandidat"]}, f"{judul} · {hasil['detik']} detik"


with gr.Blocks(title="Pengenal Isyarat BISINDO (Qwen3-VL)") as demo:
    gr.Markdown(
        "# Pengenal Isyarat BISINDO\n"
        "Qwen3-VL-2B yang di-*fine-tune* (QLoRA) untuk 40 kata BISINDO. Unggah atau rekam video satu isyarat "
        "(2–4 detik, kepala sampai pinggang terlihat), lalu klik **Kenali**. Hasil berupa saran, bukan terjemahan pasti.")
    with gr.Row():
        video = gr.Video(label="Video isyarat", sources=["upload", "webcam"])
        with gr.Column():
            grid_out = gr.Image(label="Grid 8 frame yang dibaca model")
            label_out = gr.Label(label="3 tebakan teratas", num_top_classes=3)
            info_out = gr.Markdown()
    gr.Button("Kenali", variant="primary").click(kenali_video, video, [grid_out, label_out, info_out],
                                                  api_name="kenali_video")
    gr.api(kenali, api_name="kenali")

demo.queue(default_concurrency_limit=1).launch(share=os.environ.get("BAGIKAN") == "1")
