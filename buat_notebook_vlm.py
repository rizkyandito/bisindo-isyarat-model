"""Membuat notebook Colab Latih_VLM_Qwen3.ipynb (VLM Qwen3-VL untuk mengenali isyarat BISINDO).

    python buat_notebook_vlm.py
"""

import nbformat as nbf

SEL = []


def md(teks):
    SEL.append(nbf.v4.new_markdown_cell(teks.strip()))


def code(teks):
    SEL.append(nbf.v4.new_code_cell(teks.strip()))


md("""
# Vision-Language Model (VLM) untuk Mengenali Isyarat BISINDO — Qwen3-VL

Notebook ini menguji **Vision-Language Model** dari Hugging Face untuk mengenali 40 isyarat kata BISINDO,
lalu membandingkannya dengan model BiGRU buatan sendiri (`Latih_Model_Isyarat.ipynb`).

| Tahap | Isi | Keluaran |
|---|---|---|
| 1. Data | 2.000 video *BISINDO 40 Kata* (Kaggle) → tiap video diringkas jadi **1 gambar grid 8 frame** | `grid_vlm/` |
| 2. Zero-shot | Qwen3-VL **tanpa dilatih**, hanya diberi pertanyaan + daftar 40 kata | akurasi top-1 / top-3 |
| 3. Fine-tuning | **QLoRA**: model dikuantisasi 4-bit, hanya adaptor LoRA kecil di bagian bahasa yang dilatih | adaptor LoRA |
| 4. Evaluasi | data uji yang sama (320 video) untuk zero-shot, LoRA, dan BiGRU | tabel perbandingan |

**Model:** `Qwen/Qwen3-VL-4B-Instruct` (Apache 2.0). Untuk pembanding ganti `MODEL_ID` ke
`Qwen/Qwen3-VL-8B-Instruct` (butuh GPU lebih besar, mis. L4/A100) atau `Qwen/Qwen3-VL-2B-Instruct` (lebih ringan).

**Cara pakai di Colab:** *Runtime → Change runtime type → GPU (T4 cukup, L4/A100 lebih cepat)* → *Runtime → Run all*.
Perkiraan waktu di T4: siapkan data ±5 menit, zero-shot ±15 menit, latih LoRA 2 epoch ±1–1,5 jam.

Split data sama dengan model BiGRU (berdasarkan nomor video): train 001–035, validasi 036–042, uji 043–050.
""")

md("## 0. Persiapan")

code("""
import sys, subprocess
DI_COLAB = "google.colab" in sys.modules
if DI_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "transformers", "peft", "accelerate", "bitsandbytes", "kagglehub"], check=True)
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
MODEL_ID   = os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
UJI_CEPAT  = os.environ.get("VLM_UJI_CEPAT") == "1"   # hanya untuk uji kode (sampel sangat sedikit)

N_FRAME    = 8            # frame per video yang dimasukkan ke grid
KOLOM_GRID = 4            # grid 4 kolom x 2 baris
UKURAN_SEL = (224, 168)   # lebar x tinggi tiap frame (video asli 400x300, rasio 4:3)

PAKAI_4BIT = True         # QLoRA (hanya berlaku bila ada GPU CUDA)
EPOCH      = 2
LR         = 2e-4
LORA_R     = 16
BATCH      = 2
AKUMULASI  = 8            # batch efektif = BATCH x AKUMULASI = 16
BATCH_EVAL = 8

HF_USER      = "ISI_USERNAME_HF"   # isi bila ingin mengunggah adaptor ke Hugging Face
UNGGAH_KE_HF = False

FOLDER_GRID  = Path(os.environ.get("VLM_FOLDER_GRID", "grid_vlm"))
FOLDER_HASIL = Path(os.environ.get("VLM_FOLDER_HASIL", "hasil_vlm"))
FOLDER_HASIL.mkdir(parents=True, exist_ok=True)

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
print(len(DATA), "video,", len(KATA), "kata")
print({s: sum(d["split"] == s for d in DATA) for s in ["train", "validation", "test"]})
""")

code("""
def buat_grid(path_video, n=N_FRAME, kolom=KOLOM_GRID, sel=UKURAN_SEL):
    cap = cv2.VideoCapture(str(path_video))
    frame = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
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
    baris = (n + kolom - 1) // kolom
    kanvas = np.zeros((baris * H, kolom * W, 3), np.uint8)
    for i, j in enumerate(idx):
        r, c = divmod(i, kolom)
        kanvas[r*H:(r+1)*H, c*W:(c+1)*W] = cv2.resize(frame[j], (W, H), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(kanvas, cv2.COLOR_BGR2RGB))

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
print(f"parameter: {sum(p.numel() for p in model.parameters()) / 1e9:.2f} miliar (setelah kuantisasi: hitungan blok 4-bit)")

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
""")

code("""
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

def evaluasi(data, nama):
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

print(f"{'Model':38} {'Top-1':>7} {'Top-3':>7} {'F1 makro':>9}")
print(f"{'Qwen3-VL zero-shot':38} {m_zeroshot['akurasi_top1']:7.2%} {m_zeroshot['akurasi_top3']:7.2%} {m_zeroshot['f1_makro']:9.4f}")
print(f"{'Qwen3-VL + LoRA':38} {m_lora['akurasi_top1']:7.2%} {m_lora['akurasi_top3']:7.2%} {m_lora['f1_makro']:9.4f}")
print(f"{'BiGRU fitur MediaPipe (model sendiri)':38} {BIGRU['akurasi_top1']:7.2%} {'-':>7} {BIGRU['f1_makro']:9.4f}")

METRIK = {
    "model": MODEL_ID, "uji_cepat": UJI_CEPAT,
    "pengaturan": {"n_frame": N_FRAME, "grid": f"{KOLOM_GRID}x{-(-N_FRAME // KOLOM_GRID)}", "ukuran_sel": UKURAN_SEL,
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
print("adaptor LoRA:", FOLDER_HASIL / "adaptor_lora")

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
    shutil.make_archive("hasil_vlm", "zip", FOLDER_HASIL)
    files.download("hasil_vlm.zip")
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

nb = nbf.v4.new_notebook()
nb["cells"] = SEL
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
nbf.write(nb, "Latih_VLM_Qwen3.ipynb")
print("Latih_VLM_Qwen3.ipynb:", len(SEL), "sel")
