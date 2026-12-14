# Model AI Penerjemah Isyarat BISINDO (bermakna sesuai konteks)

Folder ini berisi semua yang dibutuhkan untuk membuat model sendiri: menyiapkan data → mengunggah ke
Hugging Face → melatih di Google Colab → model dipakai di web (halaman **Terjemahkan** di `kamus-web`).

```
video/foto ─► MediaPipe (titik tangan, tubuh, 52 ekspresi wajah) ─┬► model KATA  (BiGRU)  ─► isyarat + 2 alternatif
                                                                  ├► model ABJAD (MLP)    ─► huruf (dari foto)
                                                                  └► ringkasan wajah ─► netral / alis_naik / alis_turun / senyum
konteks percakapan + rangkaian isyarat + label wajah ─► model MAKNA (Transformer) ─► kalimat bahasa Indonesia
```

Kenapa "bermakna": satu gerakan bisa berarti lain tergantung konteks. Contoh dari model yang sudah dilatih:

| Konteks | Isyarat | Wajah | Kalimat |
|---|---|---|---|
| – | DIA BAIK RAMAH | netral | Dia baik dan ramah. |
| "Apa kabar?" | BAIK | netral | Kabar saya baik. |
| – | KAMU MAKAN | netral | Kamu makan. |
| – | KAMU MAKAN | alis naik | Apakah kamu makan? |
| "Kamu sedang apa?" | MAKAN | netral | Saya sedang makan. |

## Isi folder

| File | Fungsi |
|---|---|
| `fitur.py` | ekstraksi 195 fitur per frame (tubuh, tangan, ekspresi wajah) — rumus yang sama dipakai di browser (`kamus-web/static/isyarat.js`) |
| `ekstrak_kata.py` | 2.000 video Kaggle *BISINDO 40 Kata* → `data_hf/kata/*.parquet` |
| `siapkan_abjad.py` | fitur abjad lama (`../features.npz`) → `data_hf/abjad/*.parquet` |
| `buat_korpus.py` | korpus kalimat (sintetis) → `data_hf/kalimat/*.parquet` |
| `data_hf/` | **dataset siap unggah** ke Hugging Face (README = kartu dataset) |
| `Latih_Model_Isyarat.ipynb` | **notebook Colab**: latih 3 model, evaluasi, ekspor ONNX, unggah ke Hugging Face |
| `buat_notebook.py` | sumber notebook (ubah di sini lalu `python buat_notebook.py`) |
| `unggah_hf.py` | unggah dataset / model ke Hugging Face dari laptop |
| `hasil_model/` | model hasil latih (ONNX + config + metrik + gambar evaluasi) |
| `Latih_VLM_Qwen3.ipynb` | **notebook Colab VLM**: Qwen3-VL (2B/4B) zero-shot vs. fine-tuning QLoRA, dibandingkan dengan BiGRU |
| `Uji_Pengguna_VLM.ipynb` | **notebook Colab uji pengguna**: muat adaptor hasil latih, tebak video rekaman sendiri |
| `PANDUAN_REKAM_VIDEO.md` | cara merekam dan menamai video untuk uji pengguna |
| `beri_nama_video.py` | ganti nama video HP (IMG_xxxx) jadi nama kata sesuai urutan rekaman |
| `buat_notebook_vlm.py` | sumber kedua notebook VLM (ubah di sini lalu `python buat_notebook_vlm.py`) |
| `Server_Qwen_Colab.ipynb` | **server Qwen untuk web**: nyalakan di Colab, keluar link web siap pakai (+ QR) |
| `space_qwen/app.py` | kode server Qwen (Gradio): grid 8 frame → Qwen3-VL + LoRA → 3 kandidat + peluang |
| `buat_notebook_server.py` | sumber `Server_Qwen_Colab.ipynb` (menanam `space_qwen/app.py`) |

## Langkah

1. **Siapkan data** (sudah dilakukan; ulangi bila data berubah):
   ```bash
   source .venv/bin/activate
   python ekstrak_kata.py --worker 6     # ±1 jam
   python siapkan_abjad.py
   python buat_korpus.py
   ```
2. **Unggah dataset ke Hugging Face** (token "write" dari huggingface.co → Settings → Access Tokens):
   ```bash
   export HF_TOKEN=hf_xxx
   python unggah_hf.py dataset            # -> https://huggingface.co/datasets/<username>/bisindo-isyarat
   ```
3. **Latih di Colab:** buka https://colab.research.google.com → *Upload* `Latih_Model_Isyarat.ipynb` → isi
   `HF_USER` dan `UNGGAH_KE_HF = True` → *Runtime → Run all*. Model terunggah ke
   `https://huggingface.co/<username>/bisindo-isyarat-model`.
4. **Pakai di web:** salin isi `hasil_model/` (kata/, abjad/, makna/) ke `kamus-web/static/model/`, atau arahkan
   web langsung ke repo model HF dengan `window.KAMUS_MODEL_BASE = "https://huggingface.co/<username>/bisindo-isyarat-model/resolve/main"`.

Menjalankan notebook di laptop (tanpa Hugging Face):
```bash
python jalankan_notebook.py    # memakai data_hf/, hasil di hasil_model/ (+ notebook lengkap dengan keluarannya)
```

## Menambah data asli (penting untuk TA)

- **Kalimat:** buat `data_hf/kalimat/asli.csv` atau tambahkan baris ke korpus dengan kolom
  `konteks, isyarat, wajah, kalimat` (+ `sintetis=False`), sebaiknya dari penutur/ahli BISINDO. Contoh baris:
  `"Apa kabar?", "SAYA BAIK", "netral", "Kabar saya baik."`
- **Isyarat dengan banyak arti:** rekam video isyaratnya dalam beberapa kalimat berbeda; arti dibedakan lewat
  kolom `kalimat` sesuai konteks.
- **Ekspresi wajah:** label wajah saat ini ditentukan dengan ambang sederhana dari data kata (persentil ke-90).
  Rekaman kalimat tanya/pernyataan yang diberi label akan membuat ambang ini lebih tepat.
- **Kata Kolok:** bisa ditambahkan sebagai kelas baru di konfigurasi `kata` (rekam video dengan izin).

## Keterbatasan (tulis di Bab 4/5)

- Model kata dilatih dan diuji pada dataset yang sama (peraga dan latar mirip): akurasi pada orang/kamera lain
  perlu diuji dengan rekaman partisipan.
- Korpus kalimat sintetis, sehingga skor model makna (mendekati 100%) hanya menunjukkan model mempelajari pola
  yang diberikan, belum kemampuan menerjemahkan percakapan nyata.
- Asumsi "alis naik = pertanyaan ya/tidak" perlu divalidasi untuk BISINDO. Analisis data menunjukkan video kata
  tanya disertai alis lebih terangkat (0,39 vs 0,26), bukan alis turun seperti yang semula diasumsikan.
- Fitur wajah tidak menaikkan akurasi pengenalan kata tunggal (98,4% dengan wajah vs 99,1% tanpa wajah);
  perannya ada pada penentuan jenis kalimat di model makna.

## Eksperimen VLM (Vision-Language Model)

`Latih_VLM_Qwen3.ipynb` menguji VLM dari Hugging Face, yaitu keluarga **Qwen3-VL**, untuk mengenali 40 isyarat kata:

1. Tiap video diringkas jadi 1 gambar grid 8 frame. Bagian diam di awal dan akhir video dibuang. Gambar dipotong di
   area wajah dan tangan (MediaPipe Pose), sehingga detail isyarat lebih besar tanpa menambah ukuran gambar.
2. **Zero-shot**: VLM diberi grid + daftar 40 kata tanpa pelatihan.
3. **Fine-tuning QLoRA**: model 4-bit, hanya adaptor LoRA di bagian bahasa yang dilatih (data train 1.400 video).
4. Evaluasi top-1 / top-3 / F1 pada data uji yang sama (320 video), dibandingkan dengan BiGRU.
5. **Berat model**: ukuran file, memori GPU puncak, token per gambar, detik per video, ukuran adaptor.

Cara menjalankan: buka
https://colab.research.google.com/github/rizkyandito/bisindo-isyarat-model/blob/main/Latih_VLM_Qwen3.ipynb →
*Runtime → Change runtime type → T4 GPU* → *Run all*. Video diunduh otomatis dari Kaggle. Hasil terunduh sebagai
`hasil_vlm_<model>.zip` dan disalin ke Google Drive `MyDrive/TA_VLM/`. Jalankan sekali dengan
`PILIH_MODEL = "2B"` (default, ringan) dan sekali dengan `"4B"`.

**Uji pengguna** (video rekaman sendiri, meniru video di kamus web; lihat `PANDUAN_REKAM_VIDEO.md`):
taruh video di Google Drive `MyDrive/TA_VLM/video_uji_pengguna/`, lalu buka
https://colab.research.google.com/github/rizkyandito/bisindo-isyarat-model/blob/main/Uji_Pengguna_VLM.ipynb →
*T4 GPU* → *Run all*. Notebook memuat adaptor dari Drive (tanpa melatih ulang), lalu memberi tabel tebakan per video,
akurasi top-1/top-3 dibanding data uji Kaggle, waktu respons, dan galeri grid (`uji_pengguna_<model>.zip`).
Bila video sudah siap sebelum melatih, bagian 7 notebook latih langsung menjalankan uji yang sama.

Model VLM tidak dijalankan di Vercel, karena Vercel tidak punya GPU dan memorinya terbatas. Bila dipasang di web,
VLM ditaruh di server GPU terpisah (mis. Hugging Face Space), dan web hanya mengirim grid gambar.

### Hasil Qwen3-VL-2B (Colab T4)

| Model | Top-1 | Top-3 | F1 makro |
|---|---|---|---|
| Qwen3-VL-2B zero-shot | 5,0 % | 10,9 % | 0,026 |
| Qwen3-VL-2B + LoRA | 89,4 % | 96,6 % | 0,886 |
| BiGRU (model sendiri) | 98,4 % | – | 0,985 |

Adaptor LoRA: https://huggingface.co/Rizkyandito/bisindo-qwen3vl-2b-lora

### Menyambungkan Qwen ke web (tanpa biaya)

Space Hugging Face yang menjalankan model kini butuh langganan PRO, jadi server Qwen dinyalakan di Colab saat
diperlukan (demo, user testing): buka
https://colab.research.google.com/github/rizkyandito/bisindo-isyarat-model/blob/main/Server_Qwen_Colab.ipynb →
*T4 GPU* → *Run all*. Notebook mencetak tombol **Buka halaman pengembang** (`…vercel.app/pengembang#qwen=…`):
masuk dengan kata sandi, klik **Simpan & aktifkan**, dan semua pengguna web langsung memakai server ini.
Browser pengguna memanggil server Qwen langsung (tidak lewat Vercel), jadi tidak terkena batas waktu Vercel.
Selama notebook mati, web menampilkan "Server Qwen tidak aktif". Bila nanti berlangganan PRO, `space_qwen/`
bisa diunggah apa adanya sebagai Space (ZeroGPU) dan link `https://<user>-<space>.hf.space` disimpan sekali
di halaman pengembang.

## Catatan repo

File besar tidak disimpan di GitHub:

- **Dataset** (`data_hf/**/*.parquet`) ada di Hugging Face, atau buat ulang dengan langkah 1.
- **Model MediaPipe** (`models/*.task`) diunduh ke folder `models/`:
  ```bash
  mkdir -p models && cd models
  curl -LO https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  curl -LO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
  curl -LO https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
  ```
