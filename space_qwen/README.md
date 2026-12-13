---
title: Pengenal Isyarat BISINDO
emoji: 🤟
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Qwen3-VL-2B + LoRA untuk mengenali 40 isyarat kata BISINDO
---

# Pengenal Isyarat BISINDO (Qwen3-VL-2B + LoRA)

Bagian dari tugas akhir *Kamus Bahasa Isyarat Desa Bengkala (Kata Kolok) – BISINDO berbasis Vision-Language Model*.

- **Model dasar:** [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (Apache 2.0)
- **Fine-tuning:** QLoRA (r=16) pada 1.400 video dataset *BISINDO 40 Kata* (Kaggle, lisensi MIT)
- **Akurasi data uji (320 video):** top-1 89,4 %, top-3 96,6 % (zero-shot tanpa fine-tuning: 5,0 % / 10,9 %)

Alur: video → buang bagian diam → 8 frame → potong area wajah + tangan (MediaPipe Pose) → grid 4×2 →
Qwen3-VL menebak 3 kata teratas beserta peluangnya.

| Hasil | Arti |
|---|---|
| `dikenali` | kata teratas cukup yakin (peluang ≥ 0,35) |
| `tidak_ditemukan` | model tidak yakin pada kata mana pun dari 40 kata |
| `kabur` | wajah/tangan tidak terdeteksi, isyarat tidak terlihat jelas |

## API

```
POST /gradio_api/call/kenali   {"data": [["data:image/jpeg;base64,...", ...]]}   -> {"event_id": "..."}
GET  /gradio_api/call/kenali/<event_id>                                         -> hasil JSON (server-sent events)
```

Masukan: 1 foto, atau beberapa frame video (disarankan 16) yang urut waktu. Hasil berupa saran, bukan terjemahan pasti.
