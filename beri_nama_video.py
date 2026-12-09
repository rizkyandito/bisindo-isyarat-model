"""Mengganti nama video rekaman HP (IMG_1234.MOV, ...) menjadi nama kata, berdasarkan urutan rekaman.

Rekam sesuai urutan DAFTAR di bawah (sama dengan tabel di PANDUAN_REKAM_VIDEO.md). Bila daftar direkam
beberapa putaran (mis. 80 video = 2 putaran), hasilnya Halo_1, ..., Tinggi_1, Halo_2, ...

    python beri_nama_video.py folder_video              # tampilkan rencana saja
    python beri_nama_video.py folder_video --jalankan   # ganti nama
    python beri_nama_video.py folder_video --peserta R01 --jalankan
"""

import argparse
import sys
from pathlib import Path

DAFTAR = [
    "Halo", "Apa Kabar", "Selamat Pagi", "Selamat Siang", "Selamat Sore", "Selamat Malam", "Terima Kasih",
    "Apa", "Bagaimana", "Berapa", "Dimana", "Kapan", "Kemana", "Siapa",
    "Saya", "Kamu", "Dia", "Kami", "Kita", "Kalian", "Mereka",
    "Makan", "Minum", "Mandi", "Tidur", "Duduk", "Berdiri", "Belajar", "Membaca", "Menulis", "Melihat",
    "Baik", "Senang", "Sedih", "Marah", "Bingung", "Sabar", "Ramah", "Tinggi", "Pendek",
]
EKSTENSI = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}

ap = argparse.ArgumentParser()
ap.add_argument("folder", type=Path)
ap.add_argument("--peserta", help="kode responden, mis. R01 (jangan nama asli)")
ap.add_argument("--urut", choices=["nama", "waktu"], default="nama",
                help="urutan rekaman: nama file (IMG_0001, IMG_0002, ...) atau waktu file diubah")
ap.add_argument("--jalankan", action="store_true", help="benar-benar mengganti nama (tanpa ini hanya rencana)")
a = ap.parse_args()

video = [p for p in a.folder.iterdir() if p.suffix.lower() in EKSTENSI and not p.name.startswith(".")]
video.sort(key=(lambda p: p.stat().st_mtime) if a.urut == "waktu" else (lambda p: p.name.lower()))
if not video:
    sys.exit(f"tidak ada video di {a.folder}")
if len(video) % len(DAFTAR):
    print(f"PERINGATAN: {len(video)} video bukan kelipatan {len(DAFTAR)}. Pastikan tidak ada yang terlewat atau "
          f"terekam dua kali, karena label ditentukan dari urutan.\n")

awalan = f"{a.peserta}_" if a.peserta else ""
rencana = []
for i, p in enumerate(video):
    kata, putaran = DAFTAR[i % len(DAFTAR)], i // len(DAFTAR) + 1
    rencana.append((p, p.with_name(f"{awalan}{kata}_{putaran}{p.suffix.lower()}")))

for lama, baru in rencana:
    print(f"{lama.name:30} -> {baru.name}")
bentrok = [b for _, b in rencana if b.exists() and b not in {l for l, _ in rencana}]
if bentrok:
    sys.exit(f"dibatalkan: file tujuan sudah ada, mis. {bentrok[0].name}")
if not a.jalankan:
    print("\n(rencana saja; tambahkan --jalankan untuk mengganti nama)")
    sys.exit()
sementara = [(l, l.with_name(f".ganti_{i}{l.suffix}")) for i, (l, _) in enumerate(rencana)]
for l, t in sementara:
    l.rename(t)
for (_, t), (_, b) in zip(sementara, rencana):
    t.rename(b)
print(f"\n{len(rencana)} file diganti namanya.")
