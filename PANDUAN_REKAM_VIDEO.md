# Panduan Merekam Video untuk Uji Pengguna VLM

Tujuan: menguji apakah model mengenali isyarat yang diperagakan **orang lain, dengan kamera dan latar berbeda**
dari dataset Kaggle. Video ditiru dari kamus web, lalu ditebak oleh `Uji_Pengguna_VLM.ipynb`.

## Cara merekam

1. Buka kamus web, putar video isyarat satu kata, lalu peragakan ulang. **Satu video = satu kata.**
2. Letakkan HP diam (meja, tumpukan buku, atau tripod). Jangan dipegang.
3. **Kepala sampai pinggang dan kedua tangan harus terlihat** sepanjang video.
4. Cahaya cukup, dari depan (jangan membelakangi jendela). Latar polos bila bisa.
5. Mulai dengan tangan diam di bawah → peragakan isyarat → kembali diam. Durasi **2–4 detik**.
6. Boleh mendatar atau tegak, format apa saja dari HP (`.mp4`, `.mov`).

## Menamai file

Label diambil otomatis dari **nama file** atau **nama folder**, huruf besar/kecil tidak masalah:

```
video_uji_pengguna/
├── Makan_1.mp4
├── Makan_2.mp4
├── Terima Kasih_1.mov
└── Selamat Pagi/          <- atau taruh di folder bernama kata
    └── IMG_1234.MOV
```

Bila pesertanya lebih dari satu orang, tambahkan kode responden (**jangan nama asli**):
`R01_Makan_1.mp4`, atau folder `R01/Makan_1.mp4`. Rekaman orang lain harus seizin mereka
(lembar persetujuan, sesuai bagian Perlindungan Partisipan di proposal).

Tidak sempat mengganti nama satu per satu? Rekam **sesuai urutan tabel 40 kata di bawah**, kumpulkan di satu
folder, lalu jalankan:

```bash
python beri_nama_video.py folder_video                          # lihat rencana dulu
python beri_nama_video.py folder_video --peserta R01 --jalankan # IMG_0001.MOV -> R01_Halo_1.mov, ...
```

Bila ada rekaman gagal, hapus dulu sebelum menjalankan, karena label ditentukan dari urutan.

## Berapa banyak

| Pilihan | Jumlah video | Catatan |
|---|---|---|
| Minimal | 40 (1 per kata) | cukup untuk melihat gambaran |
| Disarankan | 120 (3 per kata) | variasikan: latar, cahaya, pakaian, jarak kamera |
| Lebih kuat | 3 per kata × 2–3 peserta | menunjukkan model tahan terhadap orang berbeda |

## 40 kata yang dikenali model

| Kategori | Kata |
|---|---|
| Sapaan | Halo, Apa Kabar, Selamat Pagi, Selamat Siang, Selamat Sore, Selamat Malam, Terima Kasih |
| Kata tanya | Apa, Bagaimana, Berapa, Dimana, Kapan, Kemana, Siapa |
| Kata ganti | Saya, Kamu, Dia, Kami, Kita, Kalian, Mereka |
| Kegiatan | Makan, Minum, Mandi, Tidur, Duduk, Berdiri, Belajar, Membaca, Menulis, Melihat |
| Sifat dan perasaan | Baik, Senang, Sedih, Marah, Bingung, Sabar, Ramah |
| Ukuran | Tinggi, Pendek |

## Menjalankan uji

1. Unggah folder `video_uji_pengguna` ke Google Drive: `MyDrive/TA_VLM/video_uji_pengguna/`.
2. Pastikan `MyDrive/TA_VLM/hasil_vlm_Qwen3-VL-2B-Instruct_potong.zip` sudah ada (otomatis dari notebook latih).
3. Buka https://colab.research.google.com/github/rizkyandito/bisindo-isyarat-model/blob/main/Uji_Pengguna_VLM.ipynb
   → *Runtime → Change runtime type → T4 GPU* → *Run all* → izinkan akses Google Drive.
4. Hasil: `uji_pengguna_<model>.zip` (tabel CSV, JSON, galeri grid) terunduh dan tersalin ke Drive.
