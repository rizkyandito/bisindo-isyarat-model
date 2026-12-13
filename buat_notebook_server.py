"""Membuat Server_Qwen_Colab.ipynb: menyalakan server Qwen3-VL (space_qwen/app.py) di Colab dengan link publik,
lalu mencetak link web kamus yang sudah tersambung ke server itu.

    python buat_notebook_server.py
"""

from pathlib import Path

import nbformat as nbf

WEB = "https://kamus-isyarat-bengkala.vercel.app"
ADAPTOR = "Rizkyandito/bisindo-qwen3vl-2b-lora"
APP = (Path(__file__).parent / "space_qwen" / "app.py").read_text()

sel = [
    nbf.v4.new_markdown_cell(f"""# Server Qwen3-VL untuk Web Kamus Isyarat

Notebook ini menyalakan model **Qwen3-VL-2B + LoRA** (hasil `Latih_VLM_Qwen3.ipynb`, diunduh dari
[{ADAPTOR}](https://huggingface.co/{ADAPTOR})) di GPU Colab. Setelah itu muncul **link web** yang sudah
tersambung ke server ini, untuk demo ke dosen atau user testing.

**Cara pakai**
1. *Runtime → Change runtime type → T4 GPU → Save*.
2. *Runtime → Run all*. Tunggu sekitar 3–5 menit sampai muncul kotak **LINK WEB**.
3. Buka link itu (atau pindai QR-nya dari HP). Di Tanya AI, lampirkan video isyarat lalu kirim.
4. **Biarkan sel terakhir tetap berjalan dan tab Colab tetap terbuka.** Kalau dihentikan, server mati dan web
   menampilkan "Server Qwen tidak aktif".

Link berganti setiap kali notebook dijalankan ulang. Colab gratis bisa terputus setelah sekitar 90 menit tanpa
aktivitas (maksimal sekitar 12 jam), jadi nyalakan menjelang demo atau sesi pengujian.

Halaman demo bawaan server (unggah video langsung, tanpa web) juga bisa dibuka lewat link `gradio.live`."""),
    nbf.v4.new_code_cell("""!pip install -q transformers==5.24.0 peft==0.22.0 accelerate gradio==6.33.0 spaces==0.53.0 mediapipe==1.2.3 qrcode
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "TIDAK ADA - ganti runtime ke T4 GPU")"""),
    nbf.v4.new_markdown_cell("Kode server (sama dengan `space_qwen/app.py` di repo GitHub)."),
    nbf.v4.new_code_cell("%%writefile app.py\n" + APP),
    nbf.v4.new_markdown_cell("## Nyalakan server\nSel ini terus berjalan selama server aktif. Hentikan (■) untuk mematikan server."),
    nbf.v4.new_code_cell(f'''import os, re, subprocess, sys
from IPython.display import display, HTML
import qrcode

WEB = "{WEB}"
env = {{**os.environ, "ADAPTOR": "{ADAPTOR}", "BAGIKAN": "1", "PYTHONUNBUFFERED": "1"}}
proses = subprocess.Popen([sys.executable, "app.py"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
link = None
for baris in proses.stdout:
    if link is None and (m := re.search(r"https://[a-z0-9-]+\\.gradio\\.live", baris)):
        link = m.group(0)
        web = f"{{WEB}}/#/chat?qwen={{link}}"
        qrcode.make(web).save("qr_web.png")
        display(HTML(f"""<div style="border:2px solid #4f46e5;border-radius:12px;padding:14px;font-size:15px">
          <b>LINK WEB</b> (bagikan ke dosen / peserta uji):<br>
          <a href="{{web}}" target="_blank" style="font-size:17px">{{web}}</a><br><br>
          Halaman demo server: <a href="{{link}}" target="_blank">{{link}}</a><br>QR link web:</div>"""))
        from IPython.display import Image as Gambar
        display(Gambar("qr_web.png", width=180))
    elif any(k in baris for k in ("Error", "Traceback", "Running on", "Loading")) or baris.startswith("  File"):
        print(baris, end="")
print("Server berhenti (kode", proses.wait(), ")")'''),
]

nb = nbf.v4.new_notebook()
nb["cells"] = sel
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                  "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
nbf.write(nb, "Server_Qwen_Colab.ipynb")
print("Server_Qwen_Colab.ipynb:", len(sel), "sel")
