# Foundation Model Project untuk Sentiment Analysis Bahasa Indonesia

Proyek ini adalah hasil kerja **Group 3** untuk menyelesaikan tugas **TK1-W2-S3-R0**.
Tim memakai repositori ini untuk memilih foundation model, menyiapkan inference lokal,
dan menyusun modul yang dipakai bersama oleh batch runner eksperimen.

Klasifikasi sentimen (`positive`, `negative`, dan `neutral`) untuk 57 komentar YouTube
memakai foundation model lokal lewat **Ollama**.

## Tujuan Tugas

- Menganalisis karakteristik foundation models, yaitu kapabilitas, limitasi, dan bias
- Melakukan eksperimen prompt dan parameter
- Mengimplementasikan model untuk task spesifik

## Struktur

```
FoundationModel/
├── data/input.json              # 57 komentar dan suggested_label yang belum diverifikasi
├── evaluation/reference_labels.csv # anotasi awal berbantuan AI, perlu review manusia
├── prompts/                     # zero_shot.txt, few_shot.txt, dan role_based.txt
├── results/                     # output eksperimen, metrik, dan tabel evaluasi
├── docs/                        # kontrak, pemilihan model, dan laporan evaluasi
├── dataset_analysis.txt         # analisis dataset bawaan
├── model.py                     # modul inference yang mengembalikan str
├── run_experiment.py            # batch runner 57 komentar x 3 prompt
├── evaluate_results.py          # perhitungan latency, error, dan kualitas output
├── requirements.txt
└── .gitignore
```

## Setup cepat

```powershell
# 1. Buat virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Pastikan Ollama berjalan lalu tarik model
ollama pull qwen2.5:3b
ollama serve          # jalankan ini bila server belum aktif

# 3. Smoke test dengan satu query dan satu prompt
python model.py
python model.py --index 4 --prompt few_shot.txt --model qwen2.5:3b
```

Di macOS/Linux, aktivasi environment memakai `source .venv/bin/activate`.

## Menjalankan eksperimen dan evaluasi

```bash
# Smoke test tiga prompt pada satu komentar
python run_experiment.py --limit 1 --output results/smoke_output.json

# Eksperimen penuh: 171 inferensi; checkpoint disimpan setiap item
python run_experiment.py

# Melanjutkan checkpoint yang terputus dan mencoba ulang record error
python run_experiment.py --resume

# Menghitung seluruh metrik setelah eksperimen selesai
python evaluate_results.py
```

Output utama adalah `results/output.json` dengan latency pada field `latency_sec`.
Runner juga menghasilkan `results/results_<prompt>.csv`. File `results/summary.json`
berisi metrik per prompt dan `results/evaluation.csv` berisi penilaian per item.
Runner menyertakan warm-up model secara default; gunakan `--no-warmup` hanya jika
pemanasan memang tidak diperlukan.

Detail kontrak dan penanganan error ada di `docs/INTEGRATION_CONTRACT.md`,
justifikasi model dan parameter ada di `docs/MODEL_SELECTION.md`, sedangkan hasil
eksperimen dibahas di `docs/EVALUATION.md`. Label `suggested_label` bukan ground truth;
perbandingan dengannya hanya merupakan agreement. Label referensi terpisah juga masih
memerlukan review manusia sebelum metrik kualitas diperlakukan sebagai hasil final.

## Konfigurasi lewat environment variable

| Variable | Default | Fungsi |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Alamat server Ollama |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Nama model utama |
| `OLLAMA_TIMEOUT` | `120` | Timeout request dalam detik |
| `OLLAMA_RETRIES` | `2` | Jumlah percobaan |
| `OLLAMA_JSON_MODE` | `1` | Memaksa output JSON valid, sedangkan `0` berarti bebas |
| `LOG_LEVEL` | `WARNING` | Verbositas log |
