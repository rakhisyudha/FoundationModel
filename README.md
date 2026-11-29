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
FoundationModel/                 # root project yang sudah ada sejak awal
├── data/input.json              # 57 komentar dan suggested_label yang belum diverifikasi
├── prompts/                     # zero_shot.txt, few_shot.txt, dan role_based.txt
├── results/                     # output batch runner dari anggota nomor 3
├── docs/                        # MODEL_SELECTION.md dan INTEGRATION_CONTRACT.md
├── dataset_analysis.txt         # analisis dataset bawaan
├── model.py                     # modul inference yang mengembalikan str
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

## Pemakaian dari batch runner

```python
from model import generate_response

response = generate_response(
    query=comment["query"],
    prompt=prompt_template,        # template dengan placeholder {query}
    temperature=0.2,
    top_k=40,
    top_p=0.9,
    max_new_tokens=256,
)
result = json.loads(response)      # JSON berisi sentiment dan reason
```

Detail kontrak dan penanganan error ada di `docs/INTEGRATION_CONTRACT.md`,
sedangkan justifikasi model dan parameter ada di `docs/MODEL_SELECTION.md`.

## Konfigurasi lewat environment variable

| Variable | Default | Fungsi |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Alamat server Ollama |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Nama model utama |
| `OLLAMA_TIMEOUT` | `120` | Timeout request dalam detik |
| `OLLAMA_RETRIES` | `2` | Jumlah percobaan |
| `OLLAMA_JSON_MODE` | `1` | Memaksa output JSON valid, sedangkan `0` berarti bebas |
| `LOG_LEVEL` | `WARNING` | Verbositas log |
