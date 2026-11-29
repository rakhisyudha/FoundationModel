# Kontrak Integrasi model.py ke run_experiment.py dari Anggota Nomor 3

## Cara import

`run_experiment.py` sebaiknya berada **satu folder dengan `model.py`**, lalu Anda bisa memakai kode berikut.

```python
import json
from model import generate_response, initialize_model, ModelInferenceError
```

Lakukan inisialisasi sekali di awal supaya error muncul lebih cepat dengan kode berikut.

```python
initialize_model()
```

## Tanda tangan fungsi

```python
def generate_response(
    query,
    prompt,
    temperature=0.2,
    top_k=40,
    top_p=0.9,
    max_new_tokens=256,
):
    ...
```

| Input | Tipe | Keterangan |
|---|---|---|
| `query` | `str` | Teks komentar dari field `query`, apa adanya dan boleh mengandung emoji atau newline. |
| `prompt` | `str` | Isi file `prompts/*.txt` yang memuat placeholder `{query}`, dan placeholder itu diganti otomatis oleh `model.py`. |
| `temperature` | `float` | Nilai antara 0,0 dan 2,0 dengan default 0,2. |
| `top_k` | `int` | Minimal 0 dengan default 40. |
| `top_p` | `float` | Nilai di atas 0 sampai 1 dengan default 0,9. |
| `max_new_tokens` | `int` | Minimal 1 dengan default 256. |

Return berupa `response` bertipe `str`, yaitu teks mentah dari model yang biasanya berupa JSON string.

```json
{"sentiment": "negative", "reason": "Komentar mengandung kritik terhadap pejabat."}
```

`model.py` sudah menyetel format menjadi `json` pada request Ollama sehingga `json.loads(response)` aman. Tetap pakai `try` dan `except json.JSONDecodeError` untuk berjaga jaga.

## Contoh pemanggilan dalam loop

```python
import json
from model import generate_response, ModelInferenceError

def classify(comment, prompt_template):
    try:
        raw = generate_response(
            query=comment["query"],
            prompt=prompt_template,
            temperature=0.2,
            top_k=40,
            top_p=0.9,
            max_new_tokens=256,
        )
        parsed = json.loads(raw)
        sentiment = str(parsed.get("sentiment", "")).lower().strip()
        reason = str(parsed.get("reason", ""))
        if sentiment not in {"positive", "negative", "neutral"}:
            sentiment = "invalid"
        return {"id": comment["id"], "sentiment": sentiment, "reason": reason}
    except (ModelInferenceError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return {"id": comment["id"], "sentiment": "error", "reason": str(exc)}
```

## Penanganan error

`model.py` melempar error berikut.

- `TypeError` muncul bila `query` atau `prompt` bukan string.
- `ValueError` muncul bila parameter berada di luar rentang yang valid.
- `ModelInferenceError` muncul bila Ollama mati atau timeout, model belum di-pull, atau respons kosong.

Semua error sudah dicoba ulang dua kali untuk kasus koneksi dan timeout. Sebaiknya batch runner
menangkap error **per item** supaya 171 percobaan dari 57 komentar dikali 3 prompt tidak berhenti
di tengah.

## Catatan penting

1. **Jangan memanggil `.format()` pada template prompt** karena template memuat `{}` milik JSON. Fungsi `model.py` sudah memakai `.replace("{query}", query)`.
2. Nilai `suggested_label` di `input.json` **bukan ground truth**, jadi simpan terpisah sebagai pembanding dan minta verifikasi manusia sebelum dihitung sebagai akurasi.
3. Simpan hasil ke folder `results`, misalnya `results/results_zero_shot.csv`.
4. Override model atau host lewat environment variable bila diperlukan dengan perintah berikut.

   ```powershell
   $env:OLLAMA_MODEL = "qwen2.5:3b"
   $env:OLLAMA_HOST  = "http://127.0.0.1:11434"
   ```

5. Smoke test dijalankan dengan `python model.py` atau `python model.py --index 4 --prompt few_shot.txt`.
