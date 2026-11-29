"""
model.py

Modul inference Foundation Model untuk tugas klasifikasi sentimen komentar
YouTube berbahasa Indonesia.

Backend yang dipakai adalah Ollama lokal lewat REST API di http://127.0.0.1:11434.
Model utamanya adalah qwen2.5:3b yang sudah di instruction tune dan otomatis
memakai fallback ke model lokal lain bila model utama belum di-pull. Kontrak
publik adalah generate_response(query, prompt, temperature, top_k, top_p, dan
max_new_tokens) yang mengembalikan str.

Catatan penting untuk tim batch runner.

- Prompt adalah template yang memuat placeholder {query}. Placeholder diganti
  memakai str.replace dan BUKAN str.format karena template mengandung kurung
  kurawal milik contoh output JSON.
- Fungsi mengembalikan TEKS MENTAH dari model sebagai str. Parsing JSON menjadi
  dict dilakukan oleh pemanggil yaitu run_experiment.py.
- Semua kegagalan seperti koneksi gagal, timeout, model tidak ada, dan respons
  kosong dilempar sebagai ModelInferenceError supaya bisa dicatch per item oleh
  batch runner.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import requests

# Console Windows sering memakai cp1252 yang gagal mencetak emoji dari komentar.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# --------------------------------------------------------------------------- #
# Konfigurasi global yang bisa dioverride lewat environment variable
# --------------------------------------------------------------------------- #
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
REQUEST_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))  # detik
MAX_RETRIES = int(os.getenv("OLLAMA_RETRIES", "2"))
JSON_MODE = os.getenv("OLLAMA_JSON_MODE", "1") == "1"

# Parameter generasi yang dipakai untuk eksperimen, lihat docs/MODEL_SELECTION.md
MODEL_CONFIG = {
    "temperature": 0.2,      # rendah agar deterministik dan reproducible untuk klasifikasi
    "top_k": 40,             # batasi kandidat token agar tidak keluar dari topik
    "top_p": 0.9,            # nucleus sampling, buang ekor distribusi
    "max_new_tokens": 256,   # cukup untuk JSON {"sentiment","reason"}
    "seed": 42,              # seed tetap agar adil antar 3 variasi prompt
}

logger = logging.getLogger("model")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(os.getenv("LOG_LEVEL", "WARNING").upper())


class ModelInferenceError(RuntimeError):
    """Raised when the local model cannot be reached or returns no usable text."""


# --------------------------------------------------------------------------- #
# Inisialisasi dan state model
# --------------------------------------------------------------------------- #
def list_local_models() -> list[str]:
    """Return model names already pulled in the local Ollama instance.

    Raises ModelInferenceError if Ollama is not reachable.
    """
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
        response.raise_for_status()
        payload = response.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        raise ModelInferenceError(
            f"Tidak dapat terhubung ke Ollama di {OLLAMA_HOST}. "
            "Pastikan aplikasi Ollama berjalan. Rinciannya adalah " + str(exc)
        ) from exc

    return [entry.get("name", "") for entry in payload.get("models", []) if entry.get("name")]


def resolve_model(preferred: Optional[str] = None) -> str:
    """Pick the preferred model if installed, otherwise the first local model.

    This keeps the smoke test usable even when `ollama pull qwen2.5:3b`
    has not finished yet because llama3.2:3b is used as a safe fallback.
    """
    preferred = preferred or DEFAULT_MODEL
    try:
        available = list_local_models()
    except ModelInferenceError:
        return preferred  # biarkan generate_response yang menampilkan error koneksi

    # Ollama tags may be "qwen2.5:3b", "qwen2.5:latest", etc. Compare base names.
    base = preferred.split(":")[0]
    for name in available:
        if name.split(":")[0] == base:
            return name
    if available:
        fallback = available[0]
        logger.warning(
            "Model '%s' belum tersedia jadi memakai fallback lokal '%s'. "
            "Jalankan ollama pull %s", preferred, fallback, preferred
        )
        return fallback
    return preferred


def initialize_model(model: Optional[str] = None) -> str:
    """Initialize and verify the model connection, then return the resolved name.

    Call this once at startup of run_experiment.py so the error appears early
    instead of failing on the first of 171 requests.
    """
    resolved = resolve_model(model)
    names = list_local_models()
    if not any(n.split(":")[0] == resolved.split(":")[0] for n in names):
        raise ModelInferenceError(
            f"Model '{resolved}' belum di-pull. Jalankan ollama pull {resolved}"
        )
    logger.info("Model %s siap di host %s", resolved, OLLAMA_HOST)
    return resolved


# --------------------------------------------------------------------------- #
# Validasi dan request
# --------------------------------------------------------------------------- #
def _validate(temperature: float, top_k: int, top_p: float, max_new_tokens: int) -> None:
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature harus antara 0.0 dan 2.0")
    if top_k < 0:
        raise ValueError("top_k harus >= 0")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p harus antara (0, 1]")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens harus > 0")


def _build_prompt(query: str, prompt: str) -> str:
    if not isinstance(query, str) or not isinstance(prompt, str):
        raise TypeError("query dan prompt harus bertipe str")
    if "{query}" in prompt:
        return prompt.replace("{query}", query)
    # Graceful fallback bila template tidak memakai placeholder standar.
    logger.warning("Template prompt tidak mengandung {query}, jadi komentar ditambahkan di akhir.")
    return f"{prompt}\n\nKomentar:\n{query}"


def generate_response(
    query,
    prompt,
    temperature=MODEL_CONFIG["temperature"],
    top_k=MODEL_CONFIG["top_k"],
    top_p=MODEL_CONFIG["top_p"],
    max_new_tokens=MODEL_CONFIG["max_new_tokens"],
    *,
    model: Optional[str] = None,
    seed: Optional[int] = MODEL_CONFIG["seed"],
    json_mode: bool = JSON_MODE,
):
    """Generate a sentiment response for one comment.

    Parameters
    ----------
    query bertipe str
        Teks komentar YouTube dari field `query` di data/input.json.
    prompt bertipe str
        Template prompt zero_shot, few_shot, atau role_based yang memuat {query}.
    temperature bertipe float
        Tingkat randomness dan nilai 0 berarti deterministik dengan default 0.2.
    top_k bertipe int
        Jumlah kandidat token teratas dengan default 40.
    top_p bertipe float
        Massa probabilitas nucleus sampling dengan default 0.9.
    max_new_tokens bertipe int
        Batas panjang generasi dengan default 256.
    model, seed, dan json_mode bersifat optional
        Override lanjutan dan `json_mode=True` memaksa Ollama menghasilkan JSON valid.

    Returns
    -------
    str
        Teks respons mentah dari model yang biasanya berupa JSON string.

    Raises
    ------
    TypeError, ValueError
        Input atau parameter tidak valid.
    ModelInferenceError
        Ollama tidak bisa dijangkau, model tidak ada, timeout, atau respons kosong.
    """
    _validate(temperature, top_k, top_p, max_new_tokens)
    full_prompt = _build_prompt(query, prompt)
    resolved_model = resolve_model(model)

    options = {
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "num_predict": max_new_tokens,
    }
    if seed is not None:
        options["seed"] = seed

    payload = {
        "model": resolved_model,
        "prompt": full_prompt,
        "stream": False,
        "options": options,
    }
    if json_mode:
        payload["format"] = "json"

    last_error: Optional[ModelInferenceError] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                f"{OLLAMA_HOST}/api/generate",
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )
            if response.status_code == 404:
                raise ModelInferenceError(
                    f"Model '{resolved_model}' tidak ditemukan. "
                    f"Jalankan ollama pull {resolved_model}"
                )
            response.raise_for_status()
            text = response.json().get("response")
            if not isinstance(text, str) or not text.strip():
                raise ModelInferenceError("Model mengembalikan respons kosong.")
            return text.strip()

        except requests.exceptions.ConnectionError as exc:
            last_error = ModelInferenceError(
                f"Koneksi ke Ollama ({OLLAMA_HOST}) gagal. Pastikan server berjalan. Rinciannya {exc}"
            )
        except requests.exceptions.Timeout as exc:
            last_error = ModelInferenceError(
                f"Timeout setelah {REQUEST_TIMEOUT}s saat menunggu model '{resolved_model}'. Rinciannya {exc}"
            )
        except requests.exceptions.HTTPError as exc:
            last_error = ModelInferenceError(f"HTTP error dari Ollama yaitu {exc}")
        except (ModelInferenceError, ValueError) as exc:
            if isinstance(exc, ModelInferenceError):
                raise  # respons 404 atau kosong jadi retry tidak akan membantu
            last_error = ModelInferenceError(f"Respons Ollama bukan JSON valid yaitu {exc}")

        if attempt < MAX_RETRIES:
            logger.warning("Percobaan %d/%d gagal (%s). Mencoba lagi...", attempt, MAX_RETRIES, last_error)
            time.sleep(attempt * 1.5)

    raise last_error or ModelInferenceError("Inference gagal tanpa alasan yang jelas.")


# --------------------------------------------------------------------------- #
# Smoke test untuk Tahap 8
# --------------------------------------------------------------------------- #
def run_smoke_test(index: int = 0, prompt_file: str = "zero_shot.txt") -> str:
    """Run one real inference and validate the output contract."""
    base = Path(__file__).resolve().parent
    records = json.loads((base / "data" / "input.json").read_text(encoding="utf-8"))
    if not records:
        raise ModelInferenceError("data/input.json kosong.")
    sample = records[index % len(records)]
    template = (base / "prompts" / prompt_file).read_text(encoding="utf-8")

    print(f"Host yang dipakai adalah {OLLAMA_HOST}")
    print(f"Model yang dipakai adalah {resolve_model()}")
    print(f"Prompt yang dipakai adalah {prompt_file}")
    print(f"Query nomor {sample['id']} adalah {sample['query'][:120]}")

    response = generate_response(sample["query"], template)

    assert isinstance(response, str), "Respons harus bertipe str"
    assert response.strip(), "Respons tidak boleh kosong"
    if JSON_MODE:
        parsed = json.loads(response)
        assert isinstance(parsed, dict), "Respons JSON harus berupa objek"
        assert "sentiment" in parsed, "JSON harus memiliki field 'sentiment'"
        assert "reason" in parsed, "JSON harus memiliki field 'reason'"

    print("-" * 60)
    print("RESPONS MODEL")
    print(response)
    print("-" * 60)
    print("SMOKE TEST BERHASIL karena model dimuat, input diterima, dan prompt diproses")
    print("Respons berupa string JSON valid dan tidak ada error")
    return response


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test inference model sentimen.")
    parser.add_argument("--index", type=int, default=0, help="Indeks sampel di input.json")
    parser.add_argument("--prompt", default="zero_shot.txt", help="Nama file prompt di folder prompts/")
    parser.add_argument("--model", default=None, help="Override nama model Ollama")
    args = parser.parse_args()

    global DEFAULT_MODEL
    if args.model:
        DEFAULT_MODEL = args.model
    run_smoke_test(index=args.index, prompt_file=args.prompt)


if __name__ == "__main__":
    main()
