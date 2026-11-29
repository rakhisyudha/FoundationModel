"""
run_experiment.py

Batch runner eksperimen klasifikasi sentimen komentar YouTube berbahasa Indonesia.

Alur kerja:
    1. Membaca data/input.json (57 komentar) dan 3 template prompt di prompts/.
    2. Memanggil model.generate_response() untuk setiap kombinasi komentar x prompt
       (57 x 3 = 171 percobaan), sambil mengukur latency tiap panggilan.
    3. Menangkap error PER ITEM supaya satu kegagalan tidak menghentikan batch.
    4. Menyimpan hasil ke results/output.json (wajib) dan results/results_<prompt>.csv.

Contoh pemakaian:
    python run_experiment.py                      # semua komentar x semua prompt
    python run_experiment.py --limit 5            # uji cepat, 5 komentar saja
    python run_experiment.py --prompts zero_shot  # satu jenis prompt saja
    python run_experiment.py --resume             # lanjutkan run yang terputus

Catatan:
    - Template prompt TIDAK diformat dengan .format() karena memuat kurung kurawal JSON.
      Penggantian {query} dilakukan di dalam model.py.
    - `suggested_label` di input.json hanya disalin sebagai pembanding. Itu BUKAN
      ground truth sampai diverifikasi manusia.
    - Latency diukur dari sebelum sampai sesudah generate_response(), jadi sudah
      termasuk retry internal di model.py bila ada.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from model import MODEL_CONFIG, ModelInferenceError, generate_response, initialize_model

# Console Windows sering memakai cp1252 yang gagal mencetak emoji dari komentar.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "input.json"
DEFAULT_OUTPUT = BASE_DIR / "results" / "output.json"
PROMPT_DIR = BASE_DIR / "prompts"

# Nama jenis prompt (dipakai di output) -> nama file template.
PROMPT_FILES = {
    "zero_shot": "zero_shot.txt",
    "few_shot": "few_shot.txt",
    "role_based": "role_based.txt",
}

VALID_SENTIMENTS = {"positive", "negative", "neutral"}

CSV_FIELDS = [
    "id",
    "prompt_type",
    "query",
    "response",
    "sentiment",
    "reason",
    "status",
    "error",
    "latency_sec",
    "suggested_label",
    "model",
    "temperature",
    "top_k",
    "top_p",
    "max_new_tokens",
    "timestamp",
]


# --------------------------------------------------------------------------- #
# Input / output
# --------------------------------------------------------------------------- #
def load_comments(path: Path) -> list[dict]:
    """Baca dataset dan pastikan tiap item punya `id` dan `query` bertipe str."""
    if not path.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path} harus berisi list komentar yang tidak kosong.")
    for item in data:
        if "id" not in item or not isinstance(item.get("query"), str):
            raise ValueError(f"Item tidak valid di {path}: {str(item)[:100]}")
    return data


def load_templates(prompt_types: list[str]) -> dict[str, str]:
    """Baca template prompt apa adanya (tanpa .format)."""
    templates = {}
    for name in prompt_types:
        file = PROMPT_DIR / PROMPT_FILES[name]
        if not file.exists():
            raise FileNotFoundError(f"Template prompt tidak ditemukan: {file}")
        templates[name] = file.read_text(encoding="utf-8")
    return templates


def save_json_atomic(path: Path, payload: dict) -> None:
    """Tulis lewat file sementara lalu rename, supaya output.json tidak rusak bila terputus."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def save_csv_per_prompt(results_dir: Path, records: list[dict]) -> list[Path]:
    """Simpan results_<prompt>.csv seperti saran di INTEGRATION_CONTRACT.md."""
    results_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in PROMPT_FILES:
        rows = [r for r in records if r["prompt_type"] == name]
        if not rows:
            continue
        path = results_dir / f"results_{name}.csv"
        # utf-8-sig supaya emoji dan karakter Indonesia terbaca benar di Excel.
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        written.append(path)
    return written


def load_existing(path: Path) -> list[dict]:
    """Muat hasil run sebelumnya untuk mode --resume."""
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return list(payload.get("results", []))
    except (json.JSONDecodeError, OSError):
        print(f"[PERINGATAN] {path} tidak bisa dibaca, run dimulai dari awal.")
        return []


# --------------------------------------------------------------------------- #
# Satu percobaan
# --------------------------------------------------------------------------- #
def parse_response(raw: str) -> tuple[str, str, str, str]:
    """Ubah teks mentah model menjadi (sentiment, reason, status, error).

    status:
        ok      -> JSON valid dan sentiment salah satu dari positive/negative/neutral
        invalid -> JSON valid tetapi label di luar tiga kelas atau bentuknya salah
        error   -> bukan JSON valid
    """
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return "error", "", "error", f"JSONDecodeError: {exc}"

    if not isinstance(parsed, dict):
        return "invalid", "", "invalid", "Respons JSON bukan objek."

    sentiment = str(parsed.get("sentiment", "")).lower().strip()
    reason = str(parsed.get("reason", ""))
    if sentiment not in VALID_SENTIMENTS:
        return (sentiment or "invalid"), reason, "invalid", f"Label tidak dikenal: '{sentiment}'"
    return sentiment, reason, "ok", ""


def run_one(
    comment: dict,
    prompt_type: str,
    template: str,
    model_name: Optional[str],
    params: dict,
) -> dict:
    """Jalankan satu komentar dengan satu prompt dan kembalikan satu record hasil."""
    record = {
        "id": comment["id"],
        "prompt_type": prompt_type,
        "query": comment["query"],
        "response": "",
        "sentiment": "",
        "reason": "",
        "status": "error",
        "error": "",
        "latency_sec": None,
        "suggested_label": comment.get("suggested_label", ""),  # pembanding, bukan ground truth
        "model": model_name or "",
        **params,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    start = time.perf_counter()
    try:
        raw = generate_response(
            query=comment["query"],
            prompt=template,
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            max_new_tokens=params["max_new_tokens"],
            model=model_name,
        )
        record["latency_sec"] = round(time.perf_counter() - start, 3)
        record["response"] = raw
        sentiment, reason, status, error = parse_response(raw)
        record.update(sentiment=sentiment, reason=reason, status=status, error=error)
    except (ModelInferenceError, ValueError, TypeError) as exc:
        record["latency_sec"] = round(time.perf_counter() - start, 3)
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


# --------------------------------------------------------------------------- #
# Ringkasan
# --------------------------------------------------------------------------- #
def print_summary(records: list[dict]) -> None:
    """Ringkasan singkat per prompt untuk dibaca langsung di terminal."""
    print("\n" + "=" * 72)
    print(f"{'Prompt':<12}{'Total':>7}{'OK':>6}{'Invalid':>9}{'Error':>7}{'Rata2 (s)':>12}{'Maks (s)':>10}")
    print("-" * 72)
    for name in PROMPT_FILES:
        rows = [r for r in records if r["prompt_type"] == name]
        if not rows:
            continue
        ok = sum(r["status"] == "ok" for r in rows)
        invalid = sum(r["status"] == "invalid" for r in rows)
        err = sum(r["status"] == "error" for r in rows)
        lat = [r["latency_sec"] for r in rows if r["latency_sec"] is not None]
        avg = sum(lat) / len(lat) if lat else 0.0
        mx = max(lat) if lat else 0.0
        print(f"{name:<12}{len(rows):>7}{ok:>6}{invalid:>9}{err:>7}{avg:>12.2f}{mx:>10.2f}")
    print("=" * 72)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch runner eksperimen sentimen (3 prompt).")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path input.json")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path output.json")
    p.add_argument(
        "--prompts",
        nargs="+",
        choices=list(PROMPT_FILES),
        default=list(PROMPT_FILES),
        help="Jenis prompt yang dijalankan (default: semua)",
    )
    p.add_argument("--limit", type=int, default=None, help="Hanya jalankan N komentar pertama")
    p.add_argument("--model", default=None, help="Override nama model Ollama")
    p.add_argument("--temperature", type=float, default=MODEL_CONFIG["temperature"])
    p.add_argument("--top-k", type=int, default=MODEL_CONFIG["top_k"])
    p.add_argument("--top-p", type=float, default=MODEL_CONFIG["top_p"])
    p.add_argument("--max-new-tokens", type=int, default=MODEL_CONFIG["max_new_tokens"])
    p.add_argument("--resume", action="store_true", help="Lewati percobaan yang sudah berhasil di output.json")
    p.add_argument("--no-warmup", action="store_true", help="Lewati panggilan pemanasan model")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    comments = load_comments(args.input)
    if args.limit:
        comments = comments[: args.limit]
    templates = load_templates(args.prompts)

    params = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
    }

    # Inisialisasi sekali di awal supaya error muncul sebelum 171 percobaan dimulai.
    try:
        model_name = initialize_model(args.model)
    except ModelInferenceError as exc:
        print(f"[GAGAL] {exc}")
        return 1
    print(f"Model      : {model_name}")
    print(f"Parameter  : {params}")
    print(f"Komentar   : {len(comments)} | Prompt: {', '.join(templates)}")

    # Mode resume: simpan record yang sudah berhasil, ulangi yang error.
    records: list[dict] = []
    done: set[tuple] = set()
    if args.resume:
        records = [r for r in load_existing(args.output) if r.get("status") in {"ok", "invalid"}]
        done = {(r["id"], r["prompt_type"]) for r in records}
        print(f"Resume     : {len(done)} percobaan sudah ada dan dilewati")

    # Pemanasan: panggilan pertama ke Ollama memuat model ke RAM dan jauh lebih lambat.
    # Tanpa ini, latency percobaan pertama akan bias dan merusak perbandingan antar prompt.
    if not args.no_warmup:
        print("Pemanasan model...", end=" ", flush=True)
        try:
            generate_response(
                query="tes",
                prompt=next(iter(templates.values())),
                max_new_tokens=16,
                model=model_name,
            )
            print("selesai")
        except (ModelInferenceError, ValueError, TypeError) as exc:
            print(f"dilewati ({exc})")

    total = len(comments) * len(templates)
    counter = 0
    interrupted = False
    started = time.perf_counter()

    def build_payload() -> dict:
        return {
            "metadata": {
                "model": model_name,
                "parameters": params,
                "dataset": str(args.input.name),
                "num_comments": len(comments),
                "prompt_types": list(templates),
                "total_records": len(records),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "note": "suggested_label bukan ground truth dan belum diverifikasi manusia.",
            },
            "results": records,
        }

    try:
        for prompt_type, template in templates.items():
            for comment in comments:
                counter += 1
                if (comment["id"], prompt_type) in done:
                    continue

                record = run_one(comment, prompt_type, template, model_name, params)
                records.append(record)
                # Simpan setelah tiap item supaya hasil aman bila proses terhenti.
                save_json_atomic(args.output, build_payload())

                preview = record["query"].replace("\n", " ")[:45]
                label = record["sentiment"] or record["status"]
                print(
                    f"[{counter:>3}/{total}] {prompt_type:<10} id={record['id']:<3} "
                    f"{label:<9} {record['latency_sec']:>6.2f}s  {preview}"
                )
    except KeyboardInterrupt:
        interrupted = True
        print("\n[DIHENTIKAN] Hasil sementara sudah tersimpan. Lanjutkan dengan --resume.")

    save_json_atomic(args.output, build_payload())
    csv_files = save_csv_per_prompt(args.output.parent, records)

    print_summary(records)
    print(f"Waktu total : {time.perf_counter() - started:.1f} detik")
    print(f"Output JSON : {args.output}")
    for f in csv_files:
        print(f"Output CSV  : {f}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())