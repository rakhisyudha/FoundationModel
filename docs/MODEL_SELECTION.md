# Model Selection dan Inference untuk Laporan Kelompok

Topik dari eksperimen ini adalah klasifikasi sentimen komentar YouTube berbahasa Indonesia
tentang dukungan dan kritik terhadap Presiden Prabowo.

## 1. Ringkasan Task dari Eksplorasi Dataset

| Aspek | Temuan |
|---|---|
| Sumber data | `data/input.json`, komentar YouTube, dan 57 item |
| Bahasa | Bahasa Indonesia dengan campuran slang, emoji, singkatan, dan istilah politik |
| Format tiap item | `{id, query, ground_truth, suggested_label}` |
| `ground_truth` | **Kosong** dan belum diverifikasi manusia |
| `suggested_label` | Label otomatis dengan rincian negative 28, positive 19, dan neutral 10, jadi **bukan ground truth** |
| Panjang teks | rata rata 133 karakter, minimum 3 karakter, dan maksimum 2618 karakter |
| Jenis task | **Klasifikasi 3 kelas** dan generasi teks alasan |
| Format output | JSON berupa `{"sentiment": "...", "reason": "..."}` |
| Variasi prompt | `zero_shot.txt`, `few_shot.txt`, dan `role_based.txt` yang semuanya memakai placeholder `{query}` |

Contoh komentar dengan tantangan khusus adalah sebagai berikut.

- "Prabowo selama ini pura pura bodoh, aslinya sekarang muncul ❤" sehingga butuh pemahaman sarkasme dan emoji.
- "Kok banyak hawa² Buzzer ya?." sehingga butuh pemahaman slang politik Indonesia.
- Komentar panjang berisi kutipan Al Qur'an dan hadits sehingga konteksnya bukan sekadar sentimen dangkal.

Kesimpulannya, model harus bisa menilai sentimen **keseluruhan**, bukan hanya kata kunci.

## 2. Kebutuhan Model sebagai Kriteria Pemilihan

| Kriteria | Analisis | Implikasi |
|---|---|---|
| Reasoning | **Ya, ringan sampai sedang.** Sarkasme, sindiran, konteks politik, bahasa campuran, dan emoji menuntut pemahaman makna, jadi bukan sekadar pencocokan kata. | Model instruction tuned, bukan model base. |
| Bahasa Indonesia | **Wajib.** Banyak slang seperti "omon2", "ngibulin", "buzzer", "gebrakan", dan "babat". | Utamakan model dengan dukungan multilingual yang kuat. |
| Klasifikasi atau generasi | **Keduanya.** Output berupa label dan alasan singkat. | Model generative dengan fine tuning instruction. |
| Format output | **Ya, JSON ketat** berisi `sentiment` dan `reason` supaya bisa diparse otomatis oleh batch runner. | Instruction following dan JSON mode. |
| Inference lokal | **Ya.** RAM 16 GB dan **tanpa GPU NVIDIA**, data komentar sensitif secara politis, dan tim ingin menghindari API key serta biaya. | Model kecil maksimal 4B yang terkuantisasi dan inference lewat Ollama di CPU. |

Kriteria akhir yang dipakai adalah instruction following yang baik, pemahaman Bahasa Indonesia
yang baik, footprint maksimal 2,5 GB saat terkuantisasi, lisensi yang bisa diterima untuk
keperluan akademik, ketersediaan di Ollama, dan stabilitas di CPU 16 GB.

## 3. Kandidat Model dan Perbandingan

| Aspek | **Qwen2.5-3B-Instruct** yang terpilih | Llama 3.2 3B Instruct | Gemma 3 4B IT |
|---|---|---|---|
| Parameter | 3,09 B dengan 2,77 B non embedding | 3,21 B | 4 B dan 417 M vision encoder |
| Context window | 32K token | 128K token | 128K token |
| Instruction following | Sangat baik karena Qwen2.5-Instruct dioptimalkan untuk chat dan JSON | Baik dengan IFEval sekitar 77 | Sangat baik berkat post training distillation |
| Dukungan Bahasa Indonesia | **Baik** karena multilingual dengan lebih dari 29 bahasa dan slang umum dipahami | Cukup karena hanya 8 bahasa resmi dan Indonesia di luar daftar resmi | **Baik** dengan sekitar 140 bahasa |
| Memori Q4_K_M | sekitar 1,9 GB bobot atau 2,2 sampai 3,2 GB termasuk KV | sekitar 1,9 sampai 2,0 GB bobot atau 3,2 GB termasuk KV pada konteks 8K | sekitar 2,4 sampai 2,6 GB bobot atau 3,6 GB termasuk KV |
| Kebutuhan RAM atau VRAM | CPU 16 GB sangat cukup | CPU 16 GB sangat cukup | CPU 16 GB cukup tetapi lebih berat |
| Lisensi | Qwen Research License yang memperbolehkan riset dan edukasi, tetapi **bukan** Apache-2.0 untuk ukuran 3B | Llama 3.2 Community License yang bersifat custom dan memakai AUP | Gemma Terms of Use yang lebih restriktif untuk redistribusi |
| Ketersediaan inference | Ollama `qwen2.5:3b` dan HF Transformers | Ollama `llama3.2` | Ollama `gemma3:4b` dan HF Transformers |
| Catatan | Paling seimbang untuk tugas ini | Sudah terpasang di environment sehingga jadi fallback praktis | Multimodal yang tidak dipakai sehingga boros |

Catatan lisensi, bila diperlukan lisensi permissive penuh maka gunakan **Qwen2.5-1,5B-Instruct**
berlisensi Apache-2.0 sebagai pengganti, meskipun kualitasnya turun sedikit.

## 4. Model Terpilih dan Justifikasinya

Model utama adalah **qwen2.5:3b**, yaitu Qwen2.5-3B-Instruct dengan kuantisasi Q4_K_M lewat Ollama.

Alasan pemilihannya adalah sebagai berikut.

1. **Keseimbangan ukuran dan kemampuan.** Ukuran 3B cukup untuk memahami sarkasme dan slang Indonesia, tetapi bobot Q4-nya hanya sekitar 2 GB sehingga nyaman di CPU 16 GB tanpa GPU.
2. **Instruction following dan JSON.** Keluarga Qwen2.5-Instruct stabil mengikuti format JSON dan ini krusial karena ketiga prompt meminta `{"sentiment", "reason"}`.
3. **Multilingual.** Model ini lebih andal daripada Llama 3.2 3B untuk Bahasa Indonesia yang bercampur slang dan emoji.
4. **Ekonomis dan privat.** Model berjalan lokal, tanpa API key, tanpa biaya per token, dan data tidak keluar dari mesin.
5. **Operasional sederhana.** Ollama menangani quantization GGUF dan server inference, jadi Python cukup memakai `requests`.
6. **Fallback tersedia.** `llama3.2:3b` sudah terpasang di environment dan dipakai otomatis oleh `resolve_model()` bila `qwen2.5:3b` belum selesai di-pull, sehingga smoke test tetap bisa dijalankan.

Perbandingan singkat dengan kandidat lain adalah sebagai berikut.

- **Dibanding Llama 3.2 3B**, ukurannya mirip, tetapi Llama tidak secara resmi mendukung Bahasa Indonesia dan lisensinya lebih restriktif, jadi Llama dipertahankan sebagai backup.
- **Dibanding Gemma 3 4B**, Gemma lebih kuat di multilingual dan multimodal, tetapi ukuran 4B dengan vision encoder lebih berat di CPU dan lisensinya lebih membatasi, sedangkan kemampuan vision tidak dibutuhkan tugas ini.

## 5. Metode Inference

| Metode | Kelebihan | Kekurangan | Keputusan |
|---|---|---|---|
| Hugging Face Transformers | Kontrol penuh dan mudah di fine tune | Perlu `torch` dan sekitar 7,4 GB pada 16 bit atau setup quantization tambahan, lalu CPU lebih lambat | Tidak dipilih |
| **Ollama dengan REST API lokal** | GGUF terkuantisasi siap pakai, ringan di CPU, ganti model cukup dengan `ollama pull`, Python hanya butuh `requests`, dan tetap offline serta privat | Perlu proses server Ollama berjalan dan kontrol internal lebih terbatas | **Dipilih** |
| API provider | Tidak butuh hardware lokal | Perlu API key dan internet, berbayar, dan data komentar keluar dari lokal | Tidak dipilih |

Alasan memilih Ollama adalah kesesuaiannya dengan hardware yang tersedia, yaitu CPU saja dengan RAM 16 GB. Python tidak memerlukan dependency GPU seperti `torch` atau CUDA, dan kontrak antara Python dan model menjadi sangat sederhana. Python mengirim `POST http://127.0.0.1:11434/api/generate` dengan payload JSON dan menerima respons `{"response": "..."}`.

## 6. Konfigurasi Parameter Inference

```python
MODEL_CONFIG = {
    "temperature": 0.2,
    "top_k": 40,
    "top_p": 0.9,
    "max_new_tokens": 256,
    "seed": 42,
}
# Request Ollama memakai stream false, format json, dan opsi di atas.
```

| Parameter | Nilai | Fungsi dan alasan |
|---|---|---|
| `temperature` | **0,2** | Nilai rendah sehingga hampir deterministik. Klasifikasi tidak ingin kreativitas berlebih dan eksperimen menjadi lebih reproducible. |
| `top_k` | **40** | Membatasi kandidat menjadi 40 token teratas yang merupakan default Ollama, sehingga token yang tidak relevan terbuang. |
| `top_p` | **0,9** | Nucleus sampling yang hanya mengambil token dengan massa kumulatif 90 persen dan membuang ekor distribusi. |
| `max_new_tokens` | **256** | Output hanya JSON singkat berupa label dan alasan, jadi cukup untuk komentar sepanjang apa pun dan menghemat waktu di CPU. |
| `seed` | **42** | Seed tetap supaya perbandingan zero shot, few shot, dan role based menjadi adil serta bisa diulang. |
| `format=json` | aktif | Memaksa Ollama menghasilkan JSON valid sehingga `json.loads()` di batch runner tidak gagal. |
| `stream=false` | aktif | Respons diterima sekaligus sehingga lebih mudah diparse. |

Eksperimen lanjutan bisa membandingkan temperature 0,2 dan 0,7, tetapi untuk evaluasi akurasi nilai rendah lebih disarankan.

## 7. Kelebihan dan Keterbatasan

**Kelebihan**

- Berjalan sepenuhnya lokal sehingga privat, gratis, dan tidak bergantung internet setelah model ter-download.
- Output JSON terstruktur dan valid sehingga integrasi dengan batch runner menjadi mudah.
- Reproducible karena memakai seed tetap, temperature rendah, dan jumlah token tetap.
- Mudah diganti hanya dengan environment variable `OLLAMA_MODEL`.

**Keterbatasan**

- Model 3B masih bisa salah membaca sarkasme halus atau komentar sangat panjang, jadi akurasinya belum sekelas model 7B atau 8B.
- Inference di CPU lebih lambat daripada GPU, kurang lebih beberapa token per detik, dan 171 generasi dari 57 komentar dikali 3 prompt butuh waktu.
- `suggested_label` di dataset **bukan ground truth** sehingga evaluasi akurasi harus memakai label hasil verifikasi manusia sesuai `dataset_analysis.txt`.
- Lisensi Qwen2.5-3B bukan Apache-2.0 dan untuk penggunaan komersial perlu memeriksa Qwen License, sedangkan alternatifnya adalah Qwen2.5-1,5B Apache-2.0.
- `format=json` kadang memotong alasan bila `max_new_tokens` terlalu kecil, jadi naikkan ke 512 bila diperlukan.

## 8. Bukti Smoke Test

Bukti lengkap ada di `results/smoke_test_output.txt` yang berisi tiga variasi prompt yang dijalankan satu per satu.

```
Host yang dipakai adalah http://127.0.0.1:11434
Model yang dipakai adalah qwen2.5:3b
Prompt yang dipakai adalah zero_shot.txt
Query nomor 1 adalah "Prabowo selama ini pura pura bodoh, aslinya sekarang muncul ❤"
Respons model berupa JSON dengan sentiment negative dan alasan yang menyebut sindiran
Smoke test berhasil karena model dimuat, input diterima, prompt diproses, respons berupa string JSON valid, dan tidak ada error

Prompt few_shot.txt pada query nomor 2 menghasilkan sentiment positive dan berhasil
Prompt role_based.txt pada query nomor 3 menghasilkan sentiment positive dan berhasil
```

Pemeriksaan yang dilakukan mencakup model yang berhasil dimuat, satu query yang diterima,
prompt yang diproses, respons berupa `str` dan JSON valid berisi field `sentiment` serta `reason`,
dan tidak adanya error.

Catatan evaluasi yang penting, pada Query nomor 1 model memprediksi `negative` karena terbaca
sebagai sindiran "pura pura bodoh", sedangkan `suggested_label`-nya adalah `positive`. Hal ini
membuktikan bahwa `suggested_label` **tidak bisa dijadikan ground truth** tanpa verifikasi
manusia, sesuai dengan catatan di `dataset_analysis.txt`.
