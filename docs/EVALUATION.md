# Eksperimen dan Evaluasi Tiga Variasi Prompt

## 1. Ringkasan

Eksperimen membandingkan prompt **zero-shot**, **few-shot**, dan **role-based** untuk klasifikasi sentimen 57 komentar YouTube berbahasa Indonesia. Setiap komentar diproses dengan ketiga prompt sehingga diperoleh **171 respons nyata** dari `qwen2.5:3b` melalui Ollama.

Seluruh respons berhasil diproses, memiliki JSON valid, label yang dikenali, dan alasan tidak kosong. Dengan demikian, tingkat keberhasilan teknis adalah **171/171 (100%)**. Keberhasilan teknis ini tidak berarti semua klasifikasi benar. Berdasarkan label referensi awal, role-based memperoleh hasil tertinggi, yaitu **40/57 exact match (70,18%)** dan **macro-F1 68,66%**. Zero-shot dan few-shot sama-sama memperoleh 37/57 exact match (64,91%), tetapi few-shot memiliki macro-F1 sedikit lebih tinggi dan rata-rata latency lebih rendah.

Role-based merupakan pilihan paling baik **pada eksperimen ini**, dengan keunggulan 3 komentar atau 5,27 poin persentase exact match atas dua prompt lain. Perbedaan tersebut masih kecil dan label referensi belum diverifikasi manusia, sehingga kesimpulan tidak boleh digeneralisasi sebagai bukti bahwa role-based selalu unggul.

## 2. Metodologi

### 2.1 Konfigurasi eksperimen

| Komponen | Konfigurasi |
|---|---|
| Dataset | `data/input.json`, 57 komentar |
| Prompt | `zero_shot.txt`, `few_shot.txt`, `role_based.txt` |
| Jumlah inferensi | 57 x 3 = 171 |
| Model | `qwen2.5:3b` |
| Digest model | `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` |
| Backend | Ollama 0.40.19, server lokal |
| Temperature | 0,2 |
| Top-k | 40 |
| Top-p | 0,9 |
| Maksimum token baru | 256 |
| Seed | 42 |
| Perangkat evaluasi | Apple M1 Pro, RAM 32 GB, macOS 26.7.3 |

Eksperimen final dijalankan dengan `run_experiment.py` dari branch `origin/feat/run-experiment` milik bagian nomor 3, termasuk warm-up bawaan runner. Latency diukur dengan `time.perf_counter()` di sekeliling pemanggilan `generate_response` dan disimpan pada field `latency_sec`. Nilai ini mencakup resolusi model dan request HTTP ke Ollama, bukan hanya waktu generasi token. Checkpoint ditulis setelah setiap inferensi. Batch penuh selesai dalam **264,3 detik**, di luar warm-up.

### 2.2 Label referensi

`ground_truth` pada dataset asli masih kosong. Oleh karena itu, `suggested_label` dari model RoBERTa **tidak digunakan sebagai ground truth atau akurasi**. Perbandingan terhadap field tersebut hanya disebut *agreement*.

Untuk evaluasi awal, dibuat `evaluation/reference_labels.csv` dengan pedoman berikut:

- **positive**: dukungan, apresiasi, doa, atau kepuasan yang dominan.
- **negative**: kritik, penolakan, kekecewaan, hinaan, atau ejekan yang dominan.
- **neutral**: pernyataan informatif, saran tanpa evaluasi eksplisit, atau komentar yang terlalu ambigu tanpa konteks.
- Pada komentar dengan beberapa target, penilaian mengikuti sentimen dominan terhadap subjek utama dan diberi catatan anotasi.

Distribusi referensi adalah 25 negative, 10 neutral, dan 22 positive. Label ini merupakan **anotasi awal berbantuan AI oleh satu annotator dan belum diverifikasi manusia**. Exact match dan F1 dalam dokumen ini karena itu bukan akurasi final. Review minimal dua annotator manusia dan adjudikasi perbedaan label tetap diperlukan.

### 2.3 Metrik

- **Success rate**: proporsi respons tanpa error inference, JSON, schema, maupun label.
- **Exact match**: jumlah prediksi yang sama dengan label referensi dibagi 57.
- **Precision, recall, dan F1 per kelas**: mengukur kualitas tiap kelas; macro-F1 merata-ratakan F1 ketiga kelas tanpa mempertimbangkan jumlah anggota kelas.
- **Latency**: mean, median, persentil ke-95 metode nearest-rank, minimum, dan maksimum dalam detik.
- **Agreement antarprompt**: proporsi pasangan prompt yang memberi label sama.
- **Agreement dengan `suggested_label`**: perbandingan tambahan, bukan pengukuran kebenaran.

Perhitungan lengkap tersedia di `results/summary.json`, sedangkan penilaian setiap respons tersedia di `results/evaluation.csv`.

## 3. Hasil Kualitas Output

### 3.1 Perbandingan utama

| Metrik | Zero-shot | Few-shot | Role-based |
|---|---:|---:|---:|
| Respons valid | 57/57 | 57/57 | 57/57 |
| Exact match | 37/57 | 37/57 | **40/57** |
| Exact match (%) | 64,91 | 64,91 | **70,18** |
| Macro-precision (%) | 64,95 | **70,33** | 69,84 |
| Macro-recall (%) | 67,33 | 69,70 | **72,24** |
| Macro-F1 (%) | 63,65 | 64,34 | **68,66** |
| Agreement dengan suggested label (%) | 59,65 | 61,40 | 61,40 |

Role-based unggul pada exact match, macro-recall, dan macro-F1. Few-shot memiliki macro-precision tertinggi, tetapi lebih sering memilih neutral. Zero-shot menghasilkan alasan yang relatif lebih panjang, tetapi panjang alasan tidak berbanding lurus dengan ketepatan label.

Perbandingan berpasangan menunjukkan role-based mengungguli zero-shot pada 6 komentar dan kalah pada 3 komentar. Terhadap few-shot, role-based unggul pada 7 komentar dan kalah pada 4 komentar. Hasil ini memperlihatkan bahwa keunggulan role-based tidak konsisten pada setiap komentar.

### 3.2 Performa per kelas

| Prompt | Negative recall / F1 | Neutral recall / F1 | Positive recall / F1 |
|---|---:|---:|---:|
| Zero-shot | 72,00 / 70,59 | 80,00 / 59,26 | 50,00 / 61,11 |
| Few-shot | 60,00 / 73,17 | **90,00** / 51,43 | 59,09 / 68,42 |
| Role-based | 64,00 / **74,42** | 80,00 / 57,14 | **72,73 / 74,42** |

Semua angka pada tabel adalah persen. Temuan pentingnya adalah:

1. **Zero-shot paling lemah menangkap positive.** Recall positive hanya 50%; 11 dari 22 komentar positive tidak dikenali. Model cenderung menangkap kata kritik tanpa memahami maksud dukungan secara keseluruhan.
2. **Few-shot terlalu sering memilih neutral.** Model menghasilkan 25 label neutral, sedangkan referensi hanya memiliki 10. Recall neutral memang 90%, tetapi precision neutral hanya 36%. Sebanyak 8 komentar negative dan 8 komentar positive diprediksi neutral.
3. **Role-based paling seimbang.** Recall positive meningkat menjadi 72,73% dan F1 positive menjadi 74,42%. Distribusi prediksinya (18 negative, 18 neutral, 21 positive) juga lebih dekat ke distribusi referensi daripada dua prompt lain. Namun, precision neutral masih rendah, yaitu 44,44%.

## 4. Latency

| Prompt | Mean (s) | Median (s) | P95 (s) | Minimum (s) | Maksimum (s) |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 1,8113 | 1,7690 | 2,5630 | **0,7510** | 3,5510 |
| Few-shot | **1,3953** | 1,3680 | **1,9910** | 0,8320 | **2,8400** |
| Role-based | 1,4159 | **1,2960** | 2,3600 | 0,8160 | 3,5950 |
| Keseluruhan | 1,5408 | 1,4780 | 2,4710 | 0,7510 | 3,5950 |

Few-shot memiliki mean dan P95 terbaik, sedangkan role-based memiliki median tercepat. Selisih mean few-shot dan role-based hanya sekitar 0,021 detik sehingga tidak cukup untuk menyatakan salah satu selalu lebih cepat. Zero-shot sekitar 29,8% lebih lambat daripada few-shot berdasarkan mean pada run ini.

Komentar ID 13, yang merupakan input terpanjang (2.618 karakter), menyebabkan latency maksimum untuk zero-shot dan role-based serta latency maksimum few-shot. Ini menunjukkan bahwa panjang input dapat memengaruhi waktu pemrosesan. Namun, latency juga dipengaruhi panjang alasan, caching, kondisi perangkat, dan scheduling Ollama. Satu run lokal tidak cukup untuk memisahkan faktor-faktor tersebut.

## 5. Konsistensi Antarprompt

| Pasangan prompt | Label sama | Agreement |
|---|---:|---:|
| Zero-shot vs few-shot | 42/57 | 73,68% |
| Zero-shot vs role-based | 47/57 | **82,46%** |
| Few-shot vs role-based | 43/57 | 75,44% |

Ketiga prompt memberikan label yang sama pada **38/57 komentar (66,67%)**. Pada 19 komentar lain terdapat perbedaan label. Artinya, variasi instruksi cukup berpengaruh terhadap output walaupun model, seed, dan parameter generasi dibuat sama. Agreement yang tinggi juga tidak otomatis berarti benar: ketiga prompt sama-sama salah pada beberapa komentar, termasuk ID 14, 24, 26, 29, 31, 40, 48, 49, 52, dan 53.

## 6. Analisis Error dan Kualitas Alasan

### 6.1 Error teknis

Tidak ditemukan `inference_error`, `invalid_json`, `invalid_schema`, atau `invalid_label`; seluruh 171 respons berstatus `success`. Format JSON pada Ollama dan validasi per item di runner bekerja dengan baik pada run ini. Hasil tersebut tidak menjamin bebas error pada perangkat, model, atau prompt lain.

### 6.2 Error semantik

Jumlah prediksi yang tidak sesuai referensi adalah 20 untuk zero-shot, 20 untuk few-shot, dan 17 untuk role-based. Pola utamanya adalah:

- **Sarkasme dan pembalikan maksud.** Pada ID 1, “pura pura bodoh” dan emoji hati sebenarnya menyiratkan dukungan. Zero-shot dan few-shot berfokus pada kata “bodoh” sehingga memilih negative; role-based memilih positive.
- **Balasan tanpa konteks percakapan.** ID 21 (“Sejak kapan dia bodoh 😂”) dan ID 22 memerlukan konteks komentar yang dibalas. Ketiga prompt gagal mengenali pembelaan pada kedua kasus tersebut.
- **Sentimen campuran dan beberapa target.** ID 4 memuat dukungan kepada Prabowo sekaligus kemarahan kepada target lain. Zero-shot memilih negative, sedangkan few-shot dan role-based menangkap dukungan dominan.
- **Sindiran.** ID 56 menyindir lawan bicara dengan “KLO kau pinter nyalon bupati”. Zero-shot memilih negative sesuai referensi, sedangkan few-shot dan role-based menafsirkannya sebagai dukungan positif.
- **Emoji.** Pada ID 52, ketiga prompt memilih positive walaupun rangkaian emoji badut dan tertawaan menunjukkan ejekan dalam referensi. Alasan zero-shot menyebut emoji 🌎 dan few-shot menyebut 🌟 yang tidak ada pada input. Ini merupakan **halusinasi dalam alasan**, bukan error JSON.
- **Komentar sangat pendek atau ambigu.** ID 14 (“Prabowo seumur hidup presiden”) tidak dikenali sebagai dukungan oleh ketiga prompt. Alasan zero-shot dan role-based membentuk interpretasi negatif yang tidak didukung teks.
- **Teks panjang.** Pada ID 13, zero-shot dan role-based mempertahankan sentimen positive, sedangkan few-shot memilih neutral karena berfokus pada nasihat keagamaan dan melewatkan apresiasi di awal komentar.
- **Kualitas alasan tidak selalu sejalan dengan label.** Beberapa respons dengan label yang kebetulan sesuai tetap memiliki penjelasan yang kurang tepat. Sebaliknya, alasan yang terdengar meyakinkan dapat membenarkan label yang salah. Karena itu, JSON valid dan alasan tidak kosong hanya menilai kepatuhan format, bukan kebenaran penjelasan.

## 7. Keterbatasan

1. Dataset kecil, berasal dari satu video politik, dan hanya memuat 57 komentar populer; hasil tidak mewakili seluruh bahasa Indonesia atau topik lain.
2. Label referensi belum diverifikasi manusia dan beberapa komentar memang ambigu. Perbedaan penafsir dapat mengubah exact match dan F1.
3. Hanya satu model berukuran 3B, satu kumpulan parameter, dan satu run per prompt yang diuji. Pengaruh randomness dan variasi antar-run belum diukur.
4. Perbedaan 3 dari 57 komentar tidak cukup untuk klaim keunggulan umum; tidak dilakukan uji signifikansi atau interval kepercayaan.
5. Latency spesifik pada Apple M1 Pro dan kondisi server lokal saat eksperimen. Hasil tidak dapat langsung dipindahkan ke GPU, cloud, atau perangkat lain.
6. Evaluasi kualitas alasan dilakukan secara kualitatif pada contoh kegagalan dan ketidaksepakatan; belum ada skor manusia menyeluruh untuk relevansi dan kesetiaan alasan terhadap input.
7. Agreement dengan `suggested_label` hanya sekitar 60–61%, tetapi ketidakcocokan tersebut tidak membuktikan pihak mana yang benar karena kedua sumber label sama-sama dapat keliru.

## 8. Kesimpulan dan Rekomendasi

Ketiga prompt sama-sama andal secara teknis pada eksperimen ini, tetapi berbeda dalam kualitas semantik dan latency. **Role-based direkomendasikan sebagai baseline berikutnya** karena mencapai exact match dan macro-F1 tertinggi dengan median latency tercepat. Few-shot menjadi alternatif ketika mean dan P95 latency lebih diprioritaskan. Zero-shot tidak unggul pada exact match, macro-F1, maupun latency pada run ini.

Sebelum laporan akhir, label referensi perlu ditinjau manusia. Eksperimen lanjutan sebaiknya menambahkan contoh few-shot untuk sarkasme, emoji, komentar balasan, dan sentimen campuran; memperjelas definisi sentimen dominan/target; mengulang run untuk mengukur variabilitas; serta menggunakan dataset yang lebih besar dan beragam.

## 9. Reproduksi dan Artefak

```bash
python run_experiment.py
python evaluate_results.py
```

- `results/output.json`: 171 respons mentah, latency, prompt type, status, dan error.
- `results/summary.json`: seluruh metrik numerik, confusion matrix, dan agreement.
- `results/evaluation.csv`: label referensi dan hasil evaluasi per item.
- `evaluation/reference_labels.csv`: anotasi awal beserta catatan tiap komentar.
- `run_experiment.py`: batch runner dengan checkpoint dan resume.
- `evaluate_results.py`: perhitungan ulang metrik dari output nyata.
