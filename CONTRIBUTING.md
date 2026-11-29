# Panduan Kontribusi untuk Tim Group 3

Proyek ini dikerjakan Group 3 untuk tugas TK1-W2-S3-R0. Panduan ini membantu teman satu tim menambahkan kode atau dokumen lewat pull request tanpa mengganggu branch utama.

## Sebelum mulai

- Pastikan Git dan Python 3.13 sudah terpasang.
- Minta akses collaborator lewat halaman Settings lalu Collaborators di GitHub. Bila tidak diberi akses, gunakan fork.
- Baca `README.md` dan `docs/INTEGRATION_CONTRACT.md` lebih dulu.

## Kalau sudah menjadi collaborator

```powershell
git clone https://github.com/rakhisyudha/FoundationModel.git
cd FoundationModel
git checkout -b feat/run-experiment
```

Kerjakan file yang menjadi bagianmu, lalu simpan perubahan dengan perintah berikut.

```powershell
git add run_experiment.py
git commit -m "feat(runner): add batch experiment runner"
git push -u origin feat/run-experiment
```

## Kalau memakai fork

Klik tombol Fork di GitHub lalu jalankan perintah berikut.

```powershell
git clone https://github.com/<username-anda>/FoundationModel.git
cd FoundationModel
git remote add upstream https://github.com/rakhisyudha/FoundationModel.git
git checkout -b feat/run-experiment
```

Setelah commit, push ke fork kamu dengan `git push -u origin feat/run-experiment`.

## Membuat pull request

1. Buka GitHub lalu pilih Pull requests dan New pull request.
2. Pilih branch `main` dari `rakhisyudha/FoundationModel` sebagai base.
3. Pilih branch `feat/run-experiment` dari branch atau fork kamu sebagai compare.
4. Tulis deskripsi singkat tentang perubahan dan sebutkan bagian tugas yang dikerjakan.
5. Klik Create pull request lalu tunggu review dari tim.

## Kontrak yang harus dipakai

`run_experiment.py` memanggil fungsi berikut dari `model.py`.

```python
from model import generate_response

response = generate_response(
    query=comment["query"],
    prompt=prompt_template,
    temperature=0.2,
    top_k=40,
    top_p=0.9,
    max_new_tokens=256,
)
result = json.loads(response)
```

Fungsi tersebut mengembalikan `str` berupa JSON dengan field `sentiment` dan `reason`. Jangan memanggil `.format()` pada template prompt karena template memuat kurung kurawal milik JSON.

Penjelasan lengkap ada di `docs/INTEGRATION_CONTRACT.md`, sedangkan alasan pemilihan model ada di `docs/MODEL_SELECTION.md`.

## Aturan kecil

- Jangan push langsung ke `main`.
- Jalankan `git pull` sebelum mulai kerja supaya tidak tertinggal commit teman.
- Pakai pesan commit semantic dengan tipe dan scope, misalnya `feat(runner): add batch experiment runner`, `docs: update guide`, atau `fix: handle timeout`.
- Simpan hasil eksperimen di folder `results`.
