# Maternal Health Risk — DT, RF, SVM, KNN, ANN + Algoritma Genetika

Final Project Kecerdasan Komputasional B, Kelompok 5.

Membandingkan 5 model (DT, RF, SVM, KNN, ANN) dengan parameter Default dan Algoritma Genetika (GA) untuk memprediksi risiko kesehatan ibu hamil. Grid Search dipakai sebagai **baseline** untuk menilai apakah GA berhasil. Eksperimen diulang pada 4 rasio split dan 2 skenario data, lalu diuji secara statistik.

## Struktur

```
common.py                 kode bersama (data, pipeline, Grid Search, GA, evaluasi, uji statistik)
data_preparation.ipynb    cek data: nilai tidak valid, outlier, duplikat, ukuran split
split_90_10/
  skenario_A.ipynb        data asli (duplikat dibiarkan): Default, GA, Grid Search (baseline), uji statistik
  skenario_B.ipynb        tanpa duplikat (isi sama)
  hasil_A/  hasil_B/      CSV hasil tiap notebook
split_80_20/  split_70_30/  split_60_40/   (isi sama)
ringkasan.ipynb           perbandingan semua split dan skenario
s1_reproduksi.ipynb       S1: reproduksi Setiawan et al. (DT, RF; Default, Grid; tanpa SMOTE; 80:20 dan 75:25)
  hasil_s1/               CSV hasil S1
pso.ipynb                 perbandingan tambahan PSO vs GA (subbab 4.6 paper; GA dibaca dari hasil_*)
  hasil_pso/              CSV hasil PSO
data/raw/                 dataset UCI Maternal Health Risk
```

Dataset: [UCI Maternal Health Risk](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) (CC BY 4.0).

## Cara menjalankan

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Buka notebook di VS Code (kernel `.venv`) atau Jupyter (`pip install jupyter`), lalu **Run All**.

Urutan:
1. `data_preparation.ipynb` (opsional).
2. `split_*/skenario_A.ipynb` dan `skenario_B.ipynb`, bebas urutannya. Tiap notebook berdiri sendiri.
3. `ringkasan.ipynb` setelah kedelapan notebook selesai.
4. `s1_reproduksi.ipynb` (berdiri sendiri, sekitar 1 menit).
5. `pso.ipynb` (opsional, setelah kedelapan notebook selesai karena membaca hasil GA).

Satu notebook butuh sekitar 1–3 menit. Jalankan satu per satu: tiap notebook sudah memakai semua core CPU. Semua seed = 42, jadi hasilnya selalu sama.
