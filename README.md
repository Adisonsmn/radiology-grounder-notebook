# Radiology Report Grounder · PadChest-GR × Grounding DINO

Proyek akhir mata kuliah Computer Vision (track **Visual Grounding**). Masukannya satu gambar rontgen dada dan satu kalimat temuan dari laporan radiologi, misalnya *"left pleural effusion"*. Model menandai lokasi temuan itu dengan bounding box, atau menjawab **"tidak ditemukan"** bila temuannya tidak ada di gambar.

Repo ini berisi semua notebook dan script yang dipakai untuk membuat model. Aplikasi web ada di folder terpisah (`radiology-grounder-webapp`).

## Ringkasan metode

1. **Data → query grounding.** Kalimat temuan PadChest-GR dipasangkan dengan box-nya (query positif). Ada tiga jenis query negatif:
   - `neg_side`: kata kiri↔kanan ditukar,
   - `neg_other`: kalimat dari pasien lain,
   - `neg_report`: temuan yang tidak ada di laporan pasien itu.

   Split dibuat per pasien.
2. **Fine-tune Grounding DINO Swin-T.** Loss Hungarian + focal token + L1 + GIoU, ditambah aux loss dan encoder loss. Augmentasi flip ikut menukar kata left/right. Fase 1: 5 epoch. Fase 2: epoch 6–10 dengan negatif yang lebih berat dan LR cosine.
3. **Kalibrasi dua ambang di validasi.** `τ_p` (keberadaan, Youden J) memutuskan "ditemukan / tidak". `τ_b` (skor box, F1 tertinggi) memilih box yang ditampilkan.
4. **E1 · gating sisi.** Diagnostik menunjukkan model mengabaikan kata kiri/kanan. Karena itu, skor box yang berada di sisi gambar yang salah dikurangi (soft, α = 0,3). Kiri pasien = kanan gambar.
5. **V2 · verifier halusinasi.** `keberadaan_baru = keberadaan_E1 × v^β`, dengan `v` dari BioViL yang di-fine-tune. Box tidak berubah; yang berubah hanya keputusan "ditemukan / tidak".

Semua pemilihan varian, β, dan ambang dilakukan di **val**. Kriteria seleksinya ½·(AP50 + AUROC). **Test** hanya dipakai untuk melaporkan hasil.

## Hasil (split test)

| Metrik | Swin-T FT (epoch 10) | + E1 gating sisi | + V1 BiomedCLIP | + V2 BioViL FT |
|---|---|---|---|---|
| AP50 | 0,467 | 0,477 | 0,477 | 0,477 |
| Acc@1 | 0,528 | 0,544 | 0,544 | 0,544 |
| F1 | 0,405 | 0,436 | 0,448 | 0,462 |
| AUROC | 0,810 | 0,854 | 0,871 | 0,893 |
| N-Acc `neg_side` | 0,314 | 0,818 | 0,841 | 0,860 |
| N-Acc `neg_other` | – | 0,473 | 0,577 | 0,682 |
| Halusinasi (negatif ditemukan) | – | 396 | 322 | 255 |

Pada tes tukar kiri↔kanan, proporsi kalimat yang ditukar dan tetap menandai lesi asli turun dari 0,333 menjadi 0,053 setelah E1 (uji binomial p = 4,5e-20). Angka lengkap, termasuk mIoU, N-Acc per jenis negatif, dan akurasi abstain, dihitung ulang oleh `eval_v2_lengkap.py`.

## Isi repo

| File | Fungsi |
|---|---|
| `radiology_grounder.ipynb` | Notebook utama end-to-end: data, EDA, anotasi & split, dataset, metrik, baseline zero-shot, training, kalibrasi, evaluasi test, export, demo Gradio |
| `radiology_grounder_lanjutan.ipynb` | Fase 2: lanjut Swin-T dari epoch 5 ke 10, evaluasi akhir, bootstrap CI, uji binomial, baseline prior anatomi, export |
| `lanjutan_20261202_1430.ipynb` | Hasil eksekusi fase 2 di Modal, lengkap dengan output |
| `cek_kiri_kanan_A.ipynb` | Cek data & input: label sisi vs posisi box, tokenisasi left/right, konsistensi flip |
| `cek_kiri_kanan_BC.ipynb` | Cek perilaku model terhadap kata sisi, termasuk probabilitas per token (butuh GPU) |
| `e1_gating_sisi.ipynb` | E1: gating sisi tanpa training (CPU) |
| `v1_verifier_biomedclip.ipynb` | V1: verifier halusinasi berbasis BiomedCLIP |
| `v2_cari_verifier.ipynb` | V2: membandingkan kandidat verifier (τ_p per kategori, torchxrayvision, CTR, BioViL zero-shot / MLP / fine-tune) |
| `eval_v2_lengkap.py` / `.ipynb` | Evaluasi lengkap E1 & V2 di test (CPU), dengan cek kesesuaian terhadap angka acuan |
| `modal_train.py` | Menjalankan sel-sel `radiology_grounder.ipynb` di GPU Modal (stage `smoke`, `train`, `eval`) |
| `modal_run.py` | Menjalankan `radiology_grounder_lanjutan.ipynb` di Modal dengan papermill |
| `launcher.ipynb` | Catatan perintah Colab untuk mengelola Modal Volume dan menyalin hasil ke Drive |

## Data

Dataset **PadChest-GR (BIMCV)** hanya untuk riset/non-komersial. Dataset ini **tidak** disertakan di repo dan tidak boleh disebarkan. Notebook mengharapkan folder `padchest_gr/` di Google Drive (`/content/drive/MyDrive/padchest_gr`) atau di Modal Volume `padchest-gr`:

```
padchest_gr/
├── images_1024.tar      # gambar PNG 1024 px, diekstrak ke disk lokal tiap sesi
├── meta/                # metadata & anotasi asli PadChest-GR
└── work/                # semua hasil, dibuat oleh notebook
    ├── ann/             # query grounding (parquet)
    ├── preds/           # prediksi per model & split (pkl)
    ├── ckpt/<varian>/   # last.pt, best_model.pt, history.json, DONE
    ├── results/         # ambang & tabel metrik (json/csv)
    ├── figures/         # grafik untuk laporan
    └── export/          # model & verifier siap pakai untuk aplikasi
```

## Cara menjalankan

### Google Colab

1. Buka `radiology_grounder.ipynb` dengan runtime **A100 GPU**.
2. Atur `RUN` / `FORCE` di sel 0.3, lalu jalankan dari atas. Langkah berat menyimpan hasilnya ke `work/` dan dilewati bila hasilnya sudah ada. Training otomatis lanjut dari `last.pt` bila sesi terputus.
3. Notebook eksperimen (E1, V1, V2, cek kiri/kanan, evaluasi V2) cukup dijalankan sesuai urutan di tabel di atas. Kebutuhan runtime (CPU / T4 / L4) tertulis di sel pertama tiap notebook.

### Modal

```bash
pip install modal
python -m modal setup
python -m modal volume create padchest-gr
python -m modal volume put padchest-gr "<folder lokal>/padchest_gr" /padchest_gr

python -m modal run modal_train.py --stage smoke --variant base           # cek memori & perkiraan biaya per epoch
python -m modal run --detach modal_train.py --stage train --variant base  # training (laptop boleh dimatikan)
python -m modal run modal_train.py --stage eval                           # kalibrasi + test + export

python -m modal volume get padchest-gr /padchest_gr/work/results ./results
```

Untuk mengganti GPU (default A100-80GB), set variabel lingkungan `GPU`, misalnya `$env:GPU="H100"` di PowerShell. Opsi lain: `--epochs`, `--bs`, `--accum`, `--neg`, `--mix`, `--textlayers`, `--override`.

## Lingkungan

Python 3.12, PyTorch, `transformers==4.57.6` (versi yang dipakai saat training; gunakan versi yang sama saat memuat checkpoint), `timm`, `scipy`, `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `gradio`. Notebook verifier juga memakai `open_clip_torch` (BiomedCLIP), `hi-ml-multimodal` (BioViL), dan `torchxrayvision`.
