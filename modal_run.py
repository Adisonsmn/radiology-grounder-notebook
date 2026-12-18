"""Jalankan radiology_grounder_lanjutan.ipynb di Modal (GPU A100 40 GB).

Persiapan (sekali):
    pip install modal && modal setup
    modal volume create padchest-gr
    modal volume put padchest-gr <path>/padchest_gr/images_1024.tar /padchest_gr/images_1024.tar
    modal volume put padchest-gr <path>/padchest_gr/work /padchest_gr/work

Pakai:
    modal run modal_run.py::check          # ±2 menit: cek GPU, file, dan posisi checkpoint
    modal run --detach modal_run.py::run   # training epoch 6–10 + evaluasi + export (±2 jam)

Ambil hasil:
    modal volume get padchest-gr /padchest_gr/work ./work_modal
"""
import os
import subprocess
import time

import modal

NB = "radiology_grounder_lanjutan.ipynb"          # taruh di folder yang sama dengan file ini
ROOT = "/data/padchest_gr"

app = modal.App("radiology-grounder-lanjutan")
vol = modal.Volume.from_name("padchest-gr")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6", "torchvision",
        "transformers==4.57.6",                   # sama dengan versi saat fase 1 (Colab)
        "timm", "scipy", "scikit-learn", "pandas", "pyarrow",
        "matplotlib", "pillow", "tqdm",
        "papermill", "ipykernel",
    )
    .env({"RRG_ROOT": ROOT, "HF_HOME": "/data/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(NB, f"/root/{NB}")
)

GPU_KW = dict(
    image=image,
    gpu="A100-40GB",
    cpu=8.0,                 # DataLoader butuh CPU; default Modal terlalu kecil → GPU menunggu data
    memory=32768,            # MiB
    volumes={"/data": vol},
)


@app.function(timeout=15 * 60, **GPU_KW)
def check():
    """Cek cepat sebelum run panjang: GPU, paket, file di Volume, posisi last.pt."""
    import pathlib

    import torch
    import transformers

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip())
    print(f"torch {torch.__version__} · transformers {transformers.__version__} · CPU {os.cpu_count()} · "
          f"CUDA {torch.cuda.is_available()} · bf16 {torch.cuda.is_bf16_supported()}")

    root = pathlib.Path(ROOT)
    need = [
        "images_1024.tar",
        "work/ann/sentences.parquet", "work/ann/queries_val.parquet", "work/ann/queries_test.parquet",
        "work/ann/train_pos.parquet", "work/ann/train_neg_side.parquet", "work/ann/train_neg_report.parquet",
        "work/ann/images.parquet",
        "work/ckpt/tiny/last.pt", "work/ckpt/tiny/best_model.pt", "work/ckpt/tiny/history.json",
        "work/ckpt/tiny/best_val_preds.pkl",
        "work/preds/zs_tiny_val.pkl", "work/preds/zs_tiny_test.pkl",
        "work/preds/zs_base_val.pkl", "work/preds/zs_base_test.pkl",
        "work/preds/ft_tiny_val.pkl", "work/preds/ft_tiny_test.pkl",
        "work/results/thresholds_zs_tiny.json", "work/results/thresholds_zs_base.json",
        "work/results/thresholds_ft_tiny.json",
    ]
    missing = [n for n in need if not (root / n).exists()]
    for n in need:
        p = root / n
        print(f"{'OK     ' if p.exists() else 'HILANG '} {n}" + (f"  ({p.stat().st_size / 1e6:,.0f} MB)" if p.exists() else ""))
    if (root / "work/ckpt/tiny/DONE").exists():
        print("PERINGATAN: DONE sudah ada → training akan dilewati")

    ck = torch.load(root / "work/ckpt/tiny/last.pt", map_location="cpu", weights_only=False)
    s = ck["state"]
    print(f"last.pt → epoch selesai {s['epoch']} · step_in_epoch {s['step_in_epoch']} · "
          f"skor terbaik {s['best']:.3f} (epoch {s['best_epoch']})")
    assert s["epoch"] == 5 and s["step_in_epoch"] == 0, "last.pt bukan akhir epoch 5 — jangan lanjut, cek dulu"
    assert not missing, f"File hilang: {missing}"
    print("Semua siap ✓")


@app.function(timeout=8 * 60 * 60, **GPU_KW)
def run():
    """Eksekusi notebook apa adanya; output (tabel, grafik, log) tersimpan sebagai notebook baru di Volume."""
    import papermill as pm

    out_dir = f"{ROOT}/work/runs"
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/lanjutan_{time.strftime('%Y%m%d_%H%M')}.ipynb"
    print("Output notebook:", out)
    try:
        pm.execute_notebook(f"/root/{NB}", out, kernel_name="python3", log_output=True,
                            progress_bar=False, cwd="/root", request_save_on_cell_execute=True)
    finally:
        vol.commit()          # pastikan checkpoint & hasil tersimpan walau notebook gagal di tengah
        print("Volume di-commit. Notebook hasil:", out)
