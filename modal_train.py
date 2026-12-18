"""Training & evaluasi radiology_grounder.ipynb di GPU Modal.

Kode model tetap satu sumber, yaitu notebook. Script ini membaca sel-sel notebook berdasarkan nomor
`#@title`, mengganti Google Drive dengan Modal Volume `padchest-gr`, lalu menjalankannya di GPU Modal.
Notebook dibaca ulang setiap `modal run`, jadi perubahan di notebook langsung ikut terpakai.

Persiapan (sekali):
    pip install modal
    modal setup
    modal volume create padchest-gr
    modal volume put padchest-gr "<folder lokal>/padchest_gr" /padchest_gr
        isi folder: images_1024.tar, meta/, work/   (raw/ dan images_1024/ TIDAK perlu)

Menjalankan:
    modal run modal_train.py --stage smoke --variant base             # ~5 mnt: memori puncak & biaya/epoch
    modal run --detach modal_train.py --stage train --variant base    # training; laptop boleh dimatikan
    modal run modal_train.py --stage eval                             # kalibrasi + test + export
    $env:GPU="H100"; modal run modal_train.py ...                     # (PowerShell) ganti GPU

Training otomatis lanjut dari last.pt bila perintah yang sama dijalankan ulang.
Log: dashboard modal.com, atau `modal app logs radiology-grounder`.
Ambil hasil: modal volume get padchest-gr /padchest_gr/work/results ./results
"""
import json
import os
import re
import shutil
from pathlib import Path

import modal

GPU = os.environ.get("GPU", "A100-80GB")
NB = "radiology_grounder.ipynb"
VOL_ROOT = "/vol"  # pengganti /content/drive/MyDrive
CPU, MEM_GB = 8, 32
# Perkiraan harga Modal per jam (cek modal.com/pricing); CPU & RAM ditagih terpisah dari GPU
USD_PER_HOUR = {"H100": 3.95, "A100-80GB": 2.50, "A100-40GB": 2.10, "A100": 2.10, "L40S": 1.95, "A10G": 1.10, "L4": 0.80}
OVERHEAD_PER_HOUR = CPU * 0.047 + MEM_GB * 0.008

app = modal.App("radiology-grounder")
data_vol = modal.Volume.from_name("padchest-gr", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision", "transformers>=4.57,<5", "timm", "scipy", "scikit-learn",
                 "pandas", "pyarrow", "matplotlib", "tqdm", "pillow")
    .env({"HF_HOME": "/hf", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", "TQDM_MININTERVAL": "60"})
    .add_local_file(Path(__file__).parent / NB, f"/root/{NB}")
)

# Sel yang dijalankan (nomor #@title). Sel grafik EDA, baseline, 7.6–7.8, 9.10 dan demo dilewati.
SETUP = ["0.2", "0.3", "0.4", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "2.1", "3.1", "3.2", "3.3", "3.4",
         "4.1", "4.2", "4.3", "5.1", "5.2", "6.1", "7.1", "7.2", "7.3", "7.4", "7.5"]
EVAL = ["8.1", "8.2", "9.1", "9.2", "9.3", "9.4", "9.5", "9.6", "9.7", "9.8", "9.9", "10.1", "10.2"]
DROP_LINE = re.compile(r"^\s*(!|%|from google\.colab import|drive\.mount\()")


def load_cells(path):
    """{nomor title: kode} dengan baris khusus Colab dibuang dan path Drive dialihkan ke Volume."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = {}
    for c in nb["cells"]:
        src = "".join(c["source"]) if c["cell_type"] == "code" else ""
        m = re.match(r"\s*#@title\s+([\d.]+)", src)
        if m:
            src = "\n".join(l for l in src.splitlines() if not DROP_LINE.match(l))
            cells[m.group(1)] = src.replace("/content/drive/MyDrive", VOL_ROOT).replace("/content/", "/tmp/")
    missing = [c for c in SETUP + EVAL if c not in cells]
    assert not missing, f"Sel tidak ditemukan di notebook: {missing}"
    return cells


def _display(*objs, **_):
    """Pengganti display() Colab: cetak tabel sebagai teks."""
    for o in objs:
        if type(o).__name__ == "Styler":
            o = o.data
        print(o.to_string() if hasattr(o, "to_string") else o, flush=True)


def setup_notebook(cells, num_workers):
    ns = {"__name__": "notebook", "display": _display}

    def run(*ids):
        for cid in ids:
            print(f"\n── sel {cid} ──", flush=True)
            exec(compile(cells[cid], f"<sel {cid}>", "exec"), ns)

    run("0.2", "0.3")
    ns["RUN"].update(prep=True, baseline=False, smoke=False, train=False, calibrate=False, test=False,
                     export=False, demo=False)
    ns["FORCE"].update(prep=False, preds=False)
    ns["CFG"].num_workers = num_workers
    run("0.4")

    save = ns["safe_torch_save"]

    def save_and_commit(obj, path):  # checkpoint langsung di-commit → aman bila container berhenti mendadak
        save(obj, path)
        data_vol.commit()

    ns["safe_torch_save"] = save_and_commit
    run(*SETUP[3:])
    return ns, run


def apply_run_cfg(ns, variant, cfg, override):
    """Resume butuh batch/accum/epoch/negatif yang sama → konfigurasi run pertama disimpan & dipakai ulang."""
    d = ns["ckpt_dir"](variant)
    p = d / "modal_run_cfg.json"
    if p.exists() and (d / "last.pt").exists() and not override:
        saved = json.loads(p.read_text())
        if saved != cfg:
            print(f"[{variant}] melanjutkan run lama → konfigurasi tersimpan dipakai, argumen baru diabaikan:\n"
                  f"  {saved}\n  (pakai --override untuk memaksa; optimizer/scheduler bisa tidak cocok)")
        cfg = saved
    elif (d / "last.pt").exists() and not p.exists():
        print(f"[{variant}] last.pt dari Colab ditemukan → pastikan --bs/--accum/--neg/--mix sama dengan run Colab")
    p.write_text(json.dumps(cfg, indent=2))
    for k, v in cfg.items():
        setattr(ns["CFG"], k, v)
    print(f"[{variant}] konfigurasi: {cfg}")


def drop_stale_caches(ns, variants):
    """Prediksi/ambang yang lebih tua dari best_model.pt dihapus agar dihitung ulang dengan bobot baru."""
    D = ns["DIRS"]
    newest = 0.0
    for v in variants:
        t = (D["ckpt"] / v / "best_model.pt").stat().st_mtime
        newest = max(newest, t)
        for f in [D["preds"] / f"ft_{v}_val.pkl", D["preds"] / f"ft_{v}_test.pkl",
                  D["results"] / f"thresholds_ft_{v}.json"]:
            if f.exists() and f.stat().st_mtime < t:
                f.unlink()
                print("cache lama dihapus:", f.name)
    lat = D["results"] / "latency.json"
    if lat.exists() and lat.stat().st_mtime < newest:
        lat.unlink()


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEM_GB * 1024, timeout=24 * 3600,
              volumes={VOL_ROOT: data_vol, "/hf": hf_vol})
def run_stage(stage: str, variant: str, cfg: dict, override: bool, gpu_name: str):
    import torch

    print(f"GPU: {torch.cuda.get_device_name(0)} · torch {torch.__version__}")
    ns, run = setup_notebook(load_cells(f"/root/{NB}"), num_workers=CPU - 2)
    try:
        if stage == "smoke":
            for k, v in cfg.items():
                setattr(ns["CFG"], k, v)
            d = ns["ckpt_dir"](variant)
            if (d / "smoke_test.json").exists() and not (d / "smoke_test_colab.json").exists():
                shutil.copyfile(d / "smoke_test.json", d / "smoke_test_colab.json")
            res = ns["smoke_test"](variant)
            if res:
                usd = res["menit_per_epoch"] / 60 * (USD_PER_HOUR.get(gpu_name, 3.0) + OVERHEAD_PER_HOUR)
                print(f"Perkiraan biaya: ≈${usd:.2f}/epoch (belum termasuk validasi ±1–2 mnt) · "
                      f"{cfg['epochs']} epoch ≈ ${usd * cfg['epochs']:.0f}")
        elif stage == "train":
            apply_run_cfg(ns, variant, cfg, override)
            ns["train"](variant)
        elif stage == "eval":
            D = ns["DIRS"]
            variants = [v for v in ("tiny", "base") if (D["ckpt"] / v / "best_model.pt").exists()]
            assert variants, "Belum ada best_model.pt — jalankan --stage train dulu"
            ns["CFG"].train_variants = variants
            drop_stale_caches(ns, variants)
            ns["RUN"].update(calibrate=True, test=True, export=True)
            run(*EVAL)
        else:
            raise ValueError(f"stage tidak dikenal: {stage}")
    finally:
        data_vol.commit()
        hf_vol.commit()


@app.local_entrypoint()
def main(stage: str = "train", variant: str = "base", epochs: int = 12, patience: int = 4,
         bs: int = 4, accum: int = 4, neg: float = 0.7, mix: str = "0.45,0.45,0.10",
         textlayers: int = 2, override: bool = False):
    assert stage in ("smoke", "train", "eval"), "--stage harus smoke | train | eval"
    assert variant in ("tiny", "base"), "--variant harus tiny | base"
    side, other, report = (float(x) for x in mix.split(","))
    cfg = dict(epochs=epochs, patience=patience, batch_size=bs, grad_accum=accum, neg_ratio_train=neg,
               neg_mix_train={"neg_side": side, "neg_other": other, "neg_report": report},
               unfreeze_text_layers=textlayers)
    print(f"GPU {GPU} · stage {stage} · varian {variant}")
    run_stage.remote(stage, variant, cfg, override, GPU)
