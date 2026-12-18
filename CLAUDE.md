# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A course final project (Computer Vision, Visual Grounding track): **Radiology Report Grounder**. It fine-tunes Grounding DINO on PadChest-GR (chest X-rays + report sentences + boxes). Given an image and one finding sentence, it returns boxes, or "not found" when the finding is absent. All code, comments, notebook titles and printed output are in **Indonesian**: keep new code in that style.

There is no build, lint or test suite. The work runs as Jupyter notebooks on Google Colab (Drive) or on Modal GPUs. The dataset and all artifacts live **outside the repo**, in `padchest_gr/` (Drive: `/content/drive/MyDrive/padchest_gr`; Modal Volume `padchest-gr`, under `/padchest_gr`). Locally only the notebooks and scripts exist, so nothing here can be run end to end on this machine. The deployed web app is in a sibling folder, `../radiology-grounder-webapp`, which is not part of this repo.

PadChest-GR is under a BIMCV research/non-commercial license: never commit or upload the data or images.

## Pipeline and how the notebooks relate

The final model is a chain built across several notebooks. Each stage reads the previous stage's saved predictions from `work/` instead of re-running the model:

1. `radiology_grounder.ipynb`: the main end-to-end notebook (data → query building → zero-shot baseline → fine-tune → calibration → test → export → Gradio demo). Swin-T (`ft_tiny`) was trained for 5 epochs; Swin-B was never trained.
2. `radiology_grounder_lanjutan.ipynb`: phase 2. It resumes Swin-T from epoch 5 to 10 with harder negatives, then runs the final eval and export (`work/export/radiology_grounder_ft_tiny`). `lanjutan_20261202_1430.ipynb` is the **executed output** of that run on Modal (papermill). It is a record: don't edit it.
3. `cek_kiri_kanan_A.ipynb` / `cek_kiri_kanan_BC.ipynb`: diagnostics. They showed that the data, tokens and flip augmentation are correct, and that the model ignores the words "left"/"right".
4. `e1_gating_sisi.ipynb` (**E1**): a post-hoc side gate with no training. It writes `preds/ft_tiny_e1_*.pkl` and `results/thresholds_ft_tiny_e1.json`.
5. `v1_verifier_biomedclip.ipynb` (**V1**) → `v2_cari_verifier.ipynb` (**V2**): hallucination verifiers on top of E1. The winner is a fine-tuned BioViL (`export/verifier2_biovil_ft.pt`, `export/verifier2_config.json`, `preds/ft_tiny_e1v2_*.pkl`).
6. `eval_v2_lengkap.py` / `.ipynb`: recomputes every metric for E1 and V2 on test, on CPU. It checks them against hard-coded reference numbers (the ones shown on the web app's "Tentang model" page) and writes `results/test_metrics_v2_full.{json,csv}`.

`launcher.ipynb` is a scratch Colab notebook that drives the Modal CLI and syncs `work/` between the Modal Volume and Drive.

## Invariants that span files

- **Cell titles are an API.** `modal_train.py` runs `radiology_grounder.ipynb` by `#@title <number>` (see the `SETUP` and `EVAL` lists). It removes `!`/`%` lines and `google.colab`/`drive.mount` lines, and rewrites `/content/drive/MyDrive` → `/vol` and `/content/` → `/tmp/`. Renumbering or removing a titled cell breaks it, and the script asserts that every listed cell exists. The notebook is the single source of model code: the script re-reads it on every `modal run`.
- **Metric code is copied verbatim.** E1, V1, V2, the left/right checks and `eval_v2_lengkap.py` all contain "salinan persis" copies of cells 4.1/5.1 (box helpers, `ap_curve`, `select`, `calibrate`, `evaluate_at`, `location_test`, …). If you change metric logic in one place, change every copy, or the cross-notebook numbers will stop matching.
- **Evaluation protocol.** Training uses only the train split. Variants, β, Platt scaling and thresholds are chosen on **val**; the selection score is `½·(AP50 + AUROC)`. Thresholds are then locked, and **test** is only used for reporting. Split is per patient.
- **Two-threshold decision.** `τ_p` is the presence threshold (Youden J on the val ROC): below it the answer is "not found". `τ_b` is the box-score threshold (best box-F1 at IoU 0.5 with `τ_p` fixed), and at least the top-1 box is always kept. The thresholds live in `results/thresholds_<tag>.json`.
- **Query types:** `pos`, plus negatives `neg_side` (left↔right swapped), `neg_other` (sentence from another patient) and `neg_report` (finding absent in this report). N-Acc and AUROC are reported per negative type. `pair_id` links each `pos` query to its `neg_side` twin for the laterality test.
- **Laterality:** patient left = image right. Flip augmentation must swap left/right in the text as well (`swap_lr`).
- **Verifiers change only the presence decision:** `presence_new = presence_E1 × v^β`. Boxes and their order stay the same, so AP50 and Acc@1 are identical for E1, V1 and V2.
- **Artifact naming in `work/`:** predictions are in `preds/{zs|ft}_{tiny|base}[_e1|_e1v|_e1v2]_{val|test}.pkl`. Checkpoints are in `ckpt/<variant>/{last.pt,best_model.pt,history.json,DONE}`, and a `DONE` file makes training skip. The heavy steps are idempotent: they skip when their output exists unless the matching `FORCE` flag in cell 0.3 is set. Cell 0.3 holds `CFG`, `RUN` and `FORCE`.
- Pin `transformers==4.57.6` when loading the checkpoints (that is the version used for training).

## Running on Modal

The `modal` CLI is not on PATH on this machine: use `python -m modal ...`. The budget is limited (Modal credit), so estimate cost before suggesting long runs. `--stage smoke` prints the minutes per epoch and the estimated $ cost.

```powershell
python -m modal run modal_train.py --stage smoke --variant base           # memory peak + cost/epoch (~5 min)
python -m modal run --detach modal_train.py --stage train --variant base  # resumes from last.pt if re-run
python -m modal run modal_train.py --stage eval                           # calibrate + test + export for all trained variants
$env:GPU="H100"; python -m modal run modal_train.py ...                   # change GPU (default A100-80GB)
python -m modal run modal_run.py::check                                   # pre-flight for the phase-2 notebook
python -m modal run --detach modal_run.py::run                            # run radiology_grounder_lanjutan.ipynb via papermill
python -m modal volume get padchest-gr /padchest_gr/work/results ./results
```

`modal_train.py` saves the first run's config to `ckpt/<variant>/modal_run_cfg.json` and reuses it on resume. New CLI args are ignored unless you pass `--override`. Before eval, it deletes cached predictions and thresholds that are older than `best_model.pt`.
