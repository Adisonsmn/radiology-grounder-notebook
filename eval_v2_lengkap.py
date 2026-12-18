#@title Evaluasi lengkap V2 (E1 + verifier BioViL FT) di split test
# Menghitung SEMUA metrik halaman "Tentang model" (termasuk mIoU dan N-Acc/abstain) untuk V2,
# dengan fungsi metrik yang disalin persis dari notebook (sel 0.3 e1_gating_sisi.ipynb).
# Jalan di CPU (Colab biasa cukup, ±1-2 menit). Tidak perlu GPU, tidak memuat model.
# Cara pakai di Colab: tempel seluruh file ini ke satu sel, sesuaikan DRIVE_ROOT, jalankan.
DRIVE_ROOT = "/content/drive/MyDrive/padchest_gr"   # folder yang berisi work/

import os, re, json, pickle, sys
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
try:
    import torch          # hanya dipakai fungsi konversi yang tidak dipanggil di sini
except ImportError: torch = None
from sklearn.metrics import roc_auc_score, roc_curve
try:
    from google.colab import drive; drive.mount("/content/drive")
except ImportError: pass
W = Path(DRIVE_ROOT) / "work"
CFG = type("C", (), dict(iou_thr=0.5, size_bins=(0.01, 0.10), seed=42))

# ---------- fungsi metrik: salinan persis sel 0.3 notebook E1 ----------
def xyxy_to_cxcywh_np(b):
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

def cxcywh_to_xyxy_t(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)

def box_iou_np(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4); b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)), np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)

def nms_np(boxes, scores, thr):
    order = np.argsort(-scores, kind="stable"); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        order = order[1:][box_iou_np(boxes[i:i + 1], boxes[order[1:]])[0] < thr]
    return np.array(keep, dtype=int)

def prepare(preds, Q):
    """Gabungkan prediksi & GT per query; matriks IoU dihitung sekali dan dipakai ulang."""
    items = []
    for r in Q.itertuples(index=False):
        p = preds[r.qid]; gt = np.asarray(r.gt, dtype=np.float32).reshape(-1, 4)
        labs = json.loads(r.labels) if isinstance(r.labels, str) else list(r.labels)
        items.append(dict(qid=r.qid, qtype=r.qtype, gt=gt, boxes=p["boxes"], scores=p["scores"],
                          presence=float(p["presence"]), iou=box_iou_np(p["boxes"], gt),
                          label=(labs or ["(tanpa label)"])[0], pair_id=r.pair_id, side=r.side))
    return items

def ap_curve(items, thr=0.5, include_neg=False):
    scores, tps, n_gt = [], [], 0
    for it in items:
        G = len(it["gt"])
        if G == 0 and not include_neg: continue
        n_gt += G; matched = np.zeros(G, bool)
        for k in range(len(it["scores"])):          # skor sudah urut menurun
            tp = 0
            if G:
                ious = np.where(matched, -1.0, it["iou"][k]); j = int(ious.argmax())
                if ious[j] >= thr: matched[j] = True; tp = 1
            scores.append(it["scores"][k]); tps.append(tp)
    if n_gt == 0 or not scores: return 0.0, np.array([0.0]), np.array([0.0])
    o = np.argsort(-np.asarray(scores), kind="stable"); tp = np.asarray(tps)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mprec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    ap = float(np.mean([mprec[i] if i < len(mprec) else 0.0 for i in idx]))
    return ap, rec, mprec

def acc_at_k(items, k):
    pos = [it for it in items if len(it["gt"])]
    return float(np.mean([len(it["scores"]) > 0 and it["iou"][:k].max() >= CFG.iou_thr for it in pos])) if pos else np.nan

def select(it, tau_p, tau_b):
    """Keputusan dua ambang: kosong bila keberadaan < τ_p; selain itu box ≥ τ_b (minimal top-1)."""
    if len(it["scores"]) == 0 or it["presence"] < tau_p: return np.zeros(0, int)
    keep = np.where(it["scores"] >= tau_b)[0]
    return keep if len(keep) else np.array([0])

def match(iou_sub, thr):
    G = iou_sub.shape[1]; matched = np.zeros(G, bool); tp = 0
    for k in range(iou_sub.shape[0]):
        if G == 0: break
        ious = np.where(matched, -1.0, iou_sub[k]); j = int(ious.argmax())
        if ious[j] >= thr: matched[j] = True; tp += 1
    return tp, matched

def set_iou(pb, gb, grid=128):
    def raster(bs):
        m = np.zeros((grid, grid), bool)
        for x1, y1, x2, y2 in bs:
            ya, xa = int(y1 * grid), int(x1 * grid)
            m[ya:max(int(np.ceil(y2 * grid)), ya + 1), xa:max(int(np.ceil(x2 * grid)), xa + 1)] = True
        return m
    a, b = raster(pb), raster(gb); u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0

def evaluate_at(items, tau_p, tau_b, detail=True):
    """Evaluasi per query pada ambang tertentu → (tabel per query, tabel per lesi GT)."""
    rows, gt_rows = [], []
    for it in items:
        sel = select(it, tau_p, tau_b); G = len(it["gt"])
        tp, matched = match(it["iou"][sel], CFG.iou_thr) if G else (0, np.zeros(0, bool))
        fp, fn = len(sel) - tp, G - tp
        row = dict(qid=it["qid"], qtype=it["qtype"], label=it["label"], side=it["side"], n_gt=G, n_pred=len(sel),
                   tp=tp, fp=fp, fn=fn, exact=(fp == 0 and fn == 0), presence=it["presence"],
                   top1_iou=float(it["iou"][0].max()) if (G and len(it["scores"])) else np.nan)
        if detail and G: row["set_iou"] = set_iou(it["boxes"][sel], it["gt"])
        rows.append(row)
        if detail and G:
            best = it["iou"].max(0) if len(it["scores"]) else np.zeros(G)
            for g in range(G):
                x1, y1, x2, y2 = it["gt"][g]
                gt_rows.append(dict(qid=it["qid"], label=it["label"], area=float((x2 - x1) * (y2 - y1)),
                                    matched=bool(matched[g]), best_iou=float(best[g])))
    return pd.DataFrame(rows), pd.DataFrame(gt_rows)

def prf(q):
    tp, fp, fn = q.tp.sum(), q.fp.sum(), q.fn.sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return float(p), float(r), float(2 * p * r / max(p + r, 1e-9))

def auroc(items, neg_types=None):
    y, s = [], []
    for it in items:
        if it["qtype"] == "pos": y.append(1); s.append(it["presence"])
        elif neg_types is None or it["qtype"] in neg_types: y.append(0); s.append(it["presence"])
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan

def quick_metrics(items):
    """Metrik tanpa ambang — dipakai tiap epoch untuk early stopping."""
    return {"AP50": ap_curve(items, 0.5)[0], "Acc@1": acc_at_k(items, 1), "AUROC": auroc(items)}

def val_score(m):
    """Skor seleksi model: lokalisasi (AP50) dan kemampuan membedakan ada/tidak (AUROC), bobot sama."""
    return 0.5 * (m["AP50"] + m["AUROC"])

NEG_TYPES = ["neg_side", "neg_other", "neg_report"]
def full_metrics(items, thr):
    m = {"AP50": ap_curve(items, 0.5)[0],
         "AP50:95": float(np.mean([ap_curve(items, t)[0] for t in np.arange(0.5, 0.96, 0.05)])),
         "AP50 (+negatif)": ap_curve(items, 0.5, include_neg=True)[0],
         "Acc@1": acc_at_k(items, 1), "Acc@5": acc_at_k(items, 5)}
    q, g = evaluate_at(items, thr["tau_p"], thr["tau_b"])
    P, N = q[q.qtype == "pos"], q[q.qtype != "pos"]
    m["Precision"], m["Recall"], m["F1"] = prf(q)
    m["mIoU (set)"] = float(P.set_iou.mean()); m["IoU terbaik per lesi"] = float(g.best_iou.mean())
    m["N-Acc"] = float((N.n_pred == 0).mean()) if len(N) else np.nan
    for t in NEG_TYPES:
        s = N[N.qtype == t]; m[f"N-Acc {t}"] = float((s.n_pred == 0).mean()) if len(s) else np.nan
    m["Exact-set"] = float(q.exact.mean()); m["Exact-set positif"] = float(P.exact.mean())
    m["Positif terdeteksi"] = float((P.n_pred > 0).mean())
    m["AUROC"] = auroc(items)
    for t in NEG_TYPES: m[f"AUROC {t}"] = auroc(items, {t})
    return m, q, g

def calibrate(items):
    """τ_p: Youden J pada kurva ROC keberadaan. τ_b: F1 box tertinggi (IoU 0,5) dengan τ_p tetap."""
    y = np.array([it["qtype"] == "pos" for it in items]); s = np.array([it["presence"] for it in items])
    fpr, tpr, th = roc_curve(y, s); j = int(np.argmax(tpr - fpr)); tau_p = float(np.clip(th[j], 0, 1))
    grid = np.round(np.arange(0.05, 0.91, 0.025), 3); f1s = []
    for tb in grid:
        f1s.append(prf(evaluate_at(items, tau_p, tb, detail=False)[0])[2])
    tau_b = float(grid[int(np.argmax(f1s))])
    return dict(tau_p=tau_p, tau_b=tau_b, youden_j=float(tpr[j] - fpr[j]),
                grid_tau_b=grid.tolist(), f1_curve=[float(x) for x in f1s])

def exact_grid(items, tps, tbs):
    return np.array([[evaluate_at(items, a, b, detail=False)[0].exact.mean() for b in tbs] for a in tps])

def location_test(items, thr):
    """Pasangan kalimat asli (positif) vs kalimat dengan left↔right ditukar (target kosong)."""
    by = defaultdict(dict)
    for it in items:
        if isinstance(it["pair_id"], str): by[it["pair_id"]][it["qtype"]] = it
    rows = []
    for pid, d in by.items():
        if "pos" not in d or "neg_side" not in d: continue
        p, n = d["pos"], d["neg_side"]; sel = select(n, thr["tau_p"], thr["tau_b"])
        hit = len(sel) > 0 and box_iou_np(n["boxes"][sel], p["gt"]).max() >= CFG.iou_thr
        rows.append(dict(pair_id=pid, rank_ok=p["presence"] > n["presence"], swapped_rejected=len(sel) == 0,
                         swapped_hits_original=bool(hit), drop=p["presence"] - n["presence"],
                         orig_acc1=len(p["scores"]) > 0 and p["iou"][0].max() >= CFG.iou_thr))
    df = pd.DataFrame(rows)
    if df.empty: return df, {}
    return df, {"pasangan": len(df),
                "Skor asli > skor ditukar": df.rank_ok.mean(),
                "Query ditukar → tidak ditemukan": df.swapped_rejected.mean(),
                "Query ditukar tetap menandai lesi asli": df.swapped_hits_original.mean(),
                "Rata-rata penurunan skor": df["drop"].mean(),
                "Acc@1 kalimat asli": df.orig_acc1.mean()}

def breakdown_nbox(q):
    grp = np.where(q.qtype != "pos", "tanpa target", np.where(q.n_gt == 1, "1 box", "multi box"))
    rows = []
    for name in ["tanpa target", "1 box", "multi box"]:
        s = q[grp == name]
        if not len(s): continue
        if name == "tanpa target":
            rows.append({"kelompok": name, "n": len(s), "N-Acc": (s.n_pred == 0).mean()})
        else:
            p, r, f = prf(s)
            rows.append({"kelompok": name, "n": len(s), "Acc@1": (s.top1_iou >= CFG.iou_thr).mean(),
                         "Precision": p, "Recall": r, "F1": f, "Exact-set (P@F1=1)": s.exact.mean(),
                         "mIoU (set)": s.set_iou.mean()})
    return pd.DataFrame(rows).set_index("kelompok")

def breakdown_size(g):
    lo, hi = CFG.size_bins
    lab = [f"kecil (<{lo:.0%})", f"sedang ({lo:.0%}–{hi:.0%})", f"besar (≥{hi:.0%})"]
    g = g.assign(ukuran=pd.cut(g.area, [0, lo, hi, 1.0001], labels=lab, right=False))
    return g.groupby("ukuran", observed=False).agg(
        n=("matched", "size"), Recall=("matched", "mean"),
        **{"IoU terbaik": ("best_iou", "mean"), "Lesi pernah kena (IoU≥0,5)": ("best_iou", lambda x: (x >= 0.5).mean())})

def breakdown_label(items, q, top=15):
    P, N = q[q.qtype == "pos"], q[q.qtype != "pos"]
    rows = []
    for lab in P.label.value_counts().head(top).index:
        s = P[P.label == lab]; its = [it for it in items if it["qtype"] == "pos" and it["label"] == lab]
        nn = N[N.label == lab]
        rows.append({"label": lab, "n": len(s), "AP50": ap_curve(its, 0.5)[0],
                     "Acc@1": (s.top1_iou >= CFG.iou_thr).mean(), "Recall": prf(s)[1],
                     "Exact-set": s.exact.mean(), "N-Acc (query negatif label ini)": (nn.n_pred == 0).mean() if len(nn) else np.nan})
    return pd.DataFrame(rows).set_index("label")

def breakdown_side(q):
    P = q[q.qtype == "pos"]
    return P.groupby("side").agg(n=("qid", "size"), **{"Acc@1": ("top1_iou", lambda x: (x >= CFG.iou_thr).mean()),
                                                        "Exact-set": ("exact", "mean")})

FAIL_ORDER = ["Positif: tepat", "Positif: box berlebih", "Positif: sebagian lesi terlewat",
              "Positif: semua box salah lokasi", "Positif: tidak ditemukan (abstain keliru)",
              "Negatif: benar menolak", "Negatif: halusinasi"]
def failure_taxonomy(q):
    pos, neg = q.qtype == "pos", q.qtype != "pos"
    cat = np.select([pos & q.exact, pos & (q.n_pred == 0), pos & (q.tp == 0) & (q.n_pred > 0),
                     pos & (q.fn > 0), pos & (q.fp > 0), neg & (q.n_pred == 0), neg & (q.n_pred > 0)],
                    ["Positif: tepat", "Positif: tidak ditemukan (abstain keliru)", "Positif: semua box salah lokasi",
                     "Positif: sebagian lesi terlewat", "Positif: box berlebih", "Negatif: benar menolak",
                     "Negatif: halusinasi"], "lainnya")
    return pd.Series(cat, index=q.index)
# ---------- data ----------
F = {"q_test": W / "ann/queries_test.parquet",
     "p_e1": W / "preds/ft_tiny_e1_test.pkl", "thr_e1": W / "results/thresholds_ft_tiny_e1.json",
     "p_v2": W / "preds/ft_tiny_e1v2_test.pkl", "cfg_v2": W / "export/verifier2_config.json"}
for k, p in F.items(): print(f"{'OK    ' if p.exists() else 'HILANG'} {p}")
assert all(p.exists() for p in F.values()), "Ada file yang hilang (lihat daftar di atas)"
QTEST = pd.read_parquet(F["q_test"]); QTEST["gt"] = QTEST.boxes.map(json.loads)
QTEST["pair_id"] = QTEST.pair_id.where(QTEST.pair_id.notna(), None)
THR_E1 = json.load(open(F["thr_e1"])); VCFG = json.load(open(F["cfg_v2"]))
THR_V2 = {"tau_p": float(VCFG["tau_p"]), "tau_b": float(VCFG["tau_b"])}
print(f"test {len(QTEST):,} query · E1 τ_p {THR_E1['tau_p']:.3f} τ_b {THR_E1['tau_b']:.3f} · V2 τ_p {THR_V2['tau_p']:.3f} τ_b {THR_V2['tau_b']:.3f} β {VCFG.get('beta')}")

RES = {}
for name, pf, thr in [("E1", F["p_e1"], THR_E1), ("E1 + verifier BioViL (V2)", F["p_v2"], THR_V2)]:
    items = prepare(pickle.load(open(pf, "rb")), QTEST)
    m, q, g = full_metrics(items, thr)
    m["Halusinasi (neg_other ditemukan)"] = int(((q.qtype == "neg_other") & (q.n_pred > 0)).sum())
    m["Akurasi abstain (semua query)"] = float(((q.n_pred == 0) == (q.qtype != "pos")).mean())
    RES[name] = m
T = pd.DataFrame(RES)
pd.set_option("display.float_format", "{:.3f}".format); print(T.to_string())

# ---------- cek kewarasan: E1 harus sama dengan angka di web, V2 dengan catatan V2 ----------
cek = [("E1", "AP50", 0.477), ("E1", "Acc@1", 0.544), ("E1", "AUROC", 0.854), ("E1", "F1", 0.436),
       ("E1 + verifier BioViL (V2)", "AUROC", 0.893), ("E1 + verifier BioViL (V2)", "F1", 0.462),
       ("E1 + verifier BioViL (V2)", "N-Acc neg_other", 0.682), ("E1 + verifier BioViL (V2)", "Positif terdeteksi", 0.809)]
ok = True
for col, k, ref in cek:
    v = T.loc[k, col]; good = abs(v - ref) < 0.002; ok &= good
    print(f"{'OK ' if good else 'BEDA'} {col:28s} {k:20s} {v:.3f} (acuan {ref:.3f})")
print("Halusinasi:", RES["E1"]["Halusinasi (neg_other ditemukan)"], "→", RES["E1 + verifier BioViL (V2)"]["Halusinasi (neg_other ditemukan)"], "(acuan 396 → 255)")
print("\nSEMUA COCOK" if ok else "\nADA YANG BEDA: jangan pakai angka ini, laporkan dulu")
print("Catatan: 'Akurasi abstain' di web = 0.736 untuk E1. Cocokkan dengan baris N-Acc / Akurasi abstain (semua query) di atas untuk tahu definisi mana yang dipakai web.")

OUT = W / "results/test_metrics_v2_full.json"
json.dump({k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating, np.integer)) else vv) for kk, vv in m.items()} for k, m in RES.items()},
          open(OUT, "w"), indent=2)
T.to_csv(W / "results/test_metrics_v2_full.csv"); print("Tersimpan:", OUT)
