# %% [markdown]
# # Baseline công bằng: CLIP được dùng cùng văn bản chú thích mà đồ thị dùng
#
# Phần A so CLIP (chỉ ảnh/frame) với CLIP + Graph, trong khi node đồ thị lấy từ chú thích người viết:
# - Flickr8k: caption 1–4 của chính ảnh gallery (truy vấn = caption 0).
# - Action Genome: nhãn AG (đối tượng, quan hệ người–vật) + nhãn Charades (hành động, bối cảnh).
#
# Notebook này cho CLIP dùng đúng lượng thông tin đó, KHÔNG có đồ thị, KHÔNG huấn luyện:
#   điểm = w_img · z(cos(q, ảnh)) + w_txt · z(cos(q, văn bản chú thích)) [+ w_tf · z(TF-IDF)],
# z = chuẩn hoá theo từng truy vấn, trọng số chọn trên VAL (lưới 0,05), báo cáo trên TEST.
# Split giống hệt phần A (splits/partA_*_split.json). Đặc trưng ảnh / truy vấn lấy lại từ cache của
# kernel hieutrinh123/du-lieu-do-thi; script kiểm tra embedding truy vấn tự tính khớp cache.
#
# Biến môi trường (chạy local): P3_CACHE_DIRS (phân cách ':'), P3_AG_RECORDS, P3_CHARADES_DIR,
# P3_FLICKR_CAPS (json {validation,test} → list hàng caption_0..4), P3_BACKBONES (vd "ViT-L-14"), P3_OUT.

# %%
import glob, itertools, json, os, re, time, zipfile, urllib.request
from pathlib import Path
import subprocess, sys
try:
    import open_clip
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=True)
    import open_clip
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer

ON_KAGGLE = Path("/kaggle/input").exists()
OUT = Path(os.environ.get("P3_OUT", "/kaggle/working/fair_baseline" if ON_KAGGLE else "./fair_baseline_out"))
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIRS = [Path(p) for p in os.environ.get("P3_CACHE_DIRS", "/kaggle/input").split(":") if p]
BACKBONES = {"ViT-B-32": "laion2b_s34b_b79k", "ViT-L-14": "laion2b_s32b_b82k", "ViT-H-14": "laion2b_s32b_b79k"}
if os.environ.get("P3_BACKBONES"):
    BACKBONES = {k: v for k, v in BACKBONES.items() if k in os.environ["P3_BACKBONES"].split(",")}
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
N_BOOT = 10000
print("device", DEVICE, "| backbones", list(BACKBONES), "| out", OUT)


def find(pattern):
    for d in CACHE_DIRS:
        hits = sorted(glob.glob(str(d / "**" / pattern), recursive=True))
        if hits:
            return Path(hits[0])
    return None


# %%
_MODELS = {}


def text_encoder(arch):
    if arch not in _MODELS:
        _MODELS.clear(); torch.cuda.empty_cache() if DEVICE == "cuda" else None
        m, _, _ = open_clip.create_model_and_transforms(arch, pretrained=BACKBONES[arch])
        m = m.to(DEVICE).eval()
        _MODELS[arch] = (m, open_clip.get_tokenizer(arch))
    return _MODELS[arch]


def encode(arch, texts, bs=256):
    m, tok = text_encoder(arch)
    out = []
    with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        for i in range(0, len(texts), bs):
            e = m.encode_text(tok(texts[i:i + bs]).to(DEVICE)).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out)


def z(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def ranks(S):
    """S[q, g], đáp án đúng của truy vấn q là gallery q. Hạng tính chặt (hoà không có lợi)."""
    return (S > np.diag(S)[:, None]).sum(1) + 1


def metrics(r):
    return dict(MRR=float((1 / r).mean()), R1=float((r <= 1).mean()), R5=float((r <= 5).mean()), R10=float((r <= 10).mean()))


def boot_ci(x, n=N_BOOT, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run_fusions(dataset, arch, comps, variants):
    """comps[split][name] = ma trận điểm đã z-hoá. Chọn trọng số trên val, báo cáo test + CI so với CLIP."""
    rows, per_query = [], {}
    rr_clip = 1 / ranks(comps["test"]["img"])
    for label, names in variants:
        ws = [w for w in itertools.product(GRID, repeat=len(names)) if abs(sum(w) - 1) < 1e-6]
        fuse = lambda sp, w: sum(wi * comps[sp][n] for wi, n in zip(w, names))
        best = max(ws, key=lambda w: (metrics(ranks(fuse("validation", w)))["MRR"], w[0]))
        r = ranks(fuse("test", best))
        d = 1 / r - rr_clip
        lo, hi = boot_ci(d)
        rows.append(dict(dataset=dataset, backbone=arch, model=label, weights=" ".join(f"{n}={w:.2f}" for n, w in zip(names, best)),
                         val_MRR=metrics(ranks(fuse("validation", best)))["MRR"], **metrics(r),
                         dMRR_vs_CLIP=float(d.mean()), ci_lo=lo, ci_hi=hi, n_test=len(r)))
        per_query[label] = r
        print(f"  {label:42s} MRR={rows[-1]['MRR']:.4f} R@1={rows[-1]['R1']:.3f} ΔMRR={d.mean():+.4f} [{lo:+.4f}; {hi:+.4f}]  ({rows[-1]['weights']})")
    pd.DataFrame(per_query).assign(query=np.arange(len(rr_clip))).to_csv(OUT / f"per_query_ranks_{dataset}_{arch}.csv", index=False)
    return rows


def tfidf_scores(q, g):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(g)
    return (vec.transform(q) @ vec.transform(g).T).toarray()


ALL_ROWS, CHECKS = [], {}

# %% [markdown]
# ## Flickr8k — văn bản chú thích = caption 1–4 của ảnh gallery

# %%
def flickr_captions():
    p = os.environ.get("P3_FLICKR_CAPS")
    if p:
        return json.load(open(p))
    from datasets import load_dataset
    dsd = load_dataset("jxie/flickr8k")
    return {sp: [{f"caption_{k}": str(row[f"caption_{k}"]).strip() for k in range(5)}
                 for row in dsd[sp].remove_columns("image")] for sp in ("validation", "test")}


FCAPS = flickr_captions()
OFF = {"validation": 6000, "test": 7000}          # image_id = train 0–5999, val 6000–6999, test 7000–7999
for arch in BACKBONES:
    cache = find(f"clip_flickr8k_{arch}_{BACKBONES[arch]}_8000.npz")
    if cache is None:
        print(f"Flickr8k {arch}: không thấy cache → bỏ qua"); continue
    zc = np.load(cache); I, T = zc["img"], zc["txt"]
    print(f"Flickr8k {arch}: cache {cache.name}")
    comps = {}
    for sp, off in OFF.items():
        rows = FCAPS[sp]
        q = [r["caption_0"] for r in rows]
        qe = encode(arch, q[:64])
        CHECKS[f"flickr8k_{arch}_{sp}_query_cos_min"] = float((qe * T[off:off + 64]).sum(1).min())
        G = encode(arch, [r[f"caption_{k}"] for r in rows for k in range(1, 5)]).reshape(len(rows), 4, -1)
        Tq = T[off:off + len(rows)]
        S_cap = np.einsum("qd,gkd->qgk", Tq, G)
        comps[sp] = dict(img=z(Tq @ I[off:off + len(rows)].T), txt_max=z(S_cap.max(2)), txt_mean=z(S_cap.mean(2)),
                         tfidf=z(tfidf_scores(q, [" ".join(r[f"caption_{k}"] for k in range(1, 5)) for r in rows])))
    print("  kiểm tra embedding truy vấn khớp cache:", {k: round(v, 4) for k, v in CHECKS.items() if arch in k})
    ALL_ROWS += run_fusions("flickr8k", arch, comps, [
        ("CLIP (ảnh)", ["img"]),
        ("CLIP-text caption 1–4 max (không ảnh)", ["txt_max"]),
        ("CLIP ảnh + TF-IDF caption 1–4", ["img", "tfidf"]),
        ("CLIP ảnh + CLIP-text caption 1–4 (mean)", ["img", "txt_mean"]),
        ("CLIP ảnh + CLIP-text caption 1–4 (max)", ["img", "txt_max"]),
        ("CLIP ảnh + CLIP-text max + TF-IDF", ["img", "txt_max", "tfidf"]),
    ])

# %% [markdown]
# ## Action Genome — văn bản chú thích = đúng các node đồ thị dùng
# Node AG: lớp đối tượng (bỏ person), node ghép 'động từ vật' từ quan hệ người–vật (15 vị từ như notebook),
# node hành động Charades 'động từ vật', node bối cảnh. Không dùng script/descriptions/objects của Charades
# (giống notebook). Truy vấn = caption (mô tả Charades đầu tiên).

# %%
AG_PRED2VERB = {"looking_at": "look", "holding": "hold", "carrying": "carry", "have_it_on_the_back": "carry",
                "drinking_from": "drink", "eating": "eat", "sitting_on": "sit", "standing_on": "stand", "lying_on": "lie",
                "leaning_on": "lean", "touching": "touch", "wearing": "wear", "wiping": "wipe", "writing_on": "write",
                "twisting": "twist"}
AG_VERB_ALIAS = {"watch": "look", "grab": "hold"}
CH_SCENE = {"Kitchen": "kitchen", "Bedroom": "bedroom", "Living room": "living room", "Bathroom": "bathroom",
            "Home Office": "office", "Entryway": "entryway", "Dining room": "dining room", "Stairs": "stair",
            "Hallway": "hallway", "Laundry room": "laundry room", "Closet": "closet", "Recreation room": "recreation room",
            "Pantry": "pantry", "Garage": "garage", "Basement": "basement"}


def canon(c):
    return c.split("/")[0].strip().lower().replace("_", " ")


def charades_dir():
    if os.environ.get("P3_CHARADES_DIR"):
        return Path(os.environ["P3_CHARADES_DIR"])
    hit = find("Charades_v1_train.csv")
    if hit:
        return hit.parent
    d = OUT / "charades"
    if not (d / "Charades" / "Charades_v1_train.csv").exists():
        d.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip", d / "c.zip")
        zipfile.ZipFile(d / "c.zip").extractall(d)
    return d / "Charades"


def ag_annotation_phrases(recs):
    d = charades_dir()
    two = lambda fn: dict(l.strip().split(" ", 1) for l in open(d / fn, encoding="utf-8") if l.strip())
    verb = {k: AG_VERB_ALIAS.get(v.strip().lower(), v.strip().lower()) for k, v in two("Charades_v1_verbclasses.txt").items()}
    obj = {k: (None if v.strip() == "None" else canon(v)) for k, v in two("Charades_v1_objectclasses.txt").items()}
    name = {}
    for l in open(d / "Charades_v1_mapping.txt", encoding="utf-8"):
        c, o, v = l.split(); name[c] = (verb[v], obj[o])
    rows = {}
    for f in ("train", "test"):
        for row in pd.read_csv(d / f"Charades_v1_{f}.csv", dtype=str).fillna("").to_dict("records"):
            rows[row["id"]] = row
    out = []
    for r in recs:
        objs = {canon(c) for c in r["objects"]} - {"person"}
        comps = {f"{AG_PRED2VERB[p]} {canon(c)}" for _, p, c in r["triples"] if p in AG_PRED2VERB and canon(c) != "person"}
        acts, scene = [], []
        row = rows.get(r["video_id"])
        if row:
            for x in row["actions"].split(";"):
                p = x.split()
                if len(p) == 3 and p[0] in name:
                    v, o = name[p[0]]; acts.append((float(p[1]), f"{v} {o}" if o else v))
            sc = next((v for k, v in CH_SCENE.items() if row["scene"].startswith(k)), None)
            scene = [sc] if sc else []
        acts = list(dict.fromkeys(a for _, a in sorted(acts)))          # theo thời gian bắt đầu
        out.append(dict(objects=sorted(objs), ag_rel=sorted(comps), actions=acts, scene=scene))
    return out


AG_PATH = os.environ.get("P3_AG_RECORDS") or (str(find("ag_records.json")) if find("ag_records.json") else None)
if AG_PATH:
    AG = json.load(open(AG_PATH))["records"]
    PH = ag_annotation_phrases(AG)
    for sp in ("val", "test"):
        idx = [i for i, r in enumerate(AG) if r["split"] == sp]
        print(f"AG {sp}: {len(idx)} video | trung bình {np.mean([sum(len(v) for v in PH[i].values()) for i in idx]):.1f} cụm/video")
    def sentence(p):
        parts = [", ".join(p["actions"]), ", ".join(p["ag_rel"]), ", ".join(p["objects"])]
        s = "a person " + "; ".join(x for x in parts if x)
        return s + (f" in the {p['scene'][0]}" if p["scene"] else "")
    print("  ví dụ:", AG[2]["caption"], "→", sentence(PH[2]))
    SPLITS = {"validation": [i for i, r in enumerate(AG) if r["split"] == "val"],
              "test": [i for i, r in enumerate(AG) if r["split"] == "test"]}
    for arch in BACKBONES:
        cache = find(f"clip_ag_{arch}_{BACKBONES[arch]}_{len(AG)}.npz")
        if cache is None:
            print(f"AG {arch}: không thấy cache → bỏ qua"); continue
        zc = np.load(cache); I, T = zc["img"], zc["txt"]
        print(f"AG {arch}: cache {cache.name}")
        comps = {}
        for sp, idx in SPLITS.items():
            q = [AG[i]["caption"] for i in idx]
            CHECKS[f"ag_{arch}_{sp}_query_cos_min"] = float((encode(arch, q[:64]) * T[idx[:64]]).sum(1).min())
            sent = encode(arch, [sentence(PH[i]) for i in idx])
            # cụm riêng lẻ: max theo cụm (mỗi video ít nhất 1 cụm; video không có nhãn → câu "a person")
            phr = [[f"a person {x}" for x in PH[i]["actions"] + PH[i]["ag_rel"]] +
                   [f"a {x}" for x in PH[i]["objects"]] + [f"a {x}" for x in PH[i]["scene"]] or ["a person"] for i in idx]
            flat = sorted({x for p in phr for x in p}); E = encode(arch, flat); pos = {x: k for k, x in enumerate(flat)}
            Tq = T[idx]; P = Tq @ E.T
            S_max = np.stack([P[:, [pos[x] for x in p]].max(1) for p in phr], 1)
            S_mean = np.stack([P[:, [pos[x] for x in p]].mean(1) for p in phr], 1)
            comps[sp] = dict(img=z(Tq @ I[idx].T), txt_sent=z(Tq @ sent.T), txt_max=z(S_max), txt_mean=z(S_mean),
                             tfidf=z(tfidf_scores(q, [sentence(PH[i]) for i in idx])))
        print("  kiểm tra embedding truy vấn khớp cache:", {k: round(v, 4) for k, v in CHECKS.items() if k.startswith(f"ag_{arch}")})
        ALL_ROWS += run_fusions("action_genome", arch, comps, [
            ("CLIP (video)", ["img"]),
            ("CLIP-text nhãn (câu, không video)", ["txt_sent"]),
            ("CLIP video + TF-IDF nhãn", ["img", "tfidf"]),
            ("CLIP video + CLIP-text nhãn (câu)", ["img", "txt_sent"]),
            ("CLIP video + CLIP-text nhãn (cụm, mean)", ["img", "txt_mean"]),
            ("CLIP video + CLIP-text câu + cụm max + TF-IDF", ["img", "txt_sent", "txt_max", "tfidf"]),
        ])
else:
    print("Không thấy ag_records.json → bỏ qua Action Genome")

# %%
df = pd.DataFrame(ALL_ROWS)
df.to_csv(OUT / "fair_text_baseline.csv", index=False)
json.dump(dict(checks=CHECKS, created=time.strftime("%Y-%m-%d %H:%M:%S"), device=DEVICE,
               backbones=BACKBONES, grid_step=0.05, n_boot=N_BOOT), open(OUT / "fair_text_baseline_info.json", "w"), indent=1)
bad = {k: v for k, v in CHECKS.items() if v < 0.99}
print("Embedding truy vấn lệch cache:" if bad else "Mọi embedding truy vấn khớp cache (cos ≥ 0,99).", bad or "")
print(df[["dataset", "backbone", "model", "MRR", "R1", "R10", "dMRR_vs_CLIP", "ci_lo", "ci_hi", "weights"]].round(4).to_string())
