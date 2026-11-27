"""vg_score — torch side of the Kaggle retrain pipeline.

Reuses detector.py itself (imported with the base bundle forced) instead of
re-implementing the models, the same principle as scripts/eval_bundle.py.
Because the Wav2Vec2 base is frozen, each chunk's pooled 768-d embedding is
computed once and cached; the classifier head then trains on cached features.
"""
import importlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import numpy as np
import torch

from retrain.vg_retrain import PreflightError

HERE = os.path.dirname(os.path.abspath(__file__))
WAV2VEC_CONFIG = os.path.join(HERE, "wav2vec2-base-config.json")
SR = 16000
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
SAVE_EVERY = 200


# ── Offline Wav2Vec2 + detector import ───────────────────────────────────────

def patch_offline_wav2vec(config_path: str = WAV2VEC_CONFIG) -> None:
    """detector.Wav2Vec2Classifier_V9 calls Wav2Vec2Model.from_pretrained, which
    needs the HF hub. The bundle's wav2vec.pt already holds every base weight, so
    without the hub we only need the architecture: build it from the vendored
    config and let load_state_dict fill the weights."""
    import transformers
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    original = Wav2Vec2Model.from_pretrained
    if getattr(original, "_vg_offline", False):
        return

    def from_pretrained(*args, **kwargs):
        try:
            return original(*args, **{**kwargs, "local_files_only": True})
        except Exception:
            return Wav2Vec2Model(Wav2Vec2Config.from_json_file(config_path))
    from_pretrained._vg_offline = True
    transformers.Wav2Vec2Model.from_pretrained = from_pretrained


def _bundle_version(bundle_dir):
    import json
    with open(os.path.join(bundle_dir, "bundle.json"), encoding="utf-8") as f:
        return json.load(f)["version"]


def prepare_bundle_store(bundle_dir: str, work_dir: str) -> str:
    """A private model store with `bundle_dir` registered, so detector.py loads it
    through its normal integrity-checked path. Rebuilt on every call, so a bundle
    whose files changed under the same version is never checked against old hashes."""
    import shutil
    import bundle_registry
    version = _bundle_version(bundle_dir)
    store = os.path.join(work_dir, "store", version)
    if os.path.isdir(store):
        shutil.rmtree(store)
    os.makedirs(store)
    bundle_registry.Registry(store).register_bundle(bundle_dir)
    return store


def detector_env(bundle_dir: str, work_dir: str) -> dict:
    """Environment that makes `import detector` load `bundle_dir`, on the GPU when
    there is one (detector.py defaults to CPU unless VOICEGUARD_DEVICE is set)."""
    return {"VOICEGUARD_MODEL_STORE": prepare_bundle_store(bundle_dir, work_dir),
            "VOICEGUARD_FORCE_BUNDLE": _bundle_version(bundle_dir),
            "VOICEGUARD_DEVICE": os.environ.get("VOICEGUARD_DEVICE")
            or ("cuda" if torch.cuda.is_available() else "cpu")}


def import_detector_with_bundle(bundle_dir: str, work_dir: str):
    """Import detector.py with `bundle_dir` forced. Once per process."""
    os.environ.update(detector_env(bundle_dir, work_dir))
    # Registry's default store_dir is bound at import time: reload so it sees ours.
    import bundle_registry
    importlib.reload(bundle_registry)
    patch_offline_wav2vec()
    import detector
    return detector


# ── Audio ────────────────────────────────────────────────────────────────────

def load_wav(path: str) -> torch.Tensor:
    """Decode exactly as detector.detect does: ffmpeg -> 16 kHz mono PCM16 -> float."""
    from scipy.io import wavfile
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", path, "-ar", str(SR), "-ac", "1",
                            "-acodec", "pcm_s16le", "-f", "wav", tmp], capture_output=True, timeout=60)
        if r.returncode != 0:
            raise ValueError(f"cannot decode {path}: {r.stderr.decode(errors='replace')[-200:]}")
        rate, data = wavfile.read(tmp)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        else:
            data = data.astype(np.float32)
        if data.size == 0:
            raise ValueError(f"cannot decode {path}: no audio samples")
        return torch.from_numpy(np.ascontiguousarray(data))
    except FileNotFoundError as e:
        raise ValueError(f"cannot decode {path}: ffmpeg not found ({e})")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def chunks(wav: torch.Tensor, chunk: int, max_chunks: int = 3) -> list:
    """4 s windows with 50% overlap, last one zero-padded (detector.detect's rule)."""
    hop, total, out, start = chunk // 2, wav.shape[-1], [], 0
    while start < total and len(out) < max_chunks:
        w = wav[start:start + chunk]
        if w.shape[-1] < chunk:
            w = torch.nn.functional.pad(w, (0, chunk - w.shape[-1]))
        out.append(w)
        if start + chunk >= total:
            break
        start += hop
    return out or [torch.zeros(chunk)]


# ── Per-chunk features ───────────────────────────────────────────────────────

@dataclass
class ChunkFeats:
    aasist: float
    rawnet: float
    w2v_emb: np.ndarray     # (768,) pooled frozen-base embedding
    w2v_base: float         # base head's p(fake), for reference


def extract(det, wav_1d: torch.Tensor) -> ChunkFeats:
    """Stage-2 features for one chunk, peak-normalised as cascade_score_chunk does."""
    peak = wav_1d.abs().max()
    x = (wav_1d / peak if peak > 1e-8 else wav_1d).to(det.DEVICE)
    x3 = x.view(1, 1, -1)
    with torch.no_grad():
        s_a = torch.softmax(det.aasist(x3), dim=1)[0, 1].item()
        s_r = torch.softmax(det.rawnet(x3), dim=1)[0, 1].item()
        emb = det.wav2vec.wav2vec(x.view(1, -1)).last_hidden_state.mean(dim=1)
        s_w = torch.softmax(det.wav2vec.classifier(emb), dim=1)[0, 1].item()
    return ChunkFeats(aasist=s_a, rawnet=s_r, w2v_emb=emb[0].detach().cpu().numpy().astype(np.float32),
                      w2v_base=s_w)


def _save_cache(path, feats):
    paths, counts, a, r, wb, emb = [], [], [], [], [], []
    for p, fl in feats.items():
        paths.append(p)
        counts.append(len(fl))
        for f in fl:
            a.append(f.aasist); r.append(f.rawnet); wb.append(f.w2v_base); emb.append(f.w2v_emb)
    tmp = path + ".tmp.npz"
    np.savez(tmp, paths=np.array(paths, dtype=object), counts=np.array(counts, dtype=np.int64),
             aasist=np.array(a, np.float32), rawnet=np.array(r, np.float32), w2v_base=np.array(wb, np.float32),
             emb=np.array(emb, np.float32).reshape(-1, 768))
    os.replace(tmp, path)


def _load_cache(path):
    if not os.path.isfile(path):
        return {}
    z = np.load(path, allow_pickle=True)
    out, i = {}, 0
    for p, n in zip(z["paths"], z["counts"]):
        out[str(p)] = [ChunkFeats(float(z["aasist"][j]), float(z["rawnet"][j]), z["emb"][j], float(z["w2v_base"][j]))
                       for j in range(i, i + int(n))]
        i += int(n)
    return out


EXPORT_SPLITS = {"train", "validation", "heldout"}


def extract_rows(det, rows: list, cache_path: str, skipped: list = None, progress=None) -> dict:
    """Features for every row, keyed by path. Resumable: saves every SAVE_EVERY rows
    and skips rows already cached. Undecodable replay/old-test files are skipped and
    recorded; an undecodable export clip re-raises (it was hand-curated)."""
    feats = _load_cache(cache_path)
    todo = [r for r in rows if r["path"] not in feats]
    for i, r in enumerate(todo, 1):
        try:
            wav = load_wav(r["path"])
        except ValueError as e:
            if r.get("split") in EXPORT_SPLITS:
                raise
            if skipped is not None:
                skipped.append(str(e))
            continue
        feats[r["path"]] = [extract(det, c) for c in chunks(wav, det.CHUNK)]
        if i % SAVE_EVERY == 0:
            _save_cache(cache_path, feats)
        if progress:
            progress(i, len(todo))
    if todo:
        _save_cache(cache_path, feats)
    wanted = {r["path"] for r in rows}
    return {p: f for p, f in feats.items() if p in wanted}


# ══════════════════════════════════════════════════════════════════════════
#  Head fine-tune (on cached embeddings), fusion refit, ensemble scoring
# ══════════════════════════════════════════════════════════════════════════
import json
import re

import torch.nn as nn

FEATURE_NAMES = ["aasist", "wav2vec2", "rawnet3"]
XGB_PARAMS = {"objective": "binary:logistic", "eval_metric": ["logloss", "auc"], "max_depth": 4,
              "eta": 0.1, "subsample": 0.8, "colsample_bytree": 1.0, "min_child_weight": 5,
              "seed": 42, "verbosity": 0}
XGB_ROUNDS, XGB_EARLY_STOP = 200, 20            # refit_ensemble_v9.py
PATIENCE, BATCH = 3, 64


def _new_head():
    return nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.15), nn.Linear(64, 2))


def _head_from_state(state):
    head = _new_head()
    head.load_state_dict({k[len("classifier."):]: v for k, v in state.items() if k.startswith("classifier.")})
    return head


def head_scores(state: dict, embs: np.ndarray) -> np.ndarray:
    head = _head_from_state(state).eval()
    with torch.no_grad():
        return torch.softmax(head(torch.as_tensor(np.asarray(embs, np.float32))), dim=1)[:, 1].numpy()


def finetune_head(base_state: dict, train: list, val: list, cfg) -> tuple:
    """Fine-tune the Wav2Vec2 classifier head from the production weights on cached
    (embedding, label) pairs. Keeps the epoch with the best val EER (patience 3).
    Returns (full state dict with base wav2vec.* untouched, history)."""
    from retrain.vg_retrain import compute_eer
    torch.manual_seed(42)
    head = _head_from_state(base_state)
    xt = torch.as_tensor(np.stack([x for x, _ in train]).astype(np.float32))
    yt = torch.as_tensor([int(y) for _, y in train])
    xv = np.stack([x for x, _ in val]).astype(np.float32)
    yv = [int(y) for _, y in val]
    counts = torch.bincount(yt, minlength=2).float().clamp(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (2 * counts))
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=1e-4)
    epochs = 1 if cfg.dry_run else cfg.max_epochs
    g = torch.Generator().manual_seed(42)

    def state_of(h):
        return {f"classifier.{k}": v.detach().clone() for k, v in h.state_dict().items()}

    # Epoch 0 = the untouched production head: an epoch must BEAT it to be kept.
    base_eer = compute_eer(head_scores(base_state, xv), yv)
    best_eer, best, stale = (50.0 if base_eer is None else base_eer), state_of(head), 0
    history = [{"epoch": 0, "train_loss": float("nan"), "val_eer": best_eer}]
    for epoch in range(1, epochs + 1):
        head.train()
        perm, total = torch.randperm(len(xt), generator=g), 0.0
        for i in range(0, len(xt), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(head(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_eer = compute_eer(head_scores({**base_state, **state_of(head)}, xv), yv)
        val_eer = 50.0 if val_eer is None else val_eer
        history.append({"epoch": epoch, "train_loss": total / len(xt), "val_eer": val_eer})
        if val_eer < best_eer:
            best_eer, best, stale = val_eer, state_of(head), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    return {**base_state, **best}, history


def fit_fusion(X, y, Xc, yc, out_dir: str) -> tuple:
    """Refit XGBoost on per-chunk [aasist, wav2vec2, rawnet3] scores (params and
    rounds as refit_ensemble_v9.py), then logistic calibration on the held-apart
    calibration set. Writes xgb.json and cal.json; returns their paths."""
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    os.makedirs(out_dir, exist_ok=True)
    dtrain = xgb.DMatrix(np.asarray(X, float), label=np.asarray(y), feature_names=FEATURE_NAMES)
    dcal = xgb.DMatrix(np.asarray(Xc, float), label=np.asarray(yc), feature_names=FEATURE_NAMES)
    bst = xgb.train(XGB_PARAMS, dtrain, num_boost_round=XGB_ROUNDS, evals=[(dcal, "cal")],
                    early_stopping_rounds=XGB_EARLY_STOP, verbose_eval=False)
    # Keep only the trees up to the best round, so every consumer (detector's
    # XGBClassifier.predict_proba included) predicts with the same model.
    bst = bst[: bst.best_iteration + 1]
    xgb_path = os.path.join(out_dir, "xgb.json")
    bst.save_model(xgb_path)
    raw = bst.predict(xgb.DMatrix(np.asarray(Xc, float), feature_names=FEATURE_NAMES))
    cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(raw.reshape(-1, 1), np.asarray(yc))
    cal_path = os.path.join(out_dir, "cal.json")
    with open(cal_path, "w") as f:
        json.dump({"coef": float(cal.coef_[0][0]), "intercept": float(cal.intercept_[0])}, f, indent=2)
    return xgb_path, cal_path


def load_fusion(xgb_path: str, cal_path: str) -> tuple:
    """(XGBClassifier, coef, intercept), loaded the way detector.py loads them."""
    import xgboost as xgb
    m = xgb.XGBClassifier()
    m.load_model(xgb_path)
    with open(cal_path) as f:
        cal = json.load(f)
    return m, float(cal["coef"]), float(cal["intercept"])


def chunk_probs(feats: list, w2v_scores, fusion, aasist_scores=None) -> np.ndarray:
    """Calibrated per-chunk ensemble p(fake). `aasist_scores` (per chunk) replaces the
    cached base AASIST score when AASIST was retrained this run."""
    m, coef, intercept = fusion
    a = [f.aasist for f in feats] if aasist_scores is None else list(aasist_scores)
    X = np.array([[sa, s, f.rawnet] for f, s, sa in zip(feats, w2v_scores, a)], dtype=float)
    return 1.0 / (1.0 + np.exp(-(coef * m.predict_proba(X)[:, 1] + intercept)))


def ensemble_clip_score(feats: list, w2v_scores, fusion, aasist_scores=None) -> float:
    """Clip score = detector.cw_score over calibrated per-chunk ensemble probs."""
    s = chunk_probs(feats, w2v_scores, fusion, aasist_scores)
    w = np.abs(s - 0.5) * 2 + 0.1
    return float(np.average(s, weights=w))


# ══════════════════════════════════════════════════════════════════════════
#  Detector preflight + held-out scoring through the real detect() path
# ══════════════════════════════════════════════════════════════════════════

def _run_code(code_root: str, args: list, timeout=None):
    env = {**os.environ, "PYTHONPATH": code_root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    return subprocess.run([sys.executable] + args, cwd=code_root, env=env,
                          capture_output=True, text=True, timeout=timeout)


def detector_preflight(code_root: str, bundle_dir: str, work_dir: str) -> None:
    """Import detector.py with the bundle in a throwaway process, so a missing
    package or a bad bundle fails in minute one with a readable message."""
    code = ("import retrain.vg_score as s; "
            f"s.import_detector_with_bundle({bundle_dir!r}, {work_dir!r}); print('DETECTOR_OK')")
    r = _run_code(code_root, ["-c", code], timeout=900)
    if r.returncode == 0 and "DETECTOR_OK" in r.stdout:
        return
    m = re.search(r"No module named '([^']+)'", r.stderr)
    if m:
        raise PreflightError(f"detector.py needs the Python package '{m.group(1).split('.')[0]}', which this "
                             "Kaggle image lacks. Add it to the install cell (Internet must be on for that cell).")
    tail = "\n".join(r.stderr.strip().splitlines()[-20:])
    raise PreflightError("detector.py could not load the production bundle:\n" + tail)


def score_heldout(code_root: str, bundle_dir: str, rows: list, work_dir: str, tag: str) -> list:
    """Score rows through detector.detect() in a fresh process with `bundle_dir`
    forced. Used for base and candidate; the candidate run doubles as the
    end-to-end load test of the new bundle."""
    os.makedirs(work_dir, exist_ok=True)
    rows_path = os.path.join(work_dir, f"heldout_rows_{tag}.json")
    out_path = os.path.join(work_dir, f"heldout_scores_{tag}.json")
    with open(rows_path, "w") as f:
        json.dump(rows, f)
    r = _run_code(code_root, ["-m", "retrain.heldout_worker", "--bundle", bundle_dir, "--work",
                              os.path.join(work_dir, f"det_{tag}"), "--rows", rows_path, "--out", out_path])
    if r.returncode != 0:
        tail = "\n".join(r.stderr.strip().splitlines()[-20:])
        raise RuntimeError(f"held-out scoring with bundle {bundle_dir} failed:\n{tail}")
    with open(out_path) as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════════════
#  Scorer adapter consumed by vg_retrain.run_pipeline
# ══════════════════════════════════════════════════════════════════════════

class VgScorer:
    """The real implementation of run_pipeline's scorer interface. detector.py is
    imported (with the base bundle forced) only when features are first needed."""

    def __init__(self, code_root: str, work_dir: str):
        self.code_root, self.work_dir = code_root, work_dir
        self._det = None
        self._bundle_dir = None

    def _detector(self, bundle_dir):
        if self._det is None:
            self._det = import_detector_with_bundle(bundle_dir, os.path.join(self.work_dir, "det_base"))
        return self._det

    def has_gpu(self):
        return torch.cuda.is_available()

    def bind(self, inputs, run_dir):
        """Called on every run (also resumed ones) before any other stage. All
        scratch (detector stores, held-out copies) lives under this run's dir."""
        self._bundle_dir, self.work_dir = inputs.bundle_dir, run_dir

    def check_decodes(self, rows):
        errors = []
        for r in rows:
            try:
                load_wav(r["path"])
            except ValueError as e:
                errors.append(str(e))
        return errors

    def preflight(self, inputs):
        detector_preflight(self.code_root, inputs.bundle_dir, os.path.join(self.work_dir, "det_preflight"))

    def extract(self, rows, cache_path, skipped):
        det = self._detector(self._bundle_dir)

        def progress(i, n):
            if i % 250 == 0 or i == n:
                print(f"  extract {i}/{n}", flush=True)
        return extract_rows(det, rows, cache_path, skipped=skipped, progress=progress)

    def base_state(self, bundle_dir):
        return self.load_state(os.path.join(bundle_dir, "wav2vec.pt"))

    def load_state(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return {k: v.cpu() for k, v in (ck["model"] if "model" in ck else ck).items()}

    def finetune(self, base_state, train, val, cfg):
        return finetune_head(base_state, train, val, cfg)

    def head_scores(self, state, embs):
        return head_scores(state, embs)

    def save_wav2vec(self, state, path, meta):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model": state, "epoch": int(meta.get("epoch", 0)),
                    "best_eer": float(meta.get("best_eer", 0.0)), "val_auc": meta.get("val_auc")}, path)

    def fit_fusion(self, X, y, Xc, yc, out_dir):
        return fit_fusion(X, y, Xc, yc, out_dir)

    def load_fusion(self, xgb_path, cal_path):
        return load_fusion(xgb_path, cal_path)

    def clip_score(self, feats, w2v_scores, fusion, aasist_scores=None):
        return ensemble_clip_score(feats, w2v_scores, fusion, aasist_scores)

    def score_heldout(self, bundle_dir, rows, tag):
        return score_heldout(self.code_root, bundle_dir, rows, os.path.join(self.work_dir, "heldout"), tag)

    # ── AASIST (only used when TRAIN includes "aasist") ──
    def _aasist_model(self, state):
        det = self._detector(self._bundle_dir)
        m = det.AASIST().to(det.DEVICE)
        m.load_state_dict(state)
        return m, det

    def load_aasist_state(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("model", "model_state_dict"):       # detector._state's wrapper keys
            if isinstance(ck, dict) and isinstance(ck.get(key), dict):
                return ck[key]
        return ck

    def cache_waves(self, rows, wave_dir, skipped):
        det = self._detector(self._bundle_dir)
        cache_waves(rows, WaveCache(wave_dir, det.CHUNK), det.CHUNK, skipped)

    def finetune_aasist(self, bundle_dir, wave_dir, train, val, cfg):
        model, det = self._aasist_model(self.load_aasist_state(os.path.join(bundle_dir, "aasist.pt")))
        return finetune_aasist(model, WaveCache(wave_dir, det.CHUNK), train, val, cfg, det.DEVICE)

    def aasist_scores(self, state, wave_dir, paths):
        model, det = self._aasist_model(state)
        return aasist_chunk_scores(model, WaveCache(wave_dir, det.CHUNK), paths, det.DEVICE)

    def save_aasist(self, state, path, meta):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model": {k: v.cpu() for k, v in state.items()}, "epoch": int(meta.get("epoch", 0)),
                    "best_eer": float(meta.get("best_eer", 0.0))}, path)


# ══════════════════════════════════════════════════════════════════════════
#  AASIST fine-tune (recipe from fewshot_adapt.py)
# ══════════════════════════════════════════════════════════════════════════
import copy

AASIST_BATCH, AASIST_KD_T, AASIST_KD_W = 16, 3.0, 0.6
FROZEN_RES_BLOCKS = 4          # res_blocks[0..3] stay frozen; [4], [5] train


def _frozen_modules(model):
    return [model.sinc, model.sinc_bn] + [model.res_blocks[i] for i in range(FROZEN_RES_BLOCKS)]


def freeze_for_adaptation(model) -> None:
    """Freeze the spectral front-end (sinc + first 4 ResBlocks); train the last two
    ResBlocks, both GAT layers and the classifier."""
    for p in model.parameters():
        p.requires_grad = False
    for mod in [model.res_blocks[i] for i in range(FROZEN_RES_BLOCKS, len(model.res_blocks))] + \
            [model.gat1, model.gat2, model.classifier]:
        for p in mod.parameters():
            p.requires_grad = True


def set_train_mode(model) -> None:
    """model.train() would let frozen BatchNorms update their running stats; keep the
    frozen front-end in eval mode so it stays exactly the production front-end."""
    model.train()
    for mod in _frozen_modules(model):
        mod.eval()


def normalise_chunks(chunk_list) -> list:
    """Per-chunk peak normalisation, as detector.cascade_score_chunk does for stage 2."""
    out = []
    for c in chunk_list:
        peak = c.abs().max()
        out.append(c / peak if peak > 1e-8 else c)
    return out


class WaveCache:
    """Append-only store of raw 4 s chunks as 16-bit PCM (waves.pcm16) + index.json
    (path -> [first_chunk, n_chunks]). load_wav decodes to int16/32768, so int16
    storage is bit-exact; get() peak-normalises per chunk exactly as extract() does.
    Survives restarts; ~128 KB per chunk."""

    def __init__(self, dir_path: str, chunk: int):
        self.dir, self.chunk = dir_path, chunk
        os.makedirs(dir_path, exist_ok=True)
        self.data_path, self.index_path = os.path.join(dir_path, "waves.pcm16"), os.path.join(dir_path, "index.json")
        self.index = {}
        if os.path.isfile(self.index_path):
            with open(self.index_path) as f:
                self.index = {k: tuple(v) for k, v in json.load(f).items()}
        n_rows = sum(n for _, n in self.index.values())
        size = os.path.getsize(self.data_path) if os.path.isfile(self.data_path) else 0
        if size < n_rows * chunk * 2:
            # Data lost/short: the index cannot be trusted. Start the cache over.
            self.index, n_rows = {}, 0
        with open(self.data_path, "ab"):
            pass
        with open(self.data_path, "r+b") as f:
            f.truncate(n_rows * chunk * 2)       # drop bytes of an interrupted add
        self._rows, self._mm = n_rows, None

    def has(self, path):
        return path in self.index

    def add(self, path, arr: np.ndarray, save_index: bool = True):
        """`arr`: raw chunks as floats in [-1, 1] (load_wav's scale)."""
        arr = np.asarray(arr, dtype=np.float32).reshape(-1, self.chunk)
        arr = np.clip(np.rint(arr * 32768.0), -32768, 32767).astype(np.int16)
        with open(self.data_path, "ab") as f:
            f.write(arr.tobytes())
        self.index[path] = (self._rows, int(arr.shape[0]))
        self._rows += int(arr.shape[0])
        self._mm = None
        if save_index:
            self.save_index()

    def save_index(self):
        tmp = self.index_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({k: list(v) for k, v in self.index.items()}, f)
        os.replace(tmp, self.index_path)

    def get(self, path) -> np.ndarray:
        """Peak-normalised float32 chunks (n, chunk), identical to extract()'s input."""
        if self._mm is None:
            self._mm = np.memmap(self.data_path, dtype=np.int16, mode="r", shape=(self._rows, self.chunk))
        start, n = self.index[path]
        x = np.asarray(self._mm[start:start + n], dtype=np.float32) / np.float32(32768.0)
        peak = np.abs(x).max(axis=1, keepdims=True)
        return np.where(peak > 1e-8, x / np.where(peak > 1e-8, peak, 1), x).astype(np.float32)


def cache_waves(rows: list, cache: WaveCache, chunk: int, skipped: list) -> None:
    """Decode each row once into peak-normalised chunks (same rule as extract())."""
    todo = [r for r in rows if not cache.has(r["path"])]
    for i, r in enumerate(todo, 1):
        try:
            wav = load_wav(r["path"])
        except ValueError as e:
            if r.get("split") in EXPORT_SPLITS:
                raise
            skipped.append(str(e))
            continue
        cs = chunks(wav, chunk)                      # raw; WaveCache.get peak-normalises
        cache.add(r["path"], np.stack([c.numpy() for c in cs]), save_index=(i % 100 == 0))
        if i % 250 == 0 or i == len(todo):
            print(f"  cache waves {i}/{len(todo)}", flush=True)
    cache.save_index()


def aasist_chunk_scores(model, cache: WaveCache, paths: list, device) -> dict:
    model.eval()
    out = {}
    with torch.no_grad():
        for p in paths:
            if not cache.has(p):
                continue
            x = torch.from_numpy(cache.get(p)).unsqueeze(1).to(device)
            out[p] = torch.softmax(model(x), dim=1)[:, 1].cpu().tolist()
    return out


def finetune_aasist(model, cache: WaveCache, train: list, val: list, cfg, device) -> tuple:
    """train = [(path, label, is_replay)], val = [(path, label)]. Class-balanced CE on
    every training chunk + KL distillation to a frozen copy on replay chunks.
    Returns (best state_dict on CPU, history)."""
    from retrain.vg_retrain import compute_eer
    torch.manual_seed(42)
    model = model.to(device)
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    freeze_for_adaptation(model)
    samples = [(p, j, int(y), bool(rep)) for p, y, rep in train if cache.has(p)
               for j in range(cache.index[p][1])]
    labels = torch.tensor([s[2] for s in samples])
    counts = torch.bincount(labels, minlength=2).float().clamp(min=1)
    ce = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.aasist_lr, weight_decay=1e-4)
    epochs = 1 if cfg.dry_run else cfg.aasist_max_epochs
    g = torch.Generator().manual_seed(42)
    val_paths = [p for p, _ in val]
    val_lab = dict(val)

    def val_eer():
        s = aasist_chunk_scores(model, cache, val_paths, device)
        e = compute_eer([v for p in s for v in s[p]], [val_lab[p] for p in s for _ in s[p]])
        return 50.0 if e is None else e

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Epoch 0 = the untouched production weights: an epoch must BEAT them to be kept.
    best_eer, best, stale = val_eer(), snapshot(), 0
    history = [{"epoch": 0, "train_loss": float("nan"), "val_eer": best_eer}]
    for epoch in range(1, epochs + 1):
        set_train_mode(model)
        perm, total = torch.randperm(len(samples), generator=g).tolist(), 0.0
        for i in range(0, len(perm), AASIST_BATCH):
            batch = [samples[k] for k in perm[i:i + AASIST_BATCH]]
            x = torch.from_numpy(np.stack([cache.get(p)[j] for p, j, _, _ in batch])).unsqueeze(1).to(device)
            y = torch.tensor([b[2] for b in batch], device=device)
            rep = torch.tensor([b[3] for b in batch], device=device)
            logits = model(x)
            loss = ce(logits, y)
            if rep.any():
                with torch.no_grad():
                    t_logits = teacher(x[rep])
                kd = torch.nn.functional.kl_div(torch.log_softmax(logits[rep] / AASIST_KD_T, dim=1),
                                                torch.softmax(t_logits / AASIST_KD_T, dim=1),
                                                reduction="batchmean") * AASIST_KD_T ** 2
                loss = loss + AASIST_KD_W * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        e = val_eer()
        history.append({"epoch": epoch, "train_loss": total / max(len(samples), 1), "val_eer": e})
        if e < best_eer:
            best_eer, best, stale = e, snapshot(), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    return best, history
