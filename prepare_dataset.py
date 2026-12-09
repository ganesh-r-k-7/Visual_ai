"""
prepare_dataset.py  --  Step 1/2 of the Visual Intelligence Studio pipeline.

Usage (Windows, from the project folder, venv active):
    python prepare_dataset.py art --annotations C:\\Users\\Student\\data\\emoart5k\\annotation.json ^
                                  --tarball     C:\\Users\\Student\\data\\emoart5k\\Images.tar.gz ^
                                  --out         data\\art --per-quadrant 400

What it does
  1. Reads EmoArt-5k annotation.json (valence / arousal / dominant emotion per painting).
  2. Assigns a stable ID (art_00001 ...) and builds a valence x arousal quadrant label.
  3. Picks a class-balanced subset (the full set is dominated by 'Calm').
  4. Streams Images.tar.gz ONCE, makes a square thumbnail only for the chosen paintings
     (no need to unpack 2.6 GB).
  5. Writes metadata.csv + thumbs/.

Note: EmoArt labels were generated with GPT-4o, not by human raters. Say so in the report.
"""
import argparse, json, tarfile, unicodedata
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

THUMB = 256  # px, square

QUADRANTS = {
    ("Positive", "High"): "pos_high",   # excited / joyful
    ("Positive", "Low"):  "pos_low",    # calm / content
    ("Negative", "High"): "neg_high",   # tense / angry / afraid
    ("Negative", "Low"):  "neg_low",    # sad / tired
}


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).replace("\\", "/")


def key_of(path: str):
    """(style_folder, filename) -- robust to different tar prefixes."""
    parts = [p for p in norm(path).split("/") if p]
    return (parts[-2], parts[-1]) if len(parts) >= 2 else ("", parts[-1])


def load_annotations(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:                      # JSON Lines fallback
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = list(data.values())

    rows = []
    for r in data:
        d = r.get("description", {}) or {}
        s1, s2, s3 = (d.get("first_section", {}) or {}, d.get("second_section", {}) or {},
                      d.get("third_section", {}) or {})
        va = s2.get("visual_attributes", {}) or {}
        rel = norm(r.get("image_path", ""))
        parts = rel.split("/")
        rows.append({
            "request_id": r.get("request_id"),
            "image_path": rel,
            "style": parts[1] if len(parts) > 2 else parts[0],
            "filename": parts[-1],
            "valence": s3.get("emotional_valence"),
            "arousal": s3.get("emotional_arousal_level"),
            "dominant_emotion": s3.get("dominant_emotion"),
            "healing_effects": "; ".join(s3.get("healing_effects", []) or []),
            "description": s1.get("description"),
            "emotional_impact": s2.get("emotional_impact"),
            "brushstroke": va.get("brushstroke"),
            "color_text": va.get("color"),
            "composition": va.get("composition"),
            "light_and_shadow": va.get("light_and_shadow"),
            "line_quality": va.get("line_quality"),
        })
    df = pd.DataFrame(rows)
    # keep only rows with usable labels
    df = df.dropna(subset=["valence", "arousal"])
    df["quadrant"] = [QUADRANTS.get((v, a)) for v, a in zip(df.valence, df.arousal)]
    return df.dropna(subset=["quadrant"]).reset_index(drop=True)


def balanced_subset(df: pd.DataFrame, per_quadrant: int, seed: int) -> pd.DataFrame:
    parts = []
    for q, g in df.groupby("quadrant"):
        parts.append(g.sample(n=min(per_quadrant, len(g)), random_state=seed))
    out = pd.concat(parts).sort_values("image_path").reset_index(drop=True)
    out.insert(0, "item_id", [f"art_{i:05d}" for i in range(1, len(out) + 1)])
    return out


def make_thumbs(df: pd.DataFrame, tarball: Path, thumbs_dir: Path) -> set:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    wanted = {key_of(p): iid for p, iid in zip(df.image_path, df.item_id)}
    done = set()
    with tarfile.open(tarball, "r:gz") as tf:
        for m in tqdm(tf, desc="Scanning tarball (one pass)", unit="file"):
            if not m.isfile():
                continue
            k = key_of(m.name)
            iid = wanted.get(k)
            if iid is None or iid in done:
                continue
            try:
                with tf.extractfile(m) as fh:
                    img = Image.open(fh).convert("RGB")
                    img = ImageOps.fit(img, (THUMB, THUMB), Image.LANCZOS)
                    img.save(thumbs_dir / f"{iid}.jpg", quality=88)
                done.add(iid)
            except Exception as e:                      # corrupt image etc.
                print(f"  skipped {m.name}: {e}")
            if len(done) == len(wanted):
                break
    return done


def run_art(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_annotations(Path(a.annotations))
    print(f"\nLoaded {len(df)} labelled paintings. Full-set quadrant counts:")
    print(df.quadrant.value_counts().to_string())

    sub = balanced_subset(df, a.per_quadrant, a.seed)
    done = make_thumbs(sub, Path(a.tarball), out / "thumbs")

    missing = sub[~sub.item_id.isin(done)]
    if len(missing):
        print(f"\nWARNING: {len(missing)} paintings not found in tarball (dropped).")
    sub = sub[sub.item_id.isin(done)].copy()
    sub["thumb_path"] = "thumbs/" + sub.item_id + ".jpg"
    sub["modality"] = "painting"
    sub.to_csv(out / "metadata.csv", index=False, encoding="utf-8")

    print(f"\nSaved {len(sub)} items -> {out / 'metadata.csv'}")
    print(sub.quadrant.value_counts().to_string())
    print("\nDominant emotions in subset:")
    print(sub.dominant_emotion.value_counts().to_string())


# =====================================================================
#  MUSIC (DEAM)
# =====================================================================
import subprocess
import numpy as np

SR, N_FFT, HOP, N_MELS, CLIP_SECONDS = 22050, 2048, 512, 128, 45

# inferno-like colour ramp (no matplotlib needed)
_STOPS = [(0.00, (0, 0, 4)), (0.25, (87, 16, 110)), (0.50, (188, 55, 84)),
          (0.75, (249, 142, 9)), (1.00, (252, 255, 164))]


def _lut():
    xs = np.array([s[0] for s in _STOPS])
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.interp(np.linspace(0, 1, 256), xs, [s[1][c] for s in _STOPS])
    return lut


LUT = _lut()


def load_audio(path: Path, seconds=CLIP_SECONDS):
    """Decode with ffmpeg -> mono float32 at SR. Needs `ffmpeg` installed."""
    cmd = ["ffmpeg", "-v", "error", "-t", str(seconds), "-i", str(path),
           "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _mel_filterbank():
    def hz2mel(f): return 2595 * np.log10(1 + f / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2)
    bins = np.floor((N_FFT + 1) * mel2hz(mels) / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for i in range(1, N_MELS + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        c, r = max(c, l + 1), max(r, l + 2)
        fb[i - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        fb[i - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


MEL_FB = _mel_filterbank()


def log_mel(y: np.ndarray) -> np.ndarray:
    """Return log-mel spectrogram scaled to 0..1, shape (N_MELS, frames)."""
    y = np.pad(y, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, N_FFT)[::HOP]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)) ** 2
    mel = MEL_FB @ spec.T
    db = 10 * np.log10(np.maximum(mel, 1e-10))
    db = np.maximum(db, db.max() - 80.0)            # 80 dB dynamic range
    return ((db - db.min()) / max(db.max() - db.min(), 1e-6)).astype(np.float32)


def spec_to_outputs(m: np.ndarray):
    """-> (RGB thumbnail 256x256, float16 array 128x256 for later features)."""
    im = Image.fromarray(m, mode="F").resize((256, N_MELS), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)          # mel x time(256)
    rgb = LUT[(np.clip(arr, 0, 1) * 255).astype(np.uint8)][::-1]   # low freq at bottom
    thumb = Image.fromarray(rgb).resize((THUMB, THUMB), Image.BILINEAR)
    return thumb, arr.astype(np.float16)


def load_deam_annotations(ann_dir: Path) -> pd.DataFrame:
    files = sorted(ann_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found in {ann_dir}")
    print("Annotation files:", [f.name for f in files])
    df = pd.concat([pd.read_csv(f, skipinitialspace=True) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    need = ["song_id", "valence_mean", "arousal_mean"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SystemExit(f"Missing columns {miss}. Found: {list(df.columns)}")
    df = df.drop_duplicates("song_id")
    df["song_id"] = df["song_id"].astype(int)
    return df


def run_music(a):
    out = Path(a.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    (out / "mels").mkdir(exist_ok=True)

    ann = load_deam_annotations(Path(a.annotations))
    audio = {int(p.stem): p for p in Path(a.audio).rglob("*.mp3") if p.stem.isdigit()}
    df = ann[ann.song_id.isin(audio)].copy()
    print(f"\n{len(ann)} annotated songs, {len(audio)} mp3 files, {len(df)} matched.")
    print(f"valence_mean range {df.valence_mean.min():.2f}..{df.valence_mean.max():.2f} | "
          f"arousal_mean range {df.arousal_mean.min():.2f}..{df.arousal_mean.max():.2f}")

    v_cut = a.midpoint if a.split == "midpoint" else df.valence_mean.median()
    a_cut = a.midpoint if a.split == "midpoint" else df.arousal_mean.median()
    print(f"Quadrant cut-offs ({a.split}): valence {v_cut:.2f}, arousal {a_cut:.2f}")
    df["valence"] = np.where(df.valence_mean >= v_cut, "Positive", "Negative")
    df["arousal"] = np.where(df.arousal_mean >= a_cut, "High", "Low")
    df["quadrant"] = [QUADRANTS[(v, r)] for v, r in zip(df.valence, df.arousal)]
    print("\nFull-set quadrant counts:\n" + df.quadrant.value_counts().to_string())

    parts = [g.sample(n=min(a.per_quadrant, len(g)), random_state=a.seed)
             for _, g in df.groupby("quadrant")]
    sub = pd.concat(parts).sort_values("song_id").reset_index(drop=True)
    sub.insert(0, "item_id", [f"mus_{i:05d}" for i in sub.song_id])

    ok, rows = [], []
    for r in tqdm(sub.itertuples(), total=len(sub), desc="Spectrograms"):
        try:
            y = load_audio(audio[r.song_id])
            if len(y) < SR:                       # < 1 s: unusable
                raise ValueError("audio too short")
            thumb, arr = spec_to_outputs(log_mel(y))
            thumb.save(out / "thumbs" / f"{r.item_id}.jpg", quality=90)
            np.save(out / "mels" / f"{r.item_id}.npy", arr)
            ok.append(r.item_id)
        except Exception as e:
            print(f"  skipped {r.item_id}: {e}")
    sub = sub[sub.item_id.isin(ok)].copy()
    sub["thumb_path"] = "thumbs/" + sub.item_id + ".jpg"
    sub["mel_path"] = "mels/" + sub.item_id + ".npy"
    sub["audio_path"] = [str(audio[i]) for i in sub.song_id]
    sub["modality"] = "song"
    sub.to_csv(out / "metadata.csv", index=False, encoding="utf-8")
    print(f"\nSaved {len(sub)} songs -> {out / 'metadata.csv'}")
    print(sub.quadrant.value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("art", help="prepare EmoArt-5k paintings")
    p.add_argument("--annotations", required=True)
    p.add_argument("--tarball", required=True)
    p.add_argument("--out", default="data/art")
    p.add_argument("--per-quadrant", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=run_art)
    m = sp.add_parser("music", help="prepare DEAM songs as Mel spectrograms")
    m.add_argument("--audio", required=True, help="folder containing the .mp3 files")
    m.add_argument("--annotations", required=True, help="folder with the song_level CSVs")
    m.add_argument("--out", default="Data/music")
    m.add_argument("--per-quadrant", type=int, default=400)
    m.add_argument("--split", choices=["midpoint", "median"], default="midpoint")
    m.add_argument("--midpoint", type=float, default=5.0)
    m.add_argument("--seed", type=int, default=42)
    m.set_defaults(fn=run_music)
    args = ap.parse_args()
    args.fn(args)
