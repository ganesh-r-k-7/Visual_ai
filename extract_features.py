"""extract_features.py - cache features aligned row-by-row with metadata.csv.

Usage (run from the project root; audio_path in metadata is relative to it):
    python extract_features.py art --art-dir Data/art --out Data/features
    python extract_features.py music --music-dir Data/music --out Data/features

Outputs (Data/features/):
    art_ids.npy        item_ids, same order as metadata.csv
    art_colorhist.npy  HSV histogram (8x4x4 = 128 dims, L1-normalised)
    art_stats.npy      interpretable stats, columns listed in art_stats_columns.txt
    art_clip.npy       CLIP ViT-B/32 image embeddings (512 dims, L2-normalised)
"""
import argparse
import os
import subprocess

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

STAT_COLUMNS = ["brightness", "saturation", "warmth", "contrast", "colorfulness"]


def color_features(img):
    """Return (128-d HSV histogram, 5 interpretable stats) for a PIL image."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    hsv = np.asarray(img.convert("RGB").convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()

    hist, _ = np.histogramdd(
        np.stack([h, s, v], axis=1),
        bins=(8, 4, 4),
        range=((0, 1), (0, 1), (0, 1)),
    )
    hist = hist.ravel()
    hist = hist / max(hist.sum(), 1e-9)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    rg, yb = r - g, 0.5 * (r + g) - b
    stats = [
        float(v.mean()),                      # brightness
        float(s.mean()),                      # saturation
        float((r - b).mean()),                # warmth: >0 reddish, <0 bluish
        float(gray.std()),                    # contrast
        float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
              + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)),  # Hasler-Suesstrunk
    ]
    return hist.astype(np.float32), np.array(stats, dtype=np.float32)


def run_art(art_dir, out_dir, batch_size=32, skip_clip=False):
    os.makedirs(out_dir, exist_ok=True)
    meta = pd.read_csv(os.path.join(art_dir, "metadata.csv"))
    paths = [os.path.join(art_dir, p) for p in meta["thumb_path"]]
    np.save(os.path.join(out_dir, "art_ids.npy"), meta["item_id"].to_numpy().astype(str))

    hists, stats = [], []
    for p in tqdm(paths, desc="Colour features"):
        with Image.open(p) as im:
            hh, ss = color_features(im)
        hists.append(hh)
        stats.append(ss)
    np.save(os.path.join(out_dir, "art_colorhist.npy"), np.stack(hists))
    np.save(os.path.join(out_dir, "art_stats.npy"), np.stack(stats))
    with open(os.path.join(out_dir, "art_stats_columns.txt"), "w") as f:
        f.write("\n".join(STAT_COLUMNS))

    if skip_clip:
        return

    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai"
    )
    model.eval()
    embs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(paths), batch_size), desc="CLIP"):
            batch = []
            for p in paths[i:i + batch_size]:
                with Image.open(p) as im:
                    batch.append(preprocess(im.convert("RGB")))
            e = model.encode_image(torch.stack(batch))
            e = e / e.norm(dim=-1, keepdim=True)
            embs.append(e.cpu().numpy())
    np.save(os.path.join(out_dir, "art_clip.npy"), np.concatenate(embs).astype(np.float32))
    print("Saved art features to", out_dir)


# ---------------------------------------------------------------- music
SR, N_FFT, HOP, N_MFCC = 22050, 2048, 512, 20   # must match prepare_dataset.py
AUDIO_COLUMNS = ["rms_db", "rms_db_std", "centroid_hz", "rolloff_hz", "zcr"]


def _dct_matrix(n_in, n_out):
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    d = np.cos(np.pi / n_in * (n + 0.5) * k) * np.sqrt(2.0 / n_in)
    d[0] /= np.sqrt(2.0)
    return d.astype(np.float32)


def mfcc_stats(mel):
    """mel: (128, T) in 0..1 (per-clip normalised log-mel, 80 dB range).
    Returns mean+std over time of MFCC 1..20 (40 dims). MFCC 0 is dropped:
    it is the overall level, which per-clip normalisation already removed."""
    db = mel.astype(np.float32) * 80.0
    c = (_dct_matrix(db.shape[0], N_MFCC + 1) @ db)[1:]
    return np.concatenate([c.mean(axis=1), c.std(axis=1)]).astype(np.float32)


def decode_audio(path, seconds=45):
    cmd = ["ffmpeg", "-v", "error", "-t", str(seconds), "-i", path,
           "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def audio_stats(y):
    """Real-unit stats from raw audio: loudness, its variation, brightness."""
    y = np.pad(y, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, N_FFT)[::HOP]
    rms_db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1))
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    centroid = (spec * freqs).sum(axis=1) / (spec.sum(axis=1) + 1e-9)
    cum = np.cumsum(spec, axis=1)
    rolloff = freqs[(cum >= 0.85 * cum[:, -1:]).argmax(axis=1)]
    zcr = (np.diff(np.signbit(frames).astype(np.int8), axis=1) != 0).mean(axis=1)
    keep = rms_db > rms_db.max() - 40          # ignore near-silent frames
    return np.array([rms_db.mean(), rms_db.std(), centroid[keep].mean(),
                     rolloff[keep].mean(), zcr[keep].mean()], dtype=np.float32)


def run_music(music_dir, out_dir, batch_size=32, skip_cnn=False, skip_audio=False):
    os.makedirs(out_dir, exist_ok=True)
    meta = pd.read_csv(os.path.join(music_dir, "metadata.csv"))
    np.save(os.path.join(out_dir, "music_ids.npy"), meta["item_id"].to_numpy().astype(str))

    mfcc = [mfcc_stats(np.load(os.path.join(music_dir, p)))
            for p in tqdm(meta["mel_path"], desc="MFCC")]
    np.save(os.path.join(out_dir, "music_mfcc.npy"), np.stack(mfcc))

    if not skip_audio:
        stats = []
        for p in tqdm(meta["audio_path"], desc="Audio stats (ffmpeg)"):
            try:
                stats.append(audio_stats(decode_audio(p)))
            except Exception as e:
                print("skipped", p, e)
                stats.append(np.full(len(AUDIO_COLUMNS), np.nan, dtype=np.float32))
        np.save(os.path.join(out_dir, "music_audiostats.npy"), np.stack(stats))
        with open(os.path.join(out_dir, "music_audiostats_columns.txt"), "w") as f:
            f.write("\n".join(AUDIO_COLUMNS))

    if not skip_cnn:
        import torch
        import torchvision
        from torchvision import transforms as T
        weights = torchvision.models.ResNet18_Weights.DEFAULT
        model = torchvision.models.resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval()
        tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        paths = [os.path.join(music_dir, p) for p in meta["thumb_path"]]
        embs = []
        with torch.no_grad():
            for i in tqdm(range(0, len(paths), batch_size), desc="CNN"):
                batch = []
                for p in paths[i:i + batch_size]:
                    with Image.open(p) as im:
                        batch.append(tf(im.convert("RGB")))
                e = model(torch.stack(batch))
                e = e / e.norm(dim=-1, keepdim=True)
                embs.append(e.numpy())
        np.save(os.path.join(out_dir, "music_cnn.npy"), np.concatenate(embs).astype(np.float32))
    print("Saved music features to", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("art")
    a.add_argument("--art-dir", default="Data/art")
    a.add_argument("--out", default="Data/features")
    a.add_argument("--batch-size", type=int, default=32)
    a.add_argument("--skip-clip", action="store_true")
    m = sub.add_parser("music")
    m.add_argument("--music-dir", default="Data/music")
    m.add_argument("--out", default="Data/features")
    m.add_argument("--batch-size", type=int, default=32)
    m.add_argument("--skip-cnn", action="store_true")
    m.add_argument("--skip-audio", action="store_true")
    args = ap.parse_args()
    if args.cmd == "music":
        run_music(args.music_dir, args.out, args.batch_size, args.skip_cnn, args.skip_audio)
    elif args.cmd == "art":
        run_art(args.art_dir, args.out, args.batch_size, args.skip_clip)
