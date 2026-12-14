"""
scripts/matching_methods_comparison.py
----------------------------
Runs the two matching methods, transcript matching and audio fingerprinting (Panako), on the
labeled pairs of the annotation files, and measures what each one costs. Accuracy, precision,
recall... are computed from the outputs in a notebook.
Run scripts/download_annotation_videos.py first.

Pairs compared: the labeled pairs (one row per unordered pair, first file wins) whose two videos
have their audio downloaded and a transcript of more than MIN_TRANSCRIPT_LENGTH characters.

Stages:
  1. transcript matching    FEATURE_COLUMNS of each pair (as train_matching_model), then the
                            logistic regression in 5-fold stratified CV (the pairs are the model's
                            training data): out-of-fold probability, and prediction at the
                            best-F1 threshold of the training folds
  2. Panako fingerprinting  every audio file stored in a fresh database (PANAKO_DIR)
  3. Panako matching        every audio file queried against the database; score of a pair: the
                            highest match_score between its two videos, either direction (0: no match)
  4. Whisper                the videos whose transcript comes from Whisper (youtube-transcript-api
                            failed / TikTok voice_to_text was empty) are transcribed again, timed,
                            with the settings of collect_missing_transcripts. Long: resumable.
Stages 1-3 each run in a fresh process, measured: wall time, CPU time (the process and its
subprocesses, e.g. the Panako JVM), peak memory, disk.

Outputs (OUT_DIR):
  pairs.csv           one row per pair: id1, id2, Label, family, label_binary, the transcript
                      features, transcript_proba, transcript_pred, panako_score
  videos.csv          one row per video: videoId, platform, duration_s, transcript_source
                      (api / whisper), download_s, whisper_s, whisper_cpu_s (whisper videos)
  resources.csv       one row per stage 1-3: stage, n, wall_s, cpu_s, peak_memory_mb, disk_mb
  panako_matches.csv  every row returned by the Panako queries

Usage: python -m scripts.matching_methods_comparison
"""
import glob
import json
import os
import resource
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

if os.path.isdir("../data/"):
    os.chdir("../")

from src import panako_wrapper
from src.transcript_matching import PAIR_FEATURES, extract_short_transcript, pair_features
from scripts.download_annotation_videos import annotation_pairs
from scripts.train_matching_model import CUT_LENGTH, FEATURE_COLUMNS, load_all_transcripts

AUDIO_MANIFEST = "data/fingerprinting/audio_manifest.csv"
OUT_DIR = "data/fingerprinting/comparison"
PANAKO_DIR = "data/fingerprinting/panako"
PANAKO_CONFIG = [f"PANAKO_LMDB_FOLDER={os.path.abspath(PANAKO_DIR)}/db",
                 f"PANAKO_CACHE_FOLDER={os.path.abspath(PANAKO_DIR)}/cache"]
MIN_TRANSCRIPT_LENGTH = 50
N_FOLDS = 5
SEED = 0
# id, transcript and duration columns of the video files
VIDEO_COLUMNS = {"youtube": ("videoId", "transcript", "duration"),
                 "tiktok": ("id", "voice_to_text", "video_duration")}


# ── Pairs ─────────────────────────────────────────────────────────────────────

def compared_pairs(audio: dict, transcripts: dict) -> pd.DataFrame:
    pairs = annotation_pairs().dropna(subset=["Label"])
    pairs["label_binary"] = (~pairs["Label"].astype(str).isin(["No", "0"])).astype(int)
    pairs["key"] = [frozenset(p) for p in zip(pairs["id1"], pairs["id2"])]
    n_conflicts = int((pairs.groupby("key")["label_binary"].nunique() > 1).sum())
    if n_conflicts:
        print(f"{n_conflicts} pairs labeled differently in two files: first label kept")
    pairs = pairs.drop_duplicates("key")

    has_audio = pairs["id1"].isin(audio) & pairs["id2"].isin(audio)
    long_enough = lambda ids: ids.map(lambda i: len(transcripts.get(i, "")) > MIN_TRANSCRIPT_LENGTH)
    has_transcripts = long_enough(pairs["id1"]) & long_enough(pairs["id2"])
    print(f"{len(pairs)} labeled pairs: {int((~has_audio).sum())} without both audio files, "
          f"{int((~has_transcripts).sum())} without both transcripts -> "
          f"{int((has_audio & has_transcripts).sum())} compared")
    return pairs[has_audio & has_transcripts].reset_index(drop=True)


# ── Measuring a stage in a fresh process ──────────────────────────────────────

def _measure(fn, *args):
    """Runs in the child process: fn(*args), and the resources it used."""
    before = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    result = fn(*args)
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = sum((a.ru_utime + a.ru_stime) - (b.ru_utime + b.ru_stime) for a, b in zip(after, before))
    rss_unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KB on Linux
    peak_mb = max(after[0].ru_maxrss, after[1].ru_maxrss) * rss_unit / 2 ** 20
    return result, {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "peak_memory_mb": round(peak_mb)}


def measured(fn, *args):
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(_measure, fn, *args).result()


def disk_mb(path: str) -> float:
    return round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2 ** 20, 1)


# ── 1. Transcript matching ────────────────────────────────────────────────────

def transcript_features(transcripts1: list, transcripts2: list) -> pd.DataFrame:
    """The features of each pair, as train_matching_model.add_ratio_features, in one process."""
    rows = []
    for t1, t2 in zip(transcripts1, transcripts2):
        cut_t1 = pair_features(extract_short_transcript(t1, CUT_LENGTH), t2)
        cut_t2 = pair_features(t1, extract_short_transcript(t2, CUT_LENGTH))
        rows.append({**{f"{f}_cut_t1": v for f, v in zip(PAIR_FEATURES, cut_t1)},
                     **{f"{f}_cut_t2": v for f, v in zip(PAIR_FEATURES, cut_t2)}})
    return pd.DataFrame(rows)


def best_f1_threshold(y_true, scores) -> float:
    """Midpoint between the F1-maximizing threshold and the one just below it (as train_matching_model)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = np.nan_to_num(2 * prec * rec / (prec + rec))
    i = int(np.argmax(f1[:-1]))
    return float(np.mean([thr[i], thr[i - 1]])) if i > 0 else float(thr[0])


def transcript_matching(pairs: pd.DataFrame, transcripts: dict) -> tuple:
    """Returns the features, the out-of-fold probability and prediction, and the resources used."""
    t1, t2 = pairs["id1"].map(transcripts).tolist(), pairs["id2"].map(transcripts).tolist()
    features, usage = measured(transcript_features, t1, t2)
    usage["disk_mb"] = round(sum(len(t.encode()) for t in set(t1) | set(t2)) / 2 ** 20, 1)

    y = pairs["label_binary"]
    proba, predicted = np.zeros(len(pairs)), np.zeros(len(pairs), dtype=int)
    for train_idx, test_idx in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(features, y):
        model = LogisticRegression().fit(features.loc[train_idx, FEATURE_COLUMNS], y[train_idx])
        thr = best_f1_threshold(y[train_idx], model.predict_proba(features.loc[train_idx, FEATURE_COLUMNS])[:, 1])
        proba[test_idx] = model.predict_proba(features.loc[test_idx, FEATURE_COLUMNS])[:, 1]
        predicted[test_idx] = (proba[test_idx] > thr).astype(int)
    return features, proba, predicted, {"stage": "transcript matching", "n": len(pairs), **usage}


# ── 2-3. Panako fingerprinting and matching ───────────────────────────────────

def panako_store(paths: list, config: list) -> str:
    return panako_wrapper.store(paths, config=config)


def panako_query(paths: list, config: list) -> pd.DataFrame:
    return panako_wrapper.query(paths, config=config)


def panako(pairs: pd.DataFrame, audio: dict) -> tuple:
    """Returns the score of each pair, and the resources used by the fingerprinting and the matching."""
    shutil.rmtree(PANAKO_DIR, ignore_errors=True)  # fresh database: stored fingerprints = these videos only
    os.makedirs(PANAKO_DIR)
    paths = [audio[i] for i in sorted(set(pairs["id1"]) | set(pairs["id2"]))]
    _, store_usage = measured(panako_store, paths, PANAKO_CONFIG)
    store_usage["disk_mb"] = disk_mb(PANAKO_DIR)
    print(f"  fingerprinting: {store_usage}")
    matches, query_usage = measured(panako_query, paths, PANAKO_CONFIG)
    print(f"  matching: {query_usage}")
    matches.to_csv(f"{OUT_DIR}/panako_matches.csv", index=False)

    # no match: Panako returns a row with match_path "null"; self match: the query file itself
    path2id = {str(Path(p).resolve()): i for i, p in audio.items()}
    matches = matches[matches["match_path"] != "null"].copy()
    matches["query_id"] = matches["query_path"].map(path2id)
    matches["match_id"] = matches["match_path"].map(path2id)
    matches = matches[matches["query_id"] != matches["match_id"]]
    best = {}
    for q, m, score in zip(matches["query_id"], matches["match_id"], matches["match_score"]):
        key = frozenset((q, m))
        best[key] = max(best.get(key, 0), score)
    scores = pairs["key"].map(lambda k: best.get(k, 0))
    return (scores, {"stage": "panako fingerprinting", "n": len(paths), **store_usage},
            {"stage": "panako matching", "n": len(paths), **query_usage})


# ── 4. Whisper ────────────────────────────────────────────────────────────────

def transcript_source(video_id: str, platform: str, transcript) -> str:
    """whisper when the transcript of the video file is the Whisper output, api otherwise."""
    path = f"data/{platform}/videos/transcripts/{video_id}.json"
    if not os.path.isfile(path) or not isinstance(transcript, str):
        return "api"
    with open(path) as f:
        return "whisper" if json.load(f)["text"].strip() == transcript.strip() else "api"


def video_table(ids: set, manifest: pd.DataFrame) -> pd.DataFrame:
    """platform, duration, transcript source and download time of the videos, with the Whisper
    times of the previous runs."""
    frames = []
    for platform, (id_col, transcript_col, duration_col) in VIDEO_COLUMNS.items():
        for path in glob.glob(f"data/{platform}/videos/*_videos_20*.jsonl"):
            df = pd.read_json(path, lines=True, dtype={id_col: str})
            df = df[df[id_col].isin(ids)]
            frames.append(pd.DataFrame({
                "videoId": df[id_col], "platform": platform, "duration_s": df[duration_col],
                "transcript_source": [transcript_source(i, platform, t) for i, t in zip(df[id_col], df[transcript_col])]}))
    videos = pd.concat(frames).drop_duplicates("videoId").reset_index(drop=True)
    videos["download_s"] = videos["videoId"].map(dict(zip(manifest["videoId"], manifest["download_s"])))

    out = f"{OUT_DIR}/videos.csv"
    previous = (pd.read_csv(out, dtype={"videoId": str}) if os.path.isfile(out)
                else pd.DataFrame(columns=["videoId", "whisper_s", "whisper_cpu_s"])).set_index("videoId")
    videos["whisper_s"] = videos["videoId"].map(previous["whisper_s"]).astype(float)
    videos["whisper_cpu_s"] = videos["videoId"].map(previous["whisper_cpu_s"]).astype(float)
    return videos


def time_whisper(videos: pd.DataFrame, audio: dict):
    """Transcribes, timed, the whisper videos not timed yet; videos.csv is saved after each one."""
    todo = videos.index[(videos["transcript_source"] == "whisper") & videos["whisper_s"].isna()]
    print(f"  {int((videos['transcript_source'] == 'whisper').sum())} whisper videos, {len(todo)} to time")
    if len(todo):
        # imported here: the measured stages run in spawned processes, which import this module
        # again; Whisper loaded at the top would weigh on their memory
        from faster_whisper import WhisperModel
        from src.whisper_transcription import transcribe_video
        from scripts.collect_missing_transcripts import WHISPER_MODEL_ARGS

        model = WhisperModel(**WHISPER_MODEL_ARGS)  # loading the model is not counted
        transcribe_video(Path(audio[videos.at[todo[0], "videoId"]]), model, language="fr")  # untimed warm-up run
        for i in tqdm(todo):
            wall, cpu = time.perf_counter(), time.process_time()  # process_time: CPU of all Whisper threads
            transcribe_video(Path(audio[videos.at[i, "videoId"]]), model, language="fr")
            videos.loc[i, ["whisper_s", "whisper_cpu_s"]] = (round(time.perf_counter() - wall, 1),
                                                             round(time.process_time() - cpu, 1))
            videos.to_csv(f"{OUT_DIR}/videos.csv", index=False)
    videos.to_csv(f"{OUT_DIR}/videos.csv", index=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = pd.read_csv(AUDIO_MANIFEST, dtype={"videoId": str})
    downloaded = manifest[manifest["status"] == "ok"]
    audio = dict(zip(downloaded["videoId"], downloaded["path"]))
    all_transcripts = load_all_transcripts()
    transcripts = dict(zip(all_transcripts["videoId"], all_transcripts["transcript_clean"]))
    pairs = compared_pairs(audio, transcripts)

    print("1. Transcript matching")
    features, pairs["transcript_proba"], pairs["transcript_pred"], transcript_usage = transcript_matching(pairs, transcripts)
    print(f"  {transcript_usage}")

    print("2-3. Panako fingerprinting and matching")
    pairs["panako_score"], store_usage, query_usage = panako(pairs, audio)
    pd.concat([pairs.drop(columns="key"), features], axis=1).to_csv(f"{OUT_DIR}/pairs.csv", index=False)
    pd.DataFrame([transcript_usage, store_usage, query_usage]).to_csv(f"{OUT_DIR}/resources.csv", index=False)

    print("4. Whisper")
    videos = video_table(set(pairs["id1"]) | set(pairs["id2"]), manifest)
    time_whisper(videos, audio)
    print(f"-> {OUT_DIR}/pairs.csv, videos.csv, resources.csv, panako_matches.csv")


if __name__ == "__main__":
    main()

