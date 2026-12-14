"""
scripts/download_annotation_videos.py
----------------------------
Downloads, timed, the audio of every video of the labeled pairs (annotation files), for the
comparison of the matching methods (scripts/matching_methods_comparison.py).
These are the downloads of the Whisper pipeline, so download_s is the download cost of both
Panako and Whisper.

Output:
  - AUDIO_DIR/<yt|tt>_<videoId>.<ext>   YouTube: audio only (mp3); TikTok: the video (mp4).
                                        The prefix: Panako reads a purely numeric file name as an
                                        integer id, which TikTok ids overflow.
  - audio_manifest                           one row per video: videoId, platform, status
                                        (ok / unavailable / failed), path, download_s

Resumable: videos ok or unavailable in the audio manifest are skipped, failed ones are retried.

Usage: python -m scripts.download_annotation_videos
"""
import glob
import os
import shutil
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

if os.path.isdir("../data/"):
    os.chdir("../")

from src.tiktok_videos_downloader import TikTokDownloader
from src.utils import video_url, get_platform
from src.youtube_videos_downloader import YouTubeDownloader
from scripts.train_matching_model import ANNOTATION_DIR

AUDIO_DIR = "data/fingerprinting/audio"
TMP_DIR = f"{AUDIO_DIR}/_tmp"
COOKIES_PATH = "data/yt_cookies.txt"
BROWSER = "firefox"  # browser whose cookies the TikTok downloader uses
PREFIX = {"youtube": "yt", "tiktok": "tt"}
ANNOTATION_FILES = ["pairs_diff_channels_yt_pp_yt_nm_2024_k3_labeled",
                    "pairs_same_actor_yt_tt_nm_2024_k3_labeled",
                    "pairs_same_actor_yt_tt_pp_2024_k3_labeled",
                    "pairs_yt_same_channel_nm_2024_k3_labeled",
                    "pairs_yt_same_channel_pp_2024_k3_labeled"]


def annotation_pairs() -> pd.DataFrame:
    """All the pairs of the annotation files (labeled or not): family, id1, id2, Label."""
    frames = []
    pairs_families = ["pairs_diff_channels_yt_pp_yt_nm_2024_k3_labeled",
                      "pairs_same_actor_yt_tt_nm_2024_k3_labeled",
                      "pairs_same_actor_yt_tt_pp_2024_k3_labeled",
                      "pairs_yt_same_channel_nm_2024_k3_labeled",
                      "pairs_yt_same_channel_pp_2024_k3_labeled"]
    for pairs_family in (pairs_families):
        df = pd.read_excel(f"{ANNOTATION_DIR}/{pairs_family}.xlsx", dtype=str)
        frames.append(df[["id1", "id2", "Label"]].assign(family=pairs_family))
    return pd.concat(frames, ignore_index=True)


def tiktok_usernames() -> dict:
    usernames = {}
    for path in glob.glob("data/tiktok/videos/*_videos_*.jsonl"):
        df = pd.read_json(path, lines=True, dtype={"id": str})
        usernames.update(zip(df["id"], df["username"]))
    return usernames


def fetch(video_id: str, platform: str, youtube_dl, tiktok_dl, usernames: dict) -> tuple:
    """Downloads one video: returns (status, path), status ok / unavailable / failed."""
    try:
        if platform == "youtube":
            path = youtube_dl.download_audio_cli(video_id, cookies_path=COOKIES_PATH)
            if path == "unavailable":
                return "unavailable", ""
        else:
            path = tiktok_dl.download(video_url(video_id, usernames.get(video_id, "user")))
    except Exception as exc:  # the downloaders raise several error types; the run goes on
        tqdm.write(f"{platform} {video_id}: {type(exc).__name__}: {str(exc)[:200]}")
        return "failed", ""
    if path is None:
        return "failed", ""
    dst = f"{AUDIO_DIR}/{PREFIX[platform]}_{Path(path).name}"
    shutil.move(path, dst)
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    return "ok", dst


def main():
    pairs = annotation_pairs()
    ids = sorted(set(pairs["id1"]) | set(pairs["id2"]))
    audio_manifest_path = "data/fingerprinting/audio_manifest.csv"
    downloads = (pd.read_csv(audio_manifest_path, dtype={"videoId": str}) if os.path.isfile(audio_manifest_path)
                 else pd.DataFrame(columns=["videoId", "platform", "status", "path", "download_s"]))
    done = set(downloads.loc[downloads["status"].isin(["ok", "unavailable"]), "videoId"])
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} labeled videos, {len(todo)} to download")

    os.makedirs(AUDIO_DIR, exist_ok=True)
    youtube_dl = YouTubeDownloader(output_dir=TMP_DIR, quality="audio-only")
    tiktok_dl = TikTokDownloader(output_dir=TMP_DIR, browser=BROWSER)
    usernames = tiktok_usernames()
    rows = []
    for n, video_id in enumerate(tqdm(todo)):
        platform = get_platform(video_id)
        start = time.perf_counter()
        status, path = fetch(video_id, platform, youtube_dl, tiktok_dl, usernames)
        rows.append({"videoId": video_id, "platform": platform, "status": status, "path": path,
                     "download_s": round(time.perf_counter() - start, 2)})
        if n % 20 == 19 or n == len(todo) - 1:  # save regularly, the run is long
            downloads = pd.concat([downloads, pd.DataFrame(rows)]).drop_duplicates("videoId", keep="last")
            downloads.to_csv(audio_manifest_path, index=False)
            rows = []
    print(downloads[downloads["videoId"].isin(ids)]["status"].value_counts().to_string())


if __name__ == "__main__":
    main()