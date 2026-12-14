"""
scripts/create_vid_pairs_to_be_annotated.py
----------------------------
Builds the pairs to annotate for the matching model, with a bucket design: for each
family of pairs and each group (channel, politician/party channel, or party), the first
PAIRS_PER_BUCKET pairs found in each similarity bucket, scanning the videos in file order.
The bucket of a pair comes from its fuzzy partial ratio:
    high >= HIGH (90 same channel, 80 otherwise) | middle-high >= 50 | middle-low >= 10 | low < 10

Pairs already labeled (SEED files) keep their slot and their label (round 1); the other
slots are filled by continuing the same scan, skipping pairs already taken (round 2, Label
empty). The result is "the first PAIRS_PER_BUCKET pairs of each bucket and group".

Families:
  same channel (YouTube)   Short x regular video of the same channel (group: channelTitle)
  diff channel (YouTube)   news video mentioning a politician/party x that politician's/party's
                           video within one week (group: the politician/party channel)
  YouTube x TikTok         TikTok x YouTube video of the same party (pp) or channel (news),
                           within one week (group: party / name_standard)

Output per family: <ANNOTATION_DIR>/<family>_k<PAIRS_PER_BUCKET>.xlsx with
group, bucket, slot, id1, id2, url1, url2, score, Label, round.

Usage: python -m scripts.create_vid_pairs_to_be_annotated [--family NAME ...]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from fuzzywuzzy import fuzz
from tqdm import tqdm

if os.path.isdir("../data/"):
    os.chdir("../")

from src.transcript_matching import extract_short_transcript, filter_small_transcripts
from src.utils import video_url
from scripts.create_all_vid_pairs import is_party_in_ner, is_polit_in_ner
from scripts.project_config import get_politician2party
from scripts.train_matching_model import ANNOTATION_DIR

PAIRS_PER_BUCKET = 3
BUCKETS = ("highpair", "middlehighpair", "middlelowpair", "lowpair")
SHORT_LENGTH = 2000      # characters compared: of the longer video (diff channel, YouTube x TikTok), of the Short (same channel)
MAX_SHORTS = 100         # same channel: Shorts scanned per channel
WORKERS = max(1, (os.cpu_count() or 2) - 1)  # same channel: channels scanned in parallel
MAX_SCANNED = 500        # diff channel / YouTube x TikTok: videos scanned per group
WINDOW = pd.Timedelta(weeks=1)
SEED_DIR = f"{ANNOTATION_DIR}/initial_k1"

# family -> kind of pairs, year, channel type, first-round labeled file (in SEED_DIR)
FAMILIES = {
    "pairs_yt_same_channel_nm_2024": dict(kind="same_channel", year="2024", channel_type="news",
                                          seed="pairs_yt_same_channel_nm_2024_labeled.xlsx"),
    "pairs_yt_same_channel_pp_2024": dict(kind="same_channel", year="2024", channel_type="pp",
                                          seed="pairs_yt_same_channel_pp_2024_labeled.xlsx"),
    "pairs_diff_channels_yt_pp_yt_nm_2024": dict(kind="diff_channel", year="2024",
                                                 seed="pairs_diff_channels_yt_pp_yt_nm_2024_labeled.xlsx"),
    "pairs_same_actor_yt_tt_pp_2024": dict(kind="yt_tt", year="2024", channel_type="pp",
                                           seed="pairs_same_actor_yt_tt_pp_2024_labeled.xlsx"),
    "pairs_same_actor_yt_tt_nm_2024": dict(kind="yt_tt", year="2024", channel_type="news", seed=None),
}
HIGH = {"same_channel": 90, "diff_channel": 80, "yt_tt": 80}


def bucket_of(score: float, high: int) -> str:
    if score >= high:
        return "highpair"
    if score >= 50:
        return "middlehighpair"
    if score >= 10:
        return "middlelowpair"
    return "lowpair"


def clean_id(x) -> str:
    return (str(x).replace("www.youtube.com/shorts/", "").replace("www.youtube.com/watch?v=", "")
            .replace("www.tiktok.com/@user/video/", ""))


class Slots:
    """PAIRS_PER_BUCKET slots per (group, bucket); seeded (labeled) pairs are always kept."""

    def __init__(self, high: int):
        self.high = high
        self.rows = {}      # group -> bucket -> list of pair dicts
        self.taken = set()  # pairs already in a slot, as unordered id pairs

    def add(self, group, id1, id2, score, label=None, round_=2, seed=False):
        key = frozenset((str(id1), str(id2)))
        if key in self.taken:
            return
        bucket = bucket_of(score, self.high) if pd.notna(score) else "unknown"
        slots = self.rows.setdefault(group, {b: [] for b in BUCKETS}).setdefault(bucket, [])
        if len(slots) >= PAIRS_PER_BUCKET and not seed:
            return
        slots.append({"id1": str(id1), "id2": str(id2), "score": score, "Label": label, "round": round_})
        self.taken.add(key)

    def full(self, group) -> bool:
        return group in self.rows and all(len(self.rows[group].get(b, [])) >= PAIRS_PER_BUCKET for b in BUCKETS)

    def to_frame(self, usernames: dict) -> pd.DataFrame:
        rows = []
        for group, buckets in self.rows.items():
            for bucket, pairs in buckets.items():
                for slot, pair in enumerate(pairs, start=1):
                    rows.append({"group": group, "bucket": bucket, "slot": slot, **pair,
                                 "url1": video_url(pair["id1"], usernames.get(pair["id1"], "user")),
                                 "url2": video_url(pair["id2"], usernames.get(pair["id2"], "user"))})
        cols = ["group", "bucket", "slot", "id1", "id2", "url1", "url2", "score", "Label", "round"]
        return pd.DataFrame(rows, columns=cols)


# ── Data ──────────────────────────────────────────────────────────────────────

def load_youtube(year: str, channel_type: str) -> pd.DataFrame:
    df = pd.read_json(f"data/youtube/videos/{channel_type}_videos_{year}.jsonl", lines=True, dtype={"videoId": str})
    df["publishedAt"] = pd.to_datetime(df["publishedAt"], utc=True)
    return df


def load_tiktok(year: str, channel_type: str) -> pd.DataFrame:
    df = pd.read_json(f"data/tiktok/videos/{channel_type}_videos_{year}.jsonl", lines=True, dtype={"id": str})
    df["create_time"] = pd.to_datetime(df["create_time"], utc=True)
    return df


# ── Scans (file order, as in the first round) ─────────────────────────────────

def scan_one_channel(high: int, channel: str, seeded: dict, shorts: list, rvs: list) -> list:
    """Same-channel scan of one channel, run in a worker process.
    seeded: the channel's slots after seeding; shorts / rvs: (videoId, transcript) in file order.
    The Short transcript is cut to SHORT_LENGTH, the regular video transcript is kept whole.
    Returns the (id1, id2, score) pairs that took a slot, in scan order."""
    tqdm.write(f"start: {channel} ({len(shorts)} Shorts x {len(rvs)} regular videos)")
    local = Slots(high)
    local.rows[channel] = {bucket: list(pairs) for bucket, pairs in seeded.items()}
    local.taken = {frozenset((p["id1"], p["id2"])) for pairs in seeded.values() for p in pairs}
    added = []
    for i, (short_id, short_text) in enumerate(shorts):
        if local.full(channel) or i > MAX_SHORTS:
            break
        short_text = extract_short_transcript(short_text, SHORT_LENGTH)
        for rv_id, rv_text in rvs:
            score = fuzz.partial_ratio(short_text, rv_text)
            n_taken = len(local.taken)
            local.add(channel, short_id, rv_id, score)
            if len(local.taken) > n_taken:
                added.append((short_id, rv_id, score))
            if local.full(channel):
                break
    return added


def scan_same_channel(slots: Slots, year: str, channel_type: str, checkpoint=None) -> dict:
    """Channels are independent, so they are scanned in parallel (WORKERS processes), each in file order.
    checkpoint: called after each finished channel (saves the pairs found so far)."""
    videos = filter_small_transcripts(load_youtube(year, channel_type))
    tasks = []
    for channel in videos["channelTitle"].dropna().unique():
        if slots.full(channel):
            continue
        sub = videos[videos["channelTitle"] == channel]
        shorts, rvs = sub[sub["isShort"] == True], sub[sub["isShort"] == False]
        if shorts.empty or rvs.empty:
            continue
        slots.rows.setdefault(channel, {b: [] for b in BUCKETS})  # output keeps the file order of channels
        tasks.append((channel, list(zip(shorts["videoId"], shorts["transcript"])),
                      list(zip(rvs["videoId"], rvs["transcript"]))))
    # biggest channels first, so that the long ones do not all end up at the end
    tasks.sort(key=lambda t: -min(len(t[1]), MAX_SHORTS + 1) * len(t[2]))
    print(f"{len(tasks)} channels to scan on {WORKERS} processes")

    with ProcessPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(scan_one_channel, slots.high, channel, slots.rows[channel], shorts, rvs): channel
                   for channel, shorts, rvs in tasks}
        progress = tqdm(as_completed(futures), total=len(futures))
        for future in progress:
            channel = futures[future]
            for id1, id2, score in future.result():
                slots.add(channel, id1, id2, score)
            progress.set_postfix_str(channel)
            progress.write(f"done: {channel}")
            if checkpoint:
                checkpoint()
    return {}


def scan_diff_channel(slots: Slots, year: str) -> dict:
    pp = filter_small_transcripts(load_youtube(year, "pp"))
    news = filter_small_transcripts(load_youtube(year, "news"))
    pp["transcript_short"] = pp["transcript"].apply(extract_short_transcript, args=(SHORT_LENGTH,))
    for channel in tqdm(pp["name_standard"].dropna().unique()):
        if slots.full(channel):
            continue
        # news videos mentioning the politician (NER), or the party for a party channel (as create_all_vid_pairs)
        if len(channel.split()) > 1:
            mentions = news["PER_clean"].apply(is_polit_in_ner, polit=channel)
        else:
            mentions = news["parties"].apply(is_party_in_ner, party=channel)
        news_videos = news[mentions]
        pp_videos = pp[pp["name_standard"] == channel]
        for i, (_, news_row) in enumerate(news_videos.iterrows()):
            if slots.full(channel) or i > MAX_SCANNED:
                break
            window = pp_videos[(pp_videos["publishedAt"] - news_row["publishedAt"]).abs() <= WINDOW]
            for _, pp_row in window.iterrows():
                slots.add(channel, news_row["videoId"], pp_row["videoId"],
                          fuzz.partial_ratio(news_row["transcript"], pp_row["transcript_short"]))
                if slots.full(channel):
                    break
    return {}


def yt_tt_groups(channel_type: str, df: pd.DataFrame) -> pd.Series:
    return df["name_standard"].map(get_politician2party()) if channel_type == "pp" else df["name_standard"]


def scan_yt_tt(slots: Slots, year: str, channel_type: str) -> dict:
    tt = filter_small_transcripts(load_tiktok(year, channel_type))
    yt = filter_small_transcripts(load_youtube(year, channel_type))
    yt["transcript_short"] = yt["transcript"].apply(extract_short_transcript, args=(SHORT_LENGTH,))
    tt["group"], yt["group"] = yt_tt_groups(channel_type, tt), yt_tt_groups(channel_type, yt)
    for group in tqdm(sorted(set(tt["group"].dropna()) & set(yt["group"].dropna()))):
        if slots.full(group):
            continue
        tt_sub, yt_sub = tt[tt["group"] == group], yt[yt["group"] == group]
        for i, (_, tt_row) in enumerate(tt_sub.iterrows()):
            if slots.full(group) or i > MAX_SCANNED:
                break
            window = yt_sub[(yt_sub["publishedAt"] - tt_row["create_time"]).abs() <= WINDOW]
            for _, yt_row in window.iterrows():
                slots.add(group, tt_row["id"], yt_row["videoId"],
                          fuzz.partial_ratio(tt_row["voice_to_text"], yt_row["transcript_short"]))
                if slots.full(group):
                    break
    return dict(zip(tt["id"], tt["username"]))


# ── Seeds: the pairs labeled in the first round ───────────────────────────────
def seed(slots: Slots, family: dict) -> int:
    path = f"{SEED_DIR}/{family['seed']}"
    if not family["seed"] or not os.path.isfile(path):
        return 0
    labeled = pd.read_excel(path, index_col=0).dropna(subset=["Label"])
    labeled["id1"], labeled["id2"] = labeled["id1"].apply(clean_id), labeled["id2"].apply(clean_id)
    year, kind = family["year"], family["kind"]

    if kind == "same_channel":
        # group: the channel of the Short in today's data (titles changed since for a few channels)
        videos = load_youtube(year, family["channel_type"])
        channel_of = dict(zip(videos["videoId"], videos["channelTitle"]))
        groups = [channel_of.get(i, g) for i, g in zip(labeled["id1"], labeled["party"])]
        scores = labeled["fw.partialratio"]
    elif kind == "diff_channel":
        # group: the politician/party channel of the pp video
        pp = load_youtube(year, "pp")
        channel_of = dict(zip(pp["videoId"], pp["name_standard"]))
        groups = [channel_of.get(i2, channel_of.get(i1, g)) for i1, i2, g in zip(labeled["id1"], labeled["id2"], labeled["party"])]
        scores = labeled["fw.partialratio"]
    else:
        # the first-round files only kept the ids: group from the data, score recomputed
        tt = load_tiktok(year, family["channel_type"]).set_index("id")
        yt = load_youtube(year, family["channel_type"]).set_index("videoId")
        tt["group"], yt["group"] = yt_tt_groups(family["channel_type"], tt), yt_tt_groups(family["channel_type"], yt)
        groups, scores = [], []
        for i1, i2 in zip(labeled["id1"], labeled["id2"]):
            tt_id, yt_id = (i1, i2) if i1 in tt.index else (i2, i1)
            if tt_id in tt.index and yt_id in yt.index:
                groups.append(tt.at[tt_id, "group"])
                scores.append(fuzz.partial_ratio(str(tt.at[tt_id, "voice_to_text"]),
                                                 extract_short_transcript(str(yt.at[yt_id, "transcript"]), SHORT_LENGTH)))
            else:
                groups.append(None)
                scores.append(float("nan"))

    for group, id1, id2, score, label in zip(groups, labeled["id1"], labeled["id2"], scores, labeled["Label"]):
        slots.add(group, id1, id2, score, label=label, round_=1, seed=True)
    return len(labeled)


SCANS = {"same_channel": scan_same_channel, "diff_channel": scan_diff_channel, "yt_tt": scan_yt_tt}


# ── Round-2 labels already given in a previous output of this script ──────────
def previous_round2_labels(name: str) -> dict:
    """Unordered id pair -> Label, from <name>_k<K>_labeled.xlsx and <name>_k<K>.xlsx (labeled file wins)."""
    labels = {}
    for suffix in ("", "_labeled"):
        path = f"{ANNOTATION_DIR}/{name}_k{PAIRS_PER_BUCKET}{suffix}.xlsx"
        if not os.path.isfile(path):
            continue
        prev = pd.read_excel(path, dtype={"id1": str, "id2": str})
        prev = prev[(prev["round"] == 2) & prev["Label"].notna()]
        labels.update({frozenset((i1, i2)): label for i1, i2, label in zip(prev["id1"], prev["id2"], prev["Label"])})
    return labels


def build_family(name: str) -> pd.DataFrame:
    family = FAMILIES[name]
    slots = Slots(HIGH[family["kind"]])
    n_seeded = seed(slots, family)
    previous = previous_round2_labels(name)  # read before anything is written
    out = f"{ANNOTATION_DIR}/{name}_k{PAIRS_PER_BUCKET}.xlsx"
    partial = f"{ANNOTATION_DIR}/{name}_k{PAIRS_PER_BUCKET}_partial.xlsx"
    os.makedirs(ANNOTATION_DIR, exist_ok=True)

    def current_pairs(usernames: dict) -> pd.DataFrame:
        pairs = slots.to_frame(usernames)
        # round-1 labels are text ("No", "Yes, ..."), round-2 labels are 0/1: keep a mixed column
        pairs["Label"] = pairs["Label"].astype(object)
        round2 = pairs["round"] == 2
        pairs.loc[round2, "Label"] = [previous.get(frozenset((i1, i2)))
                                      for i1, i2 in zip(pairs.loc[round2, "id1"], pairs.loc[round2, "id2"])]
        return pairs

    scan_args = {k: family[k] for k in ("year", "channel_type") if k in family}
    if family["kind"] == "same_channel":
        # mid-run saves go to a separate file: the real output is only replaced once the scan is complete
        scan_args["checkpoint"] = lambda: current_pairs({}).to_excel(partial, index=False)
    usernames = SCANS[family["kind"]](slots, **scan_args)

    pairs = current_pairs(usernames)
    round2 = pairs["round"] == 2
    keys = [frozenset((i1, i2)) for i1, i2 in zip(pairs.loc[round2, "id1"], pairs.loc[round2, "id2"])]
    n_kept = sum(k in previous for k in keys)
    pairs.to_excel(out, index=False)
    if os.path.isfile(partial):
        os.remove(partial)
    print(f"{name}: {n_seeded} round-1 labeled pairs kept, {int(round2.sum())} round-2 pairs "
          f"({n_kept} keep their previous label, {len(previous) - n_kept} previous labels dropped) "
          f"({int((pairs['bucket'] == 'unknown').sum())} labeled pairs without a bucket) -> {out}")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", nargs="+", choices=list(FAMILIES), default=list(FAMILIES),
                        help="families to build (default: all)")
    args = parser.parse_args()
    for name in args.family:
        build_family(name)


if __name__ == "__main__":
    main()