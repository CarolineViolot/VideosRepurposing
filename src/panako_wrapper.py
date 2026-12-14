"""Thin wrapper around the Panako 2.x CLI (STRATEGY=PANAKO) for batch store/query.

Paths assume Apple Silicon + Homebrew (openjdk@17, lmdb). Adjust the constants if needed.
Output parsing is based on the semicolon-separated format printed by `panako query`
(13 fields per result row). Log lines go to stderr and are ignored.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

JAVA = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home/bin/java"
JAR = str(Path.home() / ".panako" / "panako.jar")
JVM_ARGS = [
    "--add-opens=java.base/java.nio=ALL-UNNAMED",
    "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
    "-Dlmdbjava.native.lib=/opt/homebrew/opt/lmdb/lib/liblmdb.dylib",
    "-Xms256m",
    "-Xmx8g",  # 256m runs out of memory on a 51-min audio; the 3h19 one peaks at 5 GB
    "-XX:+ExitOnOutOfMemoryError",  # otherwise Java hangs forever after the error, waiting for ffmpeg
]
BASE_CONFIG = ["STRATEGY=PANAKO"]

COLUMNS = [
    "index", "total", "query_path", "query_start", "query_stop",
    "match_path", "match_id", "match_start", "match_stop",
    "match_score", "time_factor", "freq_factor", "sec_with_match",
]
NUMERIC = [
    "index", "total", "query_start", "query_stop", "match_start", "match_stop",
    "match_score", "time_factor", "freq_factor", "sec_with_match",
]


def _run(app: str, args: Sequence[str], config: Sequence[str] = ()) -> str:
    cmd = [JAVA, *JVM_ARGS, "-jar", JAR, app, *BASE_CONFIG, *config, *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"panako {app} failed (exit {res.returncode}).\n"
            f"stderr tail:\n{res.stderr[-2000:]}"
        )
    return res.stdout


def parse_query_output(stdout: str) -> pd.DataFrame:
    """Keep only result rows: 13 semicolon-separated fields, first field an integer."""
    rows = []
    for line in stdout.splitlines():
        parts = [p.strip() for p in line.split(";")]
        if len(parts) == len(COLUMNS) and parts[0].isdigit():
            rows.append(parts)
    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col].str.rstrip("%").str.strip(), errors="coerce")
    df["query_duration"] = df["query_stop"] - df["query_start"]
    df["match_duration"] = df["match_stop"] - df["match_start"]
    return df


def store(paths: Iterable[str | Path], config: Sequence[str] = ()) -> str:
    """Fingerprint reference files (e.g. YouTube videos) into the Panako DB.

    Uses Panako's list-file input so one JVM handles the whole batch.
    """
    paths = [str(Path(p).resolve()) for p in paths]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("\n".join(paths) + "\n")
        list_file = fh.name
    try:
        return _run("store", [list_file], config)
    finally:
        Path(list_file).unlink(missing_ok=True)


def query(
    paths: Iterable[str | Path],
    batch_size: int = 50,
    config: Sequence[str] = (),
) -> pd.DataFrame:
    """Query files (e.g. TikTok videos) against the DB. One row per match;
    queries with no match produce no row."""
    paths = [str(Path(p).resolve()) for p in paths]
    frames = []
    for i in range(0, len(paths), batch_size):
        out = _run("query", paths[i : i + batch_size], config)
        frames.append(parse_query_output(out))
    if not frames:
        return parse_query_output("")
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    sample = (
        "1 ; 1 ; /x/clip.wav ; 1.051 ; 21.739 ; /x/ref.mp3 ; 654764015 ; "
        "61.051 ; 81.739 ; 491 ; 1.000 % ; 1.000 %; 1.00"
    )
    print(parse_query_output("header line\n" + sample).T)