"""End-to-end comparison of finviz_patterns.detect with saved Finviz quote responses (daily, 200 bars, patterns=true).
You must collect the responses yourself (mind Finviz's terms); none are shipped here.
Usage: python evaluate.py DIRECTORY_WITH_JSON_FILES   (files named *_b<N>.json or *_t<N>.json are skipped)
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

import finviz_patterns as fp


def same_line(a, b):
    return abs(a["x1"] - b["x1"]) <= 6 and abs(a["y2"] - b["y2"]) <= 8


def main(directory: str) -> None:
    counts = {}

    def add(name, ok):
        hit, total = counts.get(name, (0, 0))
        counts[name] = (hit + bool(ok), total + 1)

    log_err = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$", path):
            continue
        data = json.load(open(path))
        if "_error" in data or len(data.get("close", [])) != fp.WINDOW_BARS or not data.get("patterns"):
            continue
        low_range, high_range = fp.nice_range(max(data["high"]), min(data["low"]))
        add("price range exact (float32)", np.float32(low_range) == np.float32(data["patternsMinRange"])
            and np.float32(high_range) == np.float32(data["patternsMaxRange"]))
        mine = fp.detect(data["open"], data["high"], data["low"], data["close"])
        theirs = data["patterns"]
        for kind in (fp.KIND_RESISTANCE, fp.KIND_SUPPORT):
            f = [p for p in theirs if p["kind"] == kind]
            m = [p for p in mine if p["kind"] == kind]
            add("kind 2/3 present in both or neither", bool(f) == bool(m))
            if not f:
                continue
            strongest = max(f, key=lambda p: p["strength"])
            add("kind 2/3 line = Finviz strongest line", m and same_line(m[0], strongest))
            match = [p for p in f if m and same_line(m[0], p)]
            add("kind 2/3 line = one of Finviz's lines", bool(match))
            if match:
                add("  given a match: status", m[0]["status"] == match[0]["status"])
                add("  given a match: bounces", m[0]["bounces"] == match[0]["bounces"])
                add("  given a match: exact x1 and y2 (+-1 px)", m[0]["x1"] == match[0]["x1"] and abs(m[0]["y2"] - match[0]["y2"]) <= 1)
                log_err.append(math.log(m[0]["strength"]) - math.log(match[0]["strength"]))
        f1 = [p for p in theirs if p["kind"] == 1]
        m1 = [p for p in mine if p["kind"] == 1]
        if f1:
            add("kind 1 level exact (when Finviz shows one)", m1 and m1[0]["y1"] == f1[0]["y1"])
            if m1 and m1[0]["y1"] == f1[0]["y1"] and f1[0].get("strength"):
                add("  same level: strength within x2", abs(math.log(m1[0]["strength"] / f1[0]["strength"])) <= math.log(2))
                add("  same level: status", m1[0]["status"] == f1[0]["status"])
        f2 = [p for p in theirs if 4 <= p["kind"] <= 11]
        m2 = [p for p in mine if 4 <= p["kind"] <= 11]
        add("kinds 4-11 present in both or neither", bool(f2) == bool(m2))
        if f2 and m2:
            add("  both present: same kind", m2[0]["kind"] in [p["kind"] for p in f2])
            same2 = [p for p in f2 if same_line(m2[0], p) and same_line({"x1": m2[0]["x3"], "y2": m2[0]["y4"]}, {"x1": p["x3"], "y2": p["y4"]})]
            if same2:
                add("  same two lines: bounces", m2[0]["bounces"] == same2[0]["bounces"])
        f3 = sorted(p["kind"] for p in theirs if 12 <= p["kind"] <= 15)
        m3 = sorted(p["kind"] for p in mine if 12 <= p["kind"] <= 15)
        add("kinds 12-15 identical set", f3 == m3)
    for name, (hit, total) in counts.items():
        print(f"{name:48s} {hit:4d}/{total:<4d} = {hit / total:.3f}")
    if log_err:
        e = np.array(log_err)
        print(f"{'  given a match: log strength error':48s} median abs {np.median(np.abs(e)):.3f}, mean {e.mean():+.3f}, within x2: {np.mean(np.abs(e) <= math.log(2)):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
