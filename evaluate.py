"""Compare finviz_patterns with saved responses of Finviz's chart JSON (one file per ticker, as returned by the quote endpoint with patterns enabled).
You must collect the responses yourself (mind Finviz's terms); none are shipped here.
Usage: python evaluate.py DIRECTORY_WITH_JSON_FILES
"""
import glob
import json
import sys

import numpy as np

import finviz_patterns as fp


def main(directory: str) -> None:
    range_match = windows = 0
    status_ok = status_total = 0
    recalled = recall_total = 0
    bounce_exact = bounce_total = 0
    for path in sorted(glob.glob(f"{directory}/*.json")):
        data = json.load(open(path))
        if len(data.get("close", [])) != fp.WINDOW_BARS or not data.get("patterns"):
            continue
        windows += 1
        low_range, high_range = fp.nice_range(max(data["high"]), min(data["low"]))
        range_match += abs(low_range - data["patternsMinRange"]) < 1e-6 and abs(high_range - data["patternsMaxRange"]) < 1e-6
        close_pixels = fp.to_pixels(data["close"], data["patternsMinRange"], data["patternsMaxRange"])
        mine = {line.kind: line for line in fp.detect(data["close"], data["high"], data["low"])}
        for pattern in data["patterns"]:
            if pattern["kind"] not in (fp.KIND_RESISTANCE, fp.KIND_SUPPORT) or pattern["x2"] <= pattern["x1"]:
                continue
            line_end = pattern["y1"] + (pattern["y2"] - pattern["y1"]) * (597 - pattern["x1"]) / (pattern["x2"] - pattern["x1"])
            status_total += 1
            status_ok += fp.line_status(close_pixels[-1], line_end, pattern["kind"]) == pattern["status"]
            bars = np.arange(fp.WINDOW_BARS)
            line_pixels = pattern["y1"] + (pattern["y2"] - pattern["y1"]) * (3.0 * bars - pattern["x1"]) / (pattern["x2"] - pattern["x1"])
            bounce_total += 1
            bounce_exact += fp.count_bounces(close_pixels, line_pixels, int(round(pattern["x1"] / 3.0))) == pattern["bounces"]
        for kind in (fp.KIND_RESISTANCE, fp.KIND_SUPPORT):
            finviz_lines = [p for p in data["patterns"] if p["kind"] == kind and p["x2"] > p["x1"]]
            if not finviz_lines:
                continue
            strongest = max(finviz_lines, key=lambda p: p["strength"])
            recall_total += 1
            if any(abs(line.anchor_bar - round(strongest["x1"] / 3.0)) <= 3 and abs(line.y2 - (strongest["y1"] + (strongest["y2"] - strongest["y1"]) * (line.x2 - strongest["x1"]) / (strongest["x2"] - strongest["x1"]))) <= 8 for line in fp.candidate_lines(close_pixels, kind)):
                recalled += 1
    print(f"windows {windows}")
    print(f"price range reproduced exactly: {range_match}/{windows}")
    print(f"status reproduced: {status_ok}/{status_total} = {status_ok / status_total:.3f}")
    print(f"bounces reproduced exactly: {bounce_exact}/{bounce_total} = {bounce_exact / bounce_total:.3f}")
    print(f"strongest Finviz line present among my candidates: {recalled}/{recall_total} = {recalled / recall_total:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
