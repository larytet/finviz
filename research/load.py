"""Shared loader for the saved Finviz daily samples."""
import glob, json, os
SAMPLES = os.environ.get("FINVIZ_SAMPLES", "/src/finviz_samples")

def load_windows(path=SAMPLES):
    out = []
    for p in sorted(glob.glob(os.path.join(path, "daily_*.json"))):
        d = json.load(open(p))
        if "_error" in d or len(d.get("close", [])) != 200:
            continue
        out.append(d)
    return out
