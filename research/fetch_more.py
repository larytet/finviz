"""Polite collector for more daily samples from the endpoint the Finviz chart page calls.
Rules (from the task): at most 500 new tickers, one request every 4-6 s, honest UA, stop immediately on HTTP 403 or 429, no login.
Usage: python3 fetch_more.py OUTDIR TICKERFILE HAVEFILE"""
import json, random, sys, time, urllib.request, urllib.error, os, datetime
out, tick_file, have_file = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
have = set(open(have_file).read().split())
tickers = [t for t in dict.fromkeys(open(tick_file).read().split()) if t not in have][:500]
UA = "finviz-pattern-research/0.1 (personal non-commercial research script; python-urllib)"
done = 0
for t in tickers:
    path = os.path.join(out, f"daily_{t}.json")
    if os.path.exists(path):
        continue
    url = f"https://finviz.com/api/quote?ticker={t}&timeframe=d&barsCount=200&patterns=true&events=true&instrument=stock"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        data["_fetched_at_utc"] = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        json.dump(data, open(path, "w"))
        done += 1
        print(t, "ok", len(data.get("close", [])), len(data.get("patterns") or []), flush=True)
    except urllib.error.HTTPError as e:
        print(t, "HTTP", e.code, flush=True)
        if e.code in (403, 429):
            print("STOP: got", e.code, flush=True); sys.exit(2)
        json.dump({"_error": e.code, "ticker": t}, open(path, "w"))
    except Exception as e:
        print(t, "ERR", repr(e), flush=True)
        if "403" in repr(e) or "429" in repr(e):
            print("STOP", flush=True); sys.exit(2)
    time.sleep(random.uniform(4, 6))
print("finished, new ok:", done)
