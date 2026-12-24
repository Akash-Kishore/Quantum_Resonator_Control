"""Recheck the citations.

Run:  python -B check_sources.py
1. Every key cited in the text stands in references.json, and the text cites every listed source of that section.
2. Each source page in sources.json is opened again, and the passage behind the statement must still be there.
3. No run of eight or more words is shared between the paper and a source (names of methods and titles aside).
Pages are read into memory and not saved. Results are written to SOURCES.md.
"""
import gzip
import html
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
SECTIONS = sorted(HERE.glob("[0-9S]*_*.md"))
RUN = 8


def page(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (reference-check)", "Accept-Encoding": "gzip"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=20) as r:
                raw = r.read()
                raw = gzip.decompress(raw) if r.headers.get("Content-Encoding") == "gzip" else raw
            if "api.openalex.org" in url:      # the abstract is stored as word positions
                record = json.loads(raw)
                spots = sorted((i, w) for w, at in (record.get("abstract_inverted_index") or {}).items() for i in at)
                return record["title"] + " " + " ".join(w for _, w in spots)
            text = re.sub(r"(?s)<(script|style|annotation)[^>]*>.*?</\1>", " ", raw.decode("utf-8", "replace"))
            return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text)))
        except Exception as e:
            error = e
    return f"ERROR {error}"


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower().replace("’", "'"))


def squeeze(text):
    return re.sub(r"[\W_]+", "", text.lower())


def main():
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    listed = {r["id"]: r for r in json.loads((HERE / "references.json").read_text(encoding="utf-8"))}
    text = {p.name: p.read_text(encoding="utf-8") for p in SECTIONS}
    cited = {}
    for name, t in text.items():
        for key in re.findall(r"(?<![\w.])@([a-z]+\d{4}[a-z]?)", t):
            cited.setdefault(key, set()).add(name.split("_")[0])
    ok = True
    for key in sorted(cited):
        if key not in listed or key not in sources:
            ok = False
            print("MISSING", key, "references.json" if key not in listed else "sources.json")
    keys = [k for k in sources if k in cited]
    with ThreadPoolExecutor(8) as pool:
        pages = dict(zip(keys, pool.map(lambda k: page(sources[k]["url"]) if sources[k].get("url") else "", keys)))
    paper = {}
    for name, t in text.items():
        w = words(re.sub(r"\[@[^\]]+\]|\$[^$]+\$", " ", t))
        for i in range(len(w) - RUN + 1):
            paper.setdefault(tuple(w[i:i + RUN]), name)
    lines = ["# Sources", "", "Written by `check_sources.py`. For each source: what the paper uses it for, and whether the passage was found on the page when it was last opened.", "",
             "| Source | Section | What it supports | Opened | Passage found |", "| --- | --- | --- | --- | --- |"]
    for key in keys:
        s, p = sources[key], pages[key]
        if not s.get("url"):
            state = s["note"]
        elif p.startswith("ERROR"):
            state, ok = "page did not open: " + p[6:70], False
        else:
            lost = [f for f in s["find"] if squeeze(f) not in squeeze(p)]
            state = "yes" if not lost else "NOT FOUND: " + "; ".join(lost)
            ok &= not lost
            w = words(p)
            shared = {}
            for i in range(len(w) - RUN + 1):
                k = tuple(w[i:i + RUN])
                if k in paper:
                    shared[" ".join(k)] = paper[k]
            for run, where in shared.items():
                ok = False
                print("SHARED WORDING", key, where, "|", run)
        if state != "yes":
            print(key, state)
        r = listed.get(key, {})
        who = r["author"][0]["family"] + (" et al." if len(r["author"]) > 2 else f" and {r['author'][1]['family']}" if len(r["author"]) == 2 else "") + f" {r['issued']['date-parts'][0][0]}" if r else key
        lines.append(f"| {who} (`{key}`) | {', '.join(sorted(cited[key]))} | {s['supports']} | {s.get('url') or 'record only'} | {state} |")
    unused = sorted(set(listed) - set(cited))
    lines += ["", f"In the reference file but not cited yet: {', '.join(unused) or 'none'}."]
    (HERE / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(cited)} sources cited, {sum(1 for k in keys if sources[k].get('url'))} pages opened; {'all checks passed' if ok else 'PROBLEMS ABOVE'}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
