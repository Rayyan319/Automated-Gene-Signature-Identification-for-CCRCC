"""Step 3: download the frozen ccRCC literature corpus from Europe PMC (open-access full text).

Query  : ("clear cell renal cell carcinoma" OR ccRCC) AND OPEN_ACCESS:y
         AND FIRST_PDATE:[2020-01-01 TO 2026-12-27]
Outputs: <outdir>/corpus_manifest.csv   one row per paper (PMCID, PMID, title, date, journal)
         <outdir>/corpus_info.json      query, hit count, date of the download
         <outdir>/xml/<PMCID>.xml       full text, one file per paper
Run    : python 03_fetch_corpus.py <outdir> --count-only     (prints the hit count, downloads nothing)
         python 03_fetch_corpus.py <outdir>                  (downloads; safe to stop and run again)
"""
import sys, os, json, time, csv, requests

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
QUERY = ('("clear cell renal cell carcinoma" OR ccRCC) AND OPEN_ACCESS:y '
         'AND FIRST_PDATE:[2020-01-01 TO 2026-12-27]')
PAUSE = 0.2                                   # seconds between requests

outdir = sys.argv[1]
count_only = "--count-only" in sys.argv
os.makedirs(f"{outdir}/xml", exist_ok=True)
s = requests.Session()

def get(url, **params):
    for attempt in range(5):
        try:
            r = s.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code in (404, 410):
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None

first = get(f"{BASE}/search", query=QUERY, format="json", pageSize=1)
hits = first.json()["hitCount"]
print("hit count:", hits)
if count_only:
    sys.exit()

info_path = f"{outdir}/corpus_info.json"
if not os.path.exists(info_path):             # the first run fixes the frozen date and count
    json.dump({"query": QUERY, "hit_count": hits,
               "downloaded_on": time.strftime("%Y-%m-%d")}, open(info_path, "w"), indent=2)

# ---- page through all results ----
papers, cursor = [], "*"
while True:
    r = get(f"{BASE}/search", query=QUERY, format="json", pageSize=1000,
            resultType="lite", cursorMark=cursor)
    if r is None:
        sys.exit("search failed; run again to resume")
    j = r.json()
    papers += [p for p in j["resultList"]["result"] if p.get("pmcid")]
    nxt = j.get("nextCursorMark")
    print("listed", len(papers))
    if not nxt or nxt == cursor:
        break
    cursor = nxt
    time.sleep(PAUSE)

with open(f"{outdir}/corpus_manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pmcid", "pmid", "title", "first_pub_date", "journal"])
    for p in papers:
        w.writerow([p["pmcid"], p.get("pmid", ""), p.get("title", ""),
                    p.get("firstPublicationDate", ""), p.get("journalTitle", "")])

# ---- download full text, skipping files already saved ----
done = failed = 0
for i, p in enumerate(papers, 1):
    path = f"{outdir}/xml/{p['pmcid']}.xml"
    if os.path.exists(path):
        continue
    r = get(f"{BASE}/{p['pmcid']}/fullTextXML")
    if r is None:
        failed += 1
        continue
    open(path, "wb").write(r.content)
    done += 1
    if i % 200 == 0:
        print(f"{i}/{len(papers)} checked, {done} saved, {failed} unavailable")
    time.sleep(PAUSE)
print(f"finished: {done} saved this run, {failed} unavailable, {len(papers)} listed")
