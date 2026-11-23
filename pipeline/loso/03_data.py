def _extract(archive, dest_root, skip=()):
    name = os.path.basename(archive).lower()
    dest = os.path.join(dest_root, re.sub(r"\W", "_", name) + "_x")
    if os.path.exists(os.path.join(dest, ".done")):
        return
    print("  extracting", archive)
    os.makedirs(dest, exist_ok=True)
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            mem = [m for m in t.getmembers() if not any(s in os.path.basename(m.name) for s in skip)]
            try:
                t.extractall(dest, members=mem, filter="data")
            except TypeError:
                t.extractall(dest, members=mem)
    open(os.path.join(dest, ".done"), "w").close()


REL_TOKENS = sorted({RELEASE.lower(), RELEASE.lower().replace(".", "_"), RELEASE.lower().replace(".", ""),
                     RELEASE.lower().replace("r", "r_", 1), "cert" + RELEASE.lower()})


def _has_rel(path):
    p = path.replace("\\", "/").lower()
    return any(t in p for t in REL_TOKENS)


REQUIRED = ["logon.csv", "device.csv", "file.csv", "email.csv", "psychometric.csv"] + (["http.csv"] if USE_HTTP else [])


def _scan(roots, release):
    logons, answers = [], []
    for r in roots:
        if os.path.isdir(r):
            logons += glob.glob(os.path.join(r, "**", "logon.csv"), recursive=True)
            answers += glob.glob(os.path.join(r, "**", "insiders.csv"), recursive=True)
    complete = lambda p: all(os.path.exists(os.path.join(os.path.dirname(p), f)) for f in REQUIRED)
    logons = [p for p in logons if complete(p)]
    d = [os.path.dirname(p) for p in logons if _has_rel(p)]
    if not d and len(logons) == 1:
        d = [os.path.dirname(logons[0])]
    return (d[0] if d else None), (os.path.dirname(answers[0]) if answers else None)


def _extract_matching(roots, dest):
    for r in roots:
        for a in glob.glob(os.path.join(r, "**", "*"), recursive=True):
            n = os.path.basename(a).lower()
            if n.endswith((".tar.bz2", ".tbz2", ".tar.gz", ".tgz", ".tar", ".zip")) and (_has_rel(a) or "answer" in n):
                _extract(a, dest, skip=() if USE_HTTP else ("http",))


def _download(url, path, size, tries=8):
    """Resumable download (HTTP Range) with progress."""
    import requests
    for attempt in range(tries):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if size and have >= size:
            return
        hdr = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, stream=True, timeout=300, headers=hdr) as r:
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                done, t0, nxt = (have if mode == "ab" else 0), time.time(), 0
                with open(path, mode) as fh:
                    for chunk in r.iter_content(8 << 20):
                        fh.write(chunk)
                        done += len(chunk)
                        if done >= nxt:
                            print(f"     {os.path.basename(path)}: {done / 1e9:.2f}/{size / 1e9:.2f} GB "
                                  f"({(done - have) / max(time.time() - t0, 1) / 1e6:.0f} MB/s)")
                            nxt = done + 1e9
            if not size or os.path.getsize(path) >= size:
                return
        except Exception as e:
            print(f"     download interrupted ({type(e).__name__}); resuming (attempt {attempt + 2}/{tries})")
            time.sleep(10)
    raise IOError(f"download of {url} did not complete")


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(64 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _extract_bz2_tar(path, out):
    """Multi-stream-safe extraction; uses parallel lbzip2/pbzip2 when available."""
    import shutil, subprocess
    if not (shutil.which("lbzip2") or shutil.which("pbzip2")):
        subprocess.run("apt-get install -y -qq lbzip2 >/dev/null 2>&1 || "
                       "(apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq lbzip2 >/dev/null 2>&1)",
                       shell=True, timeout=600)
    tool = shutil.which("lbzip2") or shutil.which("pbzip2")
    excl = [] if USE_HTTP else ["--wildcards", "--exclude=*http.csv"]
    if tool:
        print(f"     extracting with {os.path.basename(tool)} (parallel)")
        subprocess.run(["tar", "-I", tool, "-xf", path, "-C", out] + excl, check=True)
    else:
        print("     extracting with Python bz2 (single-threaded, slower)")
        with tarfile.open(path, "r:bz2") as tar:                 # BZ2File handles multi-stream archives
            mem = [m for m in tar.getmembers() if USE_HTTP or "http" not in os.path.basename(m.name)]
            try:
                tar.extractall(out, members=mem, filter="data")
            except TypeError:
                tar.extractall(out, members=mem)


class _HttpSlimmer:
    """
    Rewrites http.csv while it is being unpacked: keeps date/user/url/activity for every row and the page
    text only for a user's FIRST visit to a domain (the only web text the pipeline embeds). Lossless for this
    pipeline, and roughly an order of magnitude smaller on disk.
    """
    def __init__(self, fh_in, path_out):
        self.fin, self.out = fh_in, path_out

    def run(self):
        header = self.fin.readline().decode("utf-8", "ignore").strip().lower().split(",")
        cols = {c: k for k, c in enumerate(header)}
        n = len(header)
        seen, rows, kept = set(), 0, 0
        has_act = "activity" in cols
        with open(self.out, "w", encoding="utf-8") as fo:
            fo.write("id,date,user,pc,url" + (",activity" if has_act else "") + ",content\n")
            for raw in self.fin:
                parts = raw.decode("utf-8", "ignore").rstrip("\r\n").split(",", n - 1)
                if len(parts) < n:
                    continue
                user, url = parts[cols["user"]], parts[cols["url"]]
                dom = url.split("//", 1)[-1].split("/", 1)[0].lower()
                key = user + "|" + dom
                content = ""
                if key not in seen:
                    seen.add(key)
                    content = parts[cols["content"]][:2000] if "content" in cols else ""
                    kept += 1
                act = ("," + parts[cols["activity"]]) if has_act else ""
                fo.write(f",{parts[cols['date']]},{user},,{url}{act},{content}\n")
                rows += 1
                if rows % 20_000_000 == 0:
                    print(f"     http.csv slimmed: {rows / 1e6:.0f}M rows, {kept / 1e6:.2f}M first-visit pages kept")
        print(f"     http.csv done: {rows:,} rows, {kept:,} first-visit pages with text")


def _stream_extract(f, out, want_sha=None):
    """Download -> (sha256 on the fly) -> lbzip2 -dc -> tar stream -> files; http.csv slimmed on the fly.
    Nothing but the extracted (slimmed) files touches the disk."""
    import hashlib, requests, shutil, subprocess, threading
    if not (shutil.which("lbzip2") or shutil.which("pbzip2")):
        subprocess.run("apt-get install -y -qq lbzip2 >/dev/null 2>&1 || "
                       "(apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq lbzip2 >/dev/null 2>&1)",
                       shell=True, timeout=600)
    tool = shutil.which("lbzip2") or shutil.which("pbzip2")
    dec = [tool, "-dc"] if tool else ["bzip2", "-dc"]                # all handle multi-stream archives
    proc = subprocess.Popen(dec, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1 << 24)
    h, state = hashlib.sha256(), {"err": None, "bytes": 0}

    def feed():
        try:
            with requests.get(f["download_url"], stream=True, timeout=300) as r:
                r.raise_for_status()
                nxt = 0
                for chunk in r.iter_content(8 << 20):
                    h.update(chunk)
                    proc.stdin.write(chunk)
                    state["bytes"] += len(chunk)
                    if state["bytes"] >= nxt:
                        print(f"     downloaded {state['bytes'] / 1e9:.1f}/{f['size'] / 1e9:.1f} GB")
                        nxt = state["bytes"] + 2e9
        except Exception as e:
            state["err"] = e
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    th = threading.Thread(target=feed, daemon=True)
    th.start()
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        for m in tar:
            base = os.path.basename(m.name)
            if base == "http.csv" and m.isfile():
                if not USE_HTTP:
                    continue
                dst = os.path.join(out, m.name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                _HttpSlimmer(tar.extractfile(m), dst).run()
            elif m.isfile() or m.isdir():
                try:
                    tar.extract(m, out, filter="data")
                except TypeError:
                    tar.extract(m, out)
                if m.isfile() and m.size > 5e8:
                    print(f"     {m.name}  {m.size / 1e9:.2f} GB")
    th.join()
    proc.wait()
    if state["err"] is not None:
        raise IOError(f"download interrupted: {state['err']}")
    if want_sha and h.hexdigest() != want_sha:
        raise IOError("SHA-256 mismatch: archive corrupted in transit (rerun the cell)")
    print(f"     SHA-256 {'OK' if want_sha else 'not available'}")


def _kilthub_fetch(dest, article_id=12841247):
    """Official CMU KiltHub (Figshare): stream -> verify -> extract, with http.csv slimmed on the fly."""
    import requests, shutil
    meta = requests.get(f"https://api.figshare.com/v2/articles/{article_id}", timeout=60).json()
    files = meta.get("files", [])
    print("  KiltHub files:", [(f["name"], f"{f['size'] / 1e9:.2f} GB") for f in files])
    sums = {}
    ck = [f for f in files if f["name"].lower() == "checksums-sha256.txt"]
    if ck:
        for line in requests.get(ck[0]["download_url"], timeout=60).text.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                sums[os.path.basename(parts[-1]).lstrip("*")] = parts[0].lower()
    pick = [f for f in files if (_has_rel(f["name"]) or "answer" in f["name"].lower())
            and f["name"].lower().endswith((".tar.bz2", ".tbz2"))]
    if not any(_has_rel(f["name"]) for f in pick):
        print(f"  {RELEASE} archive not listed on KiltHub")
        return
    for f in sorted(pick, key=lambda x: x["size"]):
        out = os.path.join(dest, re.sub(r"\W", "_", f["name"].lower()) + "_x")
        if os.path.exists(os.path.join(out, ".done")):
            continue
        if os.path.exists(out):
            shutil.rmtree(out)                                    # remove any partial extraction
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        print(f"  streaming {f['name']} ({f['size'] / 1e9:.1f} GB compressed; archive is NOT stored on disk) ...")
        try:
            _stream_extract(f, out, sums.get(f["name"]))
        except Exception:
            shutil.rmtree(out, ignore_errors=True)
            raise
        open(os.path.join(out, ".done"), "w").close()
        used = sum(os.path.getsize(os.path.join(dp, x)) for dp, _, fs in os.walk(out) for x in fs) / 1e9
        print(f"  done {f['name']} in {(time.time() - t0) / 60:.1f} min, {used:.1f} GB on disk")


def _hf_fetch(dest):
    from huggingface_hub import list_repo_files, snapshot_download
    repo_files = list_repo_files(HF_REPO, repo_type="dataset")
    want = [f for f in repo_files if _has_rel(f) or "answer" in f.lower() or "insiders" in f.lower()]
    if not USE_HTTP:
        want = [f for f in want if "http" not in os.path.basename(f).lower()]
    rel_files = [f for f in want if _has_rel(f)]
    print(f"  HF mirror holds {len(repo_files)} files; {len(rel_files)} match {RELEASE}")
    if rel_files:
        snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=os.path.join(dest, "hf"),
                          allow_patterns=want, max_workers=8)
        _extract_matching([dest], dest)


raw_root = os.path.join(TMP, "cert")
os.makedirs(raw_root, exist_ok=True)
roots = ["/kaggle/input", raw_root]
if not (DATA_DIR and ANSWERS_DIR):
    d, a = _scan(roots, RELEASE)                                   # 1) already attached / extracted
    if d is None or a is None:
        _extract_matching(["/kaggle/input"], raw_root)             # 2) attached archives
        d, a = _scan(roots, RELEASE)
    for name, fetch in [("CMU KiltHub (official)", _kilthub_fetch), ("Hugging Face mirror", _hf_fetch)]:
        if (d is None or a is None) and DOWNLOAD_IF_MISSING:      # 3) official download, 4) mirror
            print(f"Downloading {RELEASE} + answers from {name} ...")
            try:
                fetch(raw_root)
            except Exception as e:
                print(f"  {name} failed: {type(e).__name__}: {e}")
            d, a = _scan(roots, RELEASE)
    DATA_DIR = DATA_DIR or d
    ANSWERS_DIR = ANSWERS_DIR or a

if not (DATA_DIR and ANSWERS_DIR):
    print("Downloaded content (first 60 paths):")
    for pth in sorted(glob.glob(os.path.join(raw_root, "**", "*"), recursive=True))[:60]:
        print("   ", pth)
assert DATA_DIR and ANSWERS_DIR, (f"CERT {RELEASE} data or answer key not found. Download {RELEASE}.tar.bz2 and "
                                  "answers.tar.bz2 from https://doi.org/10.1184/R1/12841247, attach them "
                                  "(Add Data -> Upload) and run again.")
print("DATA_DIR   :", DATA_DIR)
print("ANSWERS_DIR:", ANSWERS_DIR)
for f in ["logon.csv", "device.csv", "file.csv", "email.csv", "http.csv", "psychometric.csv", "LDAP"]:
    print(f"   {'ok ' if os.path.exists(os.path.join(DATA_DIR, f)) else 'MISSING'}  {f}")
