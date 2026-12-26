"""Sequential, anonymous HTTPS retrieval of two public Hecate release objects.

Run python -I -B -S fetch.py from a private filesystem. No inference or
checkpoint parsing. Only the pinned official URLs are recorded. Existing
verified files are read locally and reused. A partial download can be resumed.
"""
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import sys
import urllib.parse

ROOT = Path(__file__).resolve().parent
PIN = "9cb86e500e944b11a06a7020403cde5dffb5bcb2"
URL = "https://huggingface.co/scrollprize/hecate/"
TREE = "https://huggingface.co/api/models/scrollprize/hecate/tree/" + PIN
FILES = {
    "hecate_2.4um.pth": (522656918, "fa2de3827ebd247ff2d33df1b6f899ea79d5269036cf16765997c62f0e9988c7"),
    "hecate_9.6um.pth": (522576086, "809f4f10f7cb7afa19b4bee0f7d2ab31edd7e11b664f9f210cc9c17f22fcfe5d"),
}
MIT = "85b6c05ee6c6c25c2808ad4396a6e8f1f739cf12369885cc29644b7eaade349b"
CARD = "17d7f029ffcff421dbf767c89e0e36a91f141fdfb5a647cc254e4c88cffabe9e"
CAP = 1_850_000_000  # below 1.8 GiB, with room for TLS and prior metadata
stats = {"metadata_bytes": 0, "redirect_body_bytes": 0, "weight_bytes": 0}
ctx = ssl.create_default_context()


class Failure(Exception):
    """Only constant, nonsensitive diagnostics are passed to this exception."""


def check(ok, reason):
    if not ok:
        raise Failure(reason)


def get(url, start=0):
    for _ in range(6):
        u = urllib.parse.urlsplit(url)
        host = u.hostname or ""
        check(u.scheme == "https" and u.port in (443, None) and not u.username
              and not u.password and not u.fragment and
              (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))),
              "Unapproved HTTPS redirect")
        c = http.client.HTTPSConnection(host, timeout=90, context=ctx)
        c.set_debuglevel(0)
        headers = {"Accept-Encoding": "identity", "User-Agent": "Hecate-release-verifier/1"}
        if start:
            headers["Range"] = f"bytes={start}-"
        c.request("GET", u.path + (("?" + u.query) if u.query else ""), headers=headers)
        r = c.getresponse()
        if r.status in (301, 302, 303, 307, 308):
            dest = r.getheader("Location")
            check(dest, "Redirect without location")
            data = r.read(65537)
            stats["redirect_body_bytes"] += len(data)
            c.close()
            check(len(data) <= 65536, "Oversized redirect body")
            url = urllib.parse.urljoin(url, dest)
            continue
        check(r.status == (206 if start else 200), "Unexpected HTTP status " + str(r.status))
        check(r.getheader("Content-Encoding", "identity").lower() == "identity", "Encoded body")
        return c, r
    raise Failure("Too many redirects")


def small(url):
    c, r = get(url)
    try:
        body = r.read(65537)
        stats["metadata_bytes"] += len(body)
        check(len(body) <= 65536, "Oversized metadata")
        return body
    finally:
        c.close()


def validate_public_records():
    license_data = small(URL + "raw/" + PIN + "/LICENSE")
    card = small(URL + "raw/" + PIN + "/README.md")
    check(hashlib.sha256(license_data).hexdigest() == MIT, "License differs")
    check(hashlib.sha256(card).hexdigest() == CARD and b"license: mit" in card, "Card differs")
    tree = json.loads(small(TREE))
    for name, (size, expected) in FILES.items():
        items = [i for i in tree if i["path"] == name]
        check(len(items) == 1 and items[0]["size"] == size and
              items[0]["lfs"]["oid"] == expected, "Tree entry differs")
    copy = ROOT / "LICENSE.hecate.txt"
    if not copy.exists():
        with copy.open("xb") as f:
            f.write(license_data)
    check(copy.read_bytes() == license_data, "Local notice differs")


def verify(path, size, expected):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size == size,
          "Local length or file type differs")
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == expected, "SHA-256 mismatch")


def download(name, size, expected):
    target = ROOT / name
    part = ROOT / (name + ".part")
    url = URL + "resolve/" + PIN + "/" + name
    if not os.path.lexists(target):
        check(not os.path.lexists(part) or
              (part.is_file() and not part.is_symlink() and part.stat().st_nlink == 1),
              "Invalid partial file")
        start = part.stat().st_size if part.exists() else 0
        check(0 <= start <= size, "Oversized partial file")
        if start < size:
            check(sum(stats.values()) + size - start <= CAP, "Transfer limit")
            c, r = get(url, start)
            try:
                length = r.getheader("Content-Length")
                check(length is None or int(length) == size - start, "Wrong response length")
                if start:
                    check(r.getheader("Content-Range") == f"bytes {start}-{size-1}/{size}",
                          "Unexpected Content-Range")
                print("Reading", name, "from byte", start, flush=True)
                with part.open("ab" if part.exists() else "xb") as f:
                    left = size - start
                    while left:
                        data = r.read(min(left, 1 << 20))
                        check(data, "Short transfer")
                        stats["weight_bytes"] += len(data)
                        f.write(data)
                        left -= len(data)
                    check(not r.read(1), "Oversized transfer")
                    f.flush()
                    os.fsync(f.fileno())
            finally:
                c.close()
        verify(part, size, expected)
        check(not os.path.lexists(target), "Target appeared")
        part.rename(target)
    verify(target, size, expected)
    print("Verified", name, size, expected, flush=True)
    return {"name": name, "bytes": size, "sha256": expected, "url": url}


def main():
    validate_public_records()
    print("Public license and both LFS records verified", flush=True)
    results = [download(name, *identity) for name, identity in FILES.items()]
    manifest = {"model": "scrollprize/hecate", "revision": PIN, "tree": TREE,
                "license": "MIT", "license_sha256": MIT, "card_sha256": CARD,
                "files": results, "verified_bytes": sum(f["bytes"] for f in results),
                "fetch_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path = ROOT / "manifest.json"
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    if path.exists():
        check(path.read_bytes() == raw, "Existing manifest differs")
    else:
        with path.open("xb") as f:
            f.write(raw)


if __name__ == "__main__":
    status = 0
    try:
        main()
    except Failure as err:
        print("Stopped:", str(err), flush=True)
        status = 1
    except Exception as err:
        # Do not expose response text, request URLs or ephemeral redirect credentials.
        print("Stopped:", type(err).__name__, flush=True)
        status = 1
    finally:
        print(json.dumps({"current_run": stats, "total_body_bytes": sum(stats.values())}), flush=True)
    sys.exit(status)
