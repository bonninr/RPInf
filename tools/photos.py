"""128 photos of people, streets, animals and rooms that show 8 bits which values occur, for networks without pictures of the user.

They are not part of RPInf: the first network that needs them fetches them from the server of COCO (19 MB), once, and every file has to have
the SHA-256 in photos.txt. RPINF_CACHE: another folder for them. Usage: photos.py      fetches them and prints the name of the zip file"""
import hashlib
import os
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

SERVER = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"
LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photos.txt")


def cache():
    if folder := os.environ.get("RPINF_CACHE"):
        return folder
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return os.path.join(base or os.path.join(os.path.expanduser("~"), ".cache"), "rpinf")


def listed():
    """{name of the file: its SHA-256}"""
    with open(LIST, encoding="utf-8") as f:
        rows = [line.split() for line in f if line[:12].isdigit()]
    return {number + ".jpg": digest for number, digest, _ in rows}


def photos():
    """Name of a zip file with the photos. OSError if they cannot be fetched."""
    out = os.path.join(cache(), "photos.zip")
    if os.path.exists(out):         # it only gets this name when it is complete
        return out
    want = listed()

    def get(name):
        with urllib.request.urlopen(SERVER + name, timeout=30) as r:
            data = r.read(1 << 24)
        if hashlib.sha256(data).hexdigest() != want[name]:
            raise OSError(f"{SERVER}{name} is not the photo that was expected")
        return data
    print(f"rpinf: fetching {len(want)} photos of COCO for 8 bits, 19 MB, once", file=sys.stderr)
    os.makedirs(cache(), exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        files = dict(zip(want, pool.map(get, want)))
    f, part = tempfile.mkstemp(dir=cache(), suffix=".part")
    try:
        with os.fdopen(f, "wb") as f, zipfile.ZipFile(f, "w") as z:
            for name in sorted(files):
                z.writestr(name, files[name])
        os.replace(part, out)
    except BaseException:
        os.remove(part)
        raise
    return out


if __name__ == "__main__":
    print(photos())
