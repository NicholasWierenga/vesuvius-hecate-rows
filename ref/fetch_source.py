"""Fetch source text only into a private, new local reference installation.

Inspect the model and helper code yourself before executing. Keep the MIT notice.
"""
from pathlib import Path
from hashlib import sha256
import urllib.request


directory = Path(__file__).resolve().parent
base = "https://huggingface.co/scrollprize/hecate/raw/"
main = "9cb86e500e944b11a06a7020403cde5dffb5bcb2"
pr = "24a28567c71ef9dd954a3367779c5f8a3481ad78"
files = [
    (main, "LICENSE", ["LICENSE"], "85b6c05ee6c6c25c2808ad4396a6e8f1f739cf12369885cc29644b7eaade349b"),
    (main, "hecate.py", ["main/hecate.py"], "c232c18a1a86cfb91257a00db13288202bb8ae33732ba26f7291a9b8adb8da59"),
    (pr, "hecate.py", ["pr/hecate.py"], "d02029db394ab4a912ecd9433dbd76e86a812cfc65eb28890f979bc381310ca2"),
    (pr, "hecate_shared_output.py", ["main/hecate_shared_output.py", "pr/hecate_shared_output.py"],
     "b01468876bf3c528a6c633dc358379130bb8a9686a1044084339a2a6c4d2f4ad")
]
if __name__ == "__main__":
    for revision, name, paths, pin in files:
        with urllib.request.urlopen(base+revision+"/"+name, timeout=30) as response:
            code=response.read(131072)
        if sha256(code).hexdigest()!=pin:
            raise SystemExit("source digest mismatch " + name)
        for path in paths:
            out = directory / path
            out.parent.mkdir(exist_ok=True)
            with out.open("xb") as stream:
                stream.write(code)
        print(name, pin)
