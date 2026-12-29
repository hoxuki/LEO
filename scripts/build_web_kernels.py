"""Compile scripts/web_kernels.c to WebAssembly and embed it in web/ml/nn.js (only needed after editing the C file):

    pip install ziglang                       # a C compiler as a wheel; nothing at run time needs it
    python scripts/build_web_kernels.py
"""
import base64
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, NN = ROOT / "scripts" / "web_kernels.c", ROOT / "web" / "ml" / "nn.js"


def source_hash() -> str:
    return hashlib.sha256(SRC.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        c, out = Path(td) / "k.c", Path(td) / "k.wasm"
        c.write_bytes(SRC.read_bytes())
        subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "wasm32-freestanding", "-O3", "-msimd128", "-mbulk-memory",
                        "-ffreestanding", "-nostdlib", "-Wl,--no-entry", "-Wl,--import-memory", "-Wl,-z,stack-size=8192", "-Wl,--strip-all",
                        "-o", str(out), str(c)], check=True, cwd=td)
        wasm = out.read_bytes()
    text = NN.read_text(encoding="utf-8")
    new, n = re.subn(r'const KERNELS = "[^"]*";.*', f'const KERNELS = "{base64.b64encode(wasm).decode()}";   // web_kernels.c {source_hash()}', text)
    assert n == 1
    NN.write_text(new, encoding="utf-8", newline="\n")
    print(f"{len(wasm)} bytes of WebAssembly embedded")
