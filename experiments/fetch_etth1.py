"""Fetch the upstream ETTh1 CSV for optional raw-data training."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
SHA256 = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
DEST = Path(__file__).resolve().parent / "ETTh1.csv"


def verify(payload):
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("ETTh1 SHA-256 differs from the recorded experimental version.")


def main():
    if DEST.exists():
        verify(DEST.read_bytes())
    else:
        with urlopen(URL, timeout=30) as response:
            payload = response.read()
        verify(payload)
        with DEST.open("xb") as file:
            file.write(payload)
    print(f"Verified upstream ETTh1: {DEST}")


if __name__ == "__main__":
    main()
