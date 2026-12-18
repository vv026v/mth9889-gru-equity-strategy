"""Fetch immutable public course data and verify exact local-snapshot checksums."""
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "data_manifest.json").read_text())
destination = ROOT / "data"
destination.mkdir(exist_ok=True)
for filename, details in manifest["files"].items():
    target = destination / filename
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == details["sha256"]:
        print(f"Verified existing {filename}", flush=True)
        continue
    url = (f"https://raw.githubusercontent.com/{manifest['repository']}/"
           f"{manifest['commit']}/final_project/{filename}")
    print(f"Downloading {filename} from pinned course snapshot...", flush=True)
    temporary = target.with_suffix(target.suffix + ".download")
    urllib.request.urlretrieve(url, temporary)
    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if digest != details["sha256"]:
        raise RuntimeError(f"Checksum mismatch for {filename}; refusing to use unverified data")
    temporary.replace(target)
    print(f"Verified {filename}", flush=True)
