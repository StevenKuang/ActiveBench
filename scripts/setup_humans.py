"""Download selected official Habitat avatars to an explicit asset directory."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = "79cd237f3cd009f1119ebedf0e7f0eff5f6581d7"
BASE = "https://huggingface.co/datasets/ai-habitat/habitat_humanoids"
TYPES = ["%s_%d" % (kind, i) for kind in ("female", "male", "neutral") for i in range(4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--types", nargs="+", choices=TYPES, default=["female_0", "male_0", "neutral_0"])
    args = parser.parse_args()
    with urllib.request.urlopen(BASE.replace("/datasets/", "/api/datasets/") +
                                "/tree/" + REVISION + "?recursive=true", timeout=60) as source:
        remote = {item["path"]: item for item in json.load(source) if item["type"] == "file"}
    paths = ["README.md"] + ["%s/%s%s" % (name, name, suffix)
                            for name in args.types for suffix in
                            (".urdf", ".glb", ".ao_config.json", "_motion_data_smplx.pkl")]
    manifest = {"source": BASE, "revision": REVISION, "files": {}}
    for relative in paths:
        target = args.out_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            url = BASE + "/resolve/" + REVISION + "/" + relative
            temporary = target.with_name(target.name + ".download")
            with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as dest:
                while True:
                    data = source.read(1024 * 1024)
                    if not data:
                        break
                    dest.write(data)
            temporary.replace(target)
        content = target.read_bytes()
        expected = remote[relative]
        if "lfs" in expected:
            checksum = hashlib.sha256(content).hexdigest()
            valid = checksum == expected["lfs"]["oid"]
        else:
            valid = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest() == expected["oid"]
        if not valid:
            raise ValueError("asset differs from pinned upstream revision: %s" % target)
        manifest["files"][relative] = hashlib.sha256(content).hexdigest()
        print(target, flush=True)
    (args.out_dir / "source.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
