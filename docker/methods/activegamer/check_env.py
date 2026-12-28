"""Check the installed packages against the pip, conda and native locks."""
from pathlib import Path
import json
import re
import subprocess
import sys

def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def parse(lines):
    out = {}
    for line in lines:
        line = line.strip()
        if "==" in line and not line.startswith("#"):
            name, version = line.split("==", 1)
            out[norm(name)] = version
    return out


locks = Path(sys.argv[1])
expected = {}
for group in ("pip", "opencv-order", "conda-and-native"):
    pins = parse((locks / f"activegamer-{group}.txt").read_text().splitlines())
    if expected.keys() & pins.keys():
        raise ValueError(f"Duplicate package in {group} lock")
    expected.update(pins)
freeze = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], check=True,
                        capture_output=True, text=True).stdout.splitlines()
actual = parse(freeze)
missing = sorted(k for k in expected if k not in actual)
changed = sorted("%s: %s != %s" % (k, actual[k], expected[k]) for k in expected
                 if k in actual and actual[k] != expected[k])
extra = sorted(k for k in actual if k not in expected)
check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
report = {"missing": missing, "changed": changed, "extra": extra,
          "pip_check_exit": check.returncode, "pip_check": check.stdout.splitlines(),
          "freeze": freeze}
with open(sys.argv[2], "w") as handle:
    json.dump(report, handle, indent=1)
print(json.dumps({k: report[k] for k in ("missing", "changed", "extra", "pip_check_exit")}))
# pip check is informational: the reference env already reports numpy-quaternion/numpy<2
# and habitat-sim pins as broken requirements.
sys.exit(1 if missing or changed or extra else 0)
