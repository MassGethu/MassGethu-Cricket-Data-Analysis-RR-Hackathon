"""Replay published supplied-mode entry points in a fresh private local directory."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
review = ROOT / "outputs/review"
review.mkdir(exist_ok=True)
scratch = Path(tempfile.mkdtemp(prefix="rr-review-"))
analysis = scratch / "analysis"
analysis.mkdir()
for script in (ROOT / "analysis").glob("*.py"):
    shutil.copy2(script, analysis)
for csv in ROOT.glob("*.csv"):
    (scratch / csv.name).symlink_to(csv)
out = scratch / "outputs"
out.mkdir()
# This optional historical model supplies a comparison and the league evidence column.
(out / "combined").symlink_to(ROOT / "outputs/combined", target_is_directory=True)
scripts = sorted(analysis.glob("p1_*.py"))
if (Path.home() / "Downloads/RR-External/cricket-mcp/data/cricket.duckdb").is_file():
    scripts += sorted(analysis.glob("x[123]_*.py"))
else:
    shutil.copytree(ROOT / "outputs/external", out / "external")
scripts += sorted(analysis.glob("p[234]_*.py"))
scripts += sorted(analysis.glob("p5_0[12]_*.py")) + list(analysis.glob("x4_*.py"))
scripts += sorted(analysis.glob("p5_0[3456]_*.py"))
env = dict(os.environ, RR_DATA="supplied", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
log = review / "replay.log"
with log.open("w") as stream:
    for script in scripts:
        print(script.name, flush=True)
        print(script.name, file=stream, flush=True)
        subprocess.run([sys.executable, script], cwd=scratch, env=env, stdout=stream, stderr=stream, check=True)
def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
with (review / "replay_comparison.tsv").open("w") as stream:
    print("output\tidentical_bytes", file=stream)
    for f in sorted(out.glob("**/*")):
        if f.is_file():
            orig = ROOT / "outputs" / f.relative_to(out)
            if orig.is_file():
                print(f.relative_to(out), digest(f) == digest(orig), sep="\t", file=stream)
print("Scratch copy:", scratch)
