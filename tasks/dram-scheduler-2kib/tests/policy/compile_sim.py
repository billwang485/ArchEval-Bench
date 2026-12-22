"""Compile the visible simulator and optional bounded-policy adapter."""
from pathlib import Path
import subprocess


def compile_sim(source, output, candidate=None):
    source, output = Path(source), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in (source / "src").rglob("*.cs") if p.name != "Candidate.cs")
    if candidate:
        files.append(str(candidate))
    cmd = ["mcs", "-optimize+", "-nowarn:0219,0162,0164", "-r:Mono.Posix",
           "-r:System.Windows.Forms.dll", "-r:System.Drawing.dll", "-r:System.Data.dll",
           "-unsafe", "-out:" + str(output), *files]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise RuntimeError("simulator compilation failed: " + r.stdout[-4000:] + r.stderr[-4000:])

