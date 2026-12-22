"""Pinned source acquisition and engineering-only simulator adapter."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request

from compile_sim import compile_sim

COMMIT = "607d1f518ccbc18f99e0e6ee857012d5f7415608"
URL = f"https://codeload.github.com/CMU-SAFARI/RamulatorSharp/tar.gz/{COMMIT}"
SHA256 = "494950af2b282b14634871445d254225ca479593a4cb03b8540efee26ea7998d"


def prepare(archive, destination, public=False):
    archive, destination = Path(archive), Path(destination)
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive)
    with archive.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != SHA256:
        raise ValueError("source archive digest mismatch")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        for m in t:
            path = PurePosixPath(m.name)
            if path.is_absolute() or '..' in path.parts or '\\' in m.name:
                raise ValueError('unsafe simulator archive path')
            parts = path.parts[1:]
            # The archive also contains third-party SPEC/TPC-derived traces.
            # Never extract or redistribute those, including in private images.
            if not parts or parts[0] not in ("src", "LICENSE"):
                continue
            if not m.isfile() and not m.isdir():
                raise ValueError('unsafe simulator source archive member')
            if m.isfile():
                out = destination.joinpath(*parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(t.extractfile(m).read())
    # Mono 6.8's generic lookahead misparses this cast after '<'. Equivalent comparison.
    p = destination / "src/Sim/SimStat.cs"
    s = p.read_bytes()
    a = b"j < ((StatObject[,])o).GetLength(1)"
    assert s.count(a) == 1
    s = s.replace(a, b"((StatObject[,])o).GetLength(1) > j")
    # Preserve rate precision in machine-readable measurements.
    p.write_bytes(s.replace(b'tw.Write("{0:0.###e0}", rate);', b'tw.Write("{0:R}", rate);'))
    # Measure a warmed controller/processor even with already cache-filtered traces.
    p = destination / "src/Sim/Sim.cs"
    s = p.read_bytes()
    a = b"Config.proc.cache_enabled && (Config.warmup_cycle_max > 0)"
    assert s.count(a) == 1
    p.write_bytes(s.replace(a, b"(Config.warmup_cycle_max > 0)"))
    if public:
        sched = destination / "src/MemSched"
        for p in sched.glob("*.cs"):
            if p.name not in ("MemSched.cs", "MemSchedStat.cs", "FRFCFS.cs", "MemSchedConfig.cs"):
                p.unlink()
        p = sched / "MemSchedConfig.cs"
        p.write_text('''using System;
using Ramulator.Sim;
namespace Ramulator.MemSched {
public class MemSchedConfig : ConfigGroup {
 public string sched_algo="FRFCFS", wbsched_algo="FRFCFS";
 public Type typeof_sched_algo, typeof_wbsched_algo;
 public int row_hit_cap=4, frfcfs_qos_threshold=2000;
 protected override bool set_special_param(string p,string v) { return false; }
 public override void finalize() {
  typeof_sched_algo=Type.GetType("Ramulator.MemSched."+sched_algo);
  typeof_wbsched_algo=Type.GetType("Ramulator.MemSched."+wbsched_algo);
 }
} }
''')
    return destination

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("destination")
    ap.add_argument("--archive", default="/tmp/simulator.tar.gz")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--source-only", action="store_true", help="prepare source without private traces")
    ap.add_argument("--trace-manifest", type=Path, default=Path(__file__).with_name('memben.json'))
    ap.add_argument("--trace-archives", type=Path, default=Path('/tmp/memben-archives'))
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    prepare(a.archive, a.destination, a.public)
    if not a.public and not a.source_only:
        from memben import prepare_traces
        prepare_traces(Path(a.destination) / 'traces/MemBen', a.trace_manifest, a.trace_archives)
    if a.compile:
        compile_sim(a.destination, Path(a.destination) / "bin/sim.exe")
