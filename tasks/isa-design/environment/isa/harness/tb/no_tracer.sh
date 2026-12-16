#!/bin/bash
# Compile out the per-instruction tracer of snitch_cc (a debug-only block that writes one trace
# file per hart; it costs about 10% of simulation speed and fills local disks on long runs).
# The block is the one after the "// Tracer" heading, from its "pragma translate_off" to its
# "pragma translate_on"; it is wrapped in `ifdef SN_TRACE_ON (never defined). Fails if that block is
# not found exactly once. Usage: no_tracer.sh <hw/snitch_cluster/src/snitch_cc.sv>
set -euo pipefail
F=$1
n=$(grep -c '^  // Tracer$' "$F" || true)
[ "$n" = 1 ] || { echo "no_tracer: expected one '// Tracer' heading in $F, found $n"; exit 1; }
awk '
  /^  \/\/ Tracer$/ { in_t = 1 }
  in_t == 1 && /pragma translate_off/ { print; print "`ifdef SN_TRACE_ON"; in_t = 2; next }
  in_t == 2 && /pragma translate_on/ { print "`endif"; print; in_t = 3; next }
  { print }
  END { if (in_t != 3) exit 2 }
' "$F" > "$F.notrace" || { echo "no_tracer: tracer block not delimited as expected in $F"; rm -f "$F.notrace"; exit 1; }
mv "$F.notrace" "$F"
grep -n 'SN_TRACE_ON' "$F"
