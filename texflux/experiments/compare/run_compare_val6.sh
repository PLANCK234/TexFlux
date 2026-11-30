#!/bin/bash
# Post-hoc (not pre-registered) transport comparison on the validation-6 inputs: DGAF-VSR's OGWM (centred, and torch
# conventions at a = 0.6), Lanczos-4 (TAA practice), and L at a = 0.6 again as a determinism check against val6_*.json.
# L and B at all three a come from the validation-6 JSONs. Four inputs in parallel.
# usage: run_compare_val6.sh VAL6_DIR RESULTS_DIR      env: PY
HERE=$(cd $(dirname $0) && pwd)
V=$1; RES=$2; PY=${PY:-python}
C=$(ls $V/gt | tr '\n' ' ')
CF="L6:0.6,lin,plain,1,1 OGt6:0.6,lin,ogwm,1,1"
for a in 0.4 0.6 0.8; do t=${a#0.}; CF="$CF OGc$t:$a,lin,ogwmc,1,1 LZ$t:$a,lz,plain,1,1"; done
mkdir -p $RES
for job in rdg:rdgcvt_mild:mild rdg:rdgcvt_hard:hard rdg:rdgcvt_unseen:unseen resrgan:resrgan_hard:hard; do
  IFS=: read g d L <<< "$job"
  [ -f $RES/cmp_${g}_$L.json ] || $PY $HERE/compare_eval.py --gt-root $V/gt --in-root $V/$d --clips $C --configs $CF \
      --out $RES/cmp_${g}_$L.json > $RES/cmp_${g}_$L.log 2>&1 &
done
wait
echo CMP_DONE
