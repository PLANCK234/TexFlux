#!/bin/bash
# REDS4 (official bicubic x4 protocol, 4 clips x 100 frames, 1280x720): our transports as a plug-in on top of
# DGAF-VSR (CVPR 2026, official weights, run on the A6000) and of the official Real-ESRGAN. Post-hoc; REDS4 is our dev set
# and DGAF-VSR's test set (DGAF-VSR was trained on REDS train without REDS4).
# usage: run_reds4_plugin.sh REDS4_DIR RESULTS_DIR     (REDS4_DIR/gt, REDS4_DIR/dgaf, REDS4_DIR/resrgan)    env: PY
HERE=$(cd $(dirname $0) && pwd)
D=$1; RES=$2; PY=${PY:-python}
CF=""
for a in 0.4 0.6 0.8; do t=${a#0.}; CF="$CF L$t:$a,lin,plain,1,1 B$t:$a,lin,bfecc,1,1 OGc$t:$a,lin,ogwmc,1,1"; done
mkdir -p $RES
for g in dgaf resrgan; do
  [ -f $RES/reds4_$g.json ] || $PY $HERE/compare_eval.py --gt-root $D/gt --in-root $D/$g --clips 000 011 015 020 --configs $CF \
      --keep-input --out $RES/reds4_$g.json > $RES/reds4_$g.log 2>&1 &
done
wait
echo REDS4_DONE
