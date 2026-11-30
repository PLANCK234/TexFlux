#!/bin/bash
# Validation 6 (texflux/preregistration/VALIDATION_PLAN_6.md). Needs VAL6_DIR/gt (extract_val6.py). Local, streaming evaluation.
# usage: run_val6.sh VAL6_DIR RESULTS_DIR      env: PY, CKPT (ft_edvr_v.pt ft_rdgv_s0.pt ft_rrdb.pt), RESRGAN (RealESRGAN_x4plus.pth)
set -e
HERE=$(cd $(dirname $0) && pwd); P3=$HERE/../../../generative_vsr
V=$1; RES=$2; PY=${PY:-python}; CKPT=${CKPT:-$P3/checkpoints}
C=$(ls $V/gt | tr '\n' ' ')
mkdir -p $RES
cd $P3
for L in mild hard unseen; do
  [ -d $V/lr_$L ] || $PY make_degraded_lr.py --gt-root $V/gt --clips $C --level $L --out-root $V/lr_$L > /dev/null
  [ -d $V/ftedvrv_$L ] || $PY finetune_baseline.py --infer $CKPT/ft_edvr_v.pt --lr-root $V/lr_$L --clips $C --out $V/ftedvrv_$L > /dev/null
  [ -d $V/rlrv_$L ] || $PY redegrade.py --hr-root $V/ftedvrv_$L --clips $C --out-root $V/rlrv_$L > /dev/null
  [ -d $V/rdgcv_$L ] || $PY finetune_baseline.py --infer $CKPT/ft_rdgv_s0.pt --lr-root $V/rlrv_$L --clips $C --out $V/rdgcv_$L > /dev/null
  [ -d $V/rdgcvt_$L ] || $PY fuse_dir.py --struct-root $V/ftedvrv_$L --detail-root $V/rdgcv_$L --sigma 4 --gain 1.25 --temporal 0.5 --clips $C --out-root $V/rdgcvt_$L > /dev/null
  if [ $L != unseen ]; then
    [ -d $V/ftrrdb_$L ] || $PY finetune_baseline.py --infer $CKPT/ft_rrdb.pt --lr-root $V/lr_$L --clips $C --out $V/ftrrdb_$L > /dev/null
    [ -d $V/resrgan_$L ] || $PY realesrgan_run.py --lr-root $V/lr_$L --clips $C --weights $RESRGAN --out-root $V/resrgan_$L > /dev/null
  fi
  echo inference $L done
done
# frozen configurations (VALIDATION_PLAN_6.md section 4)
C1=""; C2=""
for a in 0.4 0.6 0.8; do t=${a#0.}
  C1="$C1 L$t:$a,lin,plain,1,1 B$t:$a,lin,bfecc,1,1 BC$t:$a,cub,bfecc,1,1 CE$t:$a,cub,plain,1,1.3"
  C2="$C2 L$t:$a,lin,plain,1,1 B$t:$a,lin,bfecc,1,1"
done
for L in mild hard unseen; do
  [ -f $RES/val6_rdg_$L.json ] || $PY $HERE/stream_eval.py --gt-root $V/gt --in-root $V/rdgcvt_$L --clips $C --configs $C1 --keep-input --out $RES/val6_rdg_$L.json
done
for L in mild hard; do
  [ -f $RES/val6_rrdb_$L.json ] || $PY $HERE/stream_eval.py --gt-root $V/gt --in-root $V/ftrrdb_$L --clips $C --configs $C2 --keep-input --out $RES/val6_rrdb_$L.json
  [ -f $RES/val6_resrgan_$L.json ] || $PY $HERE/stream_eval.py --gt-root $V/gt --in-root $V/resrgan_$L --clips $C --configs $C2 --keep-input --out $RES/val6_resrgan_$L.json
done
echo VAL6_DONE
