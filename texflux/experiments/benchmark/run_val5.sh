#!/bin/bash
# Validation 5 (texflux/preregistration/VALIDATION_PLAN_5.md): everything after the ground-truth crops exist, run locally.
# usage: run_val5.sh VAL5_DIR RESULTS_DIR      (VAL5_DIR/gt/<clip>/*.png must exist: 30 clips x 16 frames, 336x640)
# env: PY (python), CKPT (dir with ft_edvr_v.pt ft_rdgv_s0.pt ft_rrdb.pt)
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
  [ -d $V/ftrrdb_$L ] || $PY finetune_baseline.py --infer $CKPT/ft_rrdb.pt --lr-root $V/lr_$L --clips $C --out $V/ftrrdb_$L > /dev/null
  echo inference $L done
done
# frozen configurations (VALIDATION_PLAN_5.md, section "Configurations")
CONF1=""; CONF2=""
for a in 0.4 0.6 0.8; do t=${a#0.}
  CONF1="$CONF1 L$t:$a,lin,plain,1,1 C$t:$a,cub,plain,1,1 B$t:$a,lin,bfecc,1,1 BC$t:$a,cub,bfecc,1,1 Bn$t:$a,lin,bfecc,0,1 CE$t:$a,cub,plain,1,1.3 BE$t:$a,lin,bfecc,1,1.3"
  CONF2="$CONF2 L$t:$a,lin,plain,1,1 B$t:$a,lin,bfecc,1,1 BC$t:$a,cub,bfecc,1,1 CE$t:$a,cub,plain,1,1.3"
done
for L in mild hard unseen; do
  $PY $HERE/sweep.py --in-root $V/rdgcvt_$L --clips $C --out-prefix $V/p_rdg_${L}_ --configs $CONF1
  $PY $HERE/sweep.py --in-root $V/ftrrdb_$L --clips $C --out-prefix $V/p_rrdb_${L}_ --configs $CONF2
  M="--method in=$V/rdgcvt_$L"; for cf in $CONF1; do n=${cf%%:*}; M="$M --method $n=$V/p_rdg_${L}_$n"; done
  [ -f $RES/val5_rdg_$L.json ] || $PY eval_frames.py --name val5_rdg_$L --gt-root $V/gt --clips $C --temporal-extra --no-fid $M --out $RES/val5_rdg_$L.json > $RES/val5_rdg_$L.log 2>&1
  M="--method in=$V/ftrrdb_$L"; for cf in $CONF2; do n=${cf%%:*}; M="$M --method $n=$V/p_rrdb_${L}_$n"; done
  [ -f $RES/val5_rrdb_$L.json ] || $PY eval_frames.py --name val5_rrdb_$L --gt-root $V/gt --clips $C --temporal-extra --no-fid $M --out $RES/val5_rrdb_$L.json > $RES/val5_rrdb_$L.log 2>&1
  echo eval $L done
done
