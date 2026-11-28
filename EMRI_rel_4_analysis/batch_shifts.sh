#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=12:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# Shifted Fishers at the REL4_1 best fits (shifted_fishers.py), points $POINTS ("0:1:2"). Needs SuperKludge_r on rel_4.
#   POINTS=0:1:2:3:4 qsub -N rel4_shift_a -o logs/pbs_shift_a.out -e logs/pbs_shift_a.err batch_shifts.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_rel_4_analysis
PTS=$(echo $POINTS | tr ':' ' ')
TAG=$(echo $POINTS | tr ':' '-')
LOG=$D/logs/shifts_idx$TAG.log

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    python -u -c 'import few, stableemrifisher.fisher.stablederivative as s; print(few.__file__); print(s.__file__)' > $LOG 2>&1
    python -u shifted_fishers.py --points $PTS >> $LOG 2>&1
"
