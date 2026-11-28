#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=12:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# 16-parameter Fisher at the best LM fit of each point in $POINTS for CASE (config.CASES, default prior; the prior F
# is added), then the summary table. Submit with:
#   qsub -N il7_fisher -o logs/pbs_fisher.out -e logs/pbs_fisher.err batch_fisher.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/IMRI_LEAD7_LM
CASE=${CASE:-prior}
POINTS=${POINTS:-4:9:14:19:24:0:3:7:12}

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    python -u fisher_at_best.py --case $CASE --points \$(echo $POINTS | tr ':' ' ') > logs/fisher_at_best_$CASE.log 2>&1
    REL5_CASE=$CASE python -u make_summary.py > logs/make_summary_$CASE.log 2>&1
"
