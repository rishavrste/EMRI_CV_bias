#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=04:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# 1. check_model.py: the waveform path reaches flux.py's LEAD7_CO (GR limit, every slot).
# 2. start_fisher.py: data Fisher and gradient at the CPU free-fit start of the points in $POINTS ("4:9:14",
#    default the 9 points with a CPU fit) -> results/start_fisher/. Then run prior_scan.py on the login node.
# Needs SuperKludge_r on LEAD7_CO. Submit with:
#   qsub -N el7_start -o logs/pbs_start.out -e logs/pbs_start.err batch_start.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_LEAD7_LM
POINTS=${POINTS:-4:9:14:19:24:0:3:7:12}

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    python -u check_model.py > logs/check_model.log 2>&1
    python -u start_fisher.py --points \$(echo $POINTS | tr ':' ' ') > logs/start_fisher.log 2>&1
"
