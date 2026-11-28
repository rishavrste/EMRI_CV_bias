#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -N emri_blind
#PBS -l walltime=02:00:00
#PBS -l select=1:ngpus=1:mem=100gb
#PBS -o /home/svu/e1583490/EMRI_CV_bias/blind_signals/logs/batch_blind.output
#PBS -e /home/svu/e1583490/EMRI_CV_bias/blind_signals/logs/batch_blind.error
#PBS -k oed

# Four blind EMRI signals -> emri_search_integration/blind/inbox; the truth stays in this folder.
DIR=/home/svu/e1583490/EMRI_CV_bias/blind_signals
module load singularity

singularity exec --nv -e --env PARIS_SYSTEM_ID="$PARIS_SYSTEM_ID" \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $DIR
    python make_blind_signals.py > logs/make_blind.log 2>&1
"
