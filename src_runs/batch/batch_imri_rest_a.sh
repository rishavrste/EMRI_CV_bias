#!/bin/bash
# Archived submission script of a finished src/ run (moved from src/). Outputs now go to src_runs/.
#PBS -P CFP03-CF-051
#PBS -N cv_imri_rest_a
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=250gb
#PBS -o /home/svu/e1583490/EMRI_CV_bias/src_runs/logs/imri_rest_a.output
#PBS -e /home/svu/e1583490/EMRI_CV_bias/src_runs/logs/imri_rest_a.error
#PBS -k oed

cd /home/svu/e1583490/EMRI_CV_bias/src
module load singularity

singularity exec --nv -e --env PARIS_SYSTEM_ID="$PARIS_SYSTEM_ID" \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd /home/svu/e1583490/EMRI_CV_bias/src/IMRI
    IMRI_POINTS=1,3,9,15,21 IMRI_TAG=a python gauss_cv_imri_grid_rest.py > /home/svu/e1583490/EMRI_CV_bias/src_runs/logs/IMRI/imri_grid_rest_a.log 2>&1
    wait
"
