#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=00:30:00
#PBS -l select=1:ngpus=1:mem=64gb
#PBS -k oed

# GPU check of the TK4 waveform path (check_model.py): GR limit, response, all four coefficient slots.
# Exits non-zero on any failure, so LM jobs submitted with -W depend=afterok:<this job> do not start.
#   qsub -N emri_tk4_check -o logs/pbs_check.out -e logs/pbs_check.err batch_check.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_TK4

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    python -u check_model.py > logs/check_model.log 2>&1
"
