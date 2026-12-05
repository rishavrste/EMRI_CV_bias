#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# LM of the 0PA + TK4 template (run_lm.py) at the EMRI points in $POINTS ("0:1:2", one after another): the "full" climb
# at T_FULL, then the T ladder if that ends below the 0PA overlap. Needs results/seeds/ (make_seeds.py, CPU).
# Each point logs to logs/lm_idx{p}.log. Submit from this folder with:
#   qsub -N emri_tk4_a -v POINTS=0:1:2:3:4 -o logs/pbs_lm_a.out -e logs/pbs_lm_a.err batch_lm.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_TK4

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    for p in \$(echo $POINTS | tr ':' ' '); do
        python -u run_lm.py --points \$p > logs/lm_idx\$p.log 2>&1
    done
"
