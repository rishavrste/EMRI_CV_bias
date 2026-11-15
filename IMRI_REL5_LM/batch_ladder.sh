#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# T ladder only (run_lm.py --arm ladder) of the 0PA + REL5_1 template at the IMRI points in $POINTS ("0:1:2"),
# to compare with the full-T fit. Needs SuperKludge_r on PN_v_3 and results/seeds.json
# (make_seeds.py). Each point logs to logs/ladder_idx{i}.log. Submit with:
#   qsub -N irl_a -v POINTS=0:1:2:3 -o logs/pbs_ladder_a.out -e logs/pbs_ladder_a.err batch_ladder.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/IMRI_REL5_LM

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    for p in \$(echo $POINTS | tr ':' ' '); do
        LOG=$D/logs/ladder_idx\$p.log
        python -u -c 'import few; print(few.__file__)' > \$LOG 2>&1
        python -u run_lm.py --points \$p --arm ladder >> \$LOG 2>&1
    done
"
