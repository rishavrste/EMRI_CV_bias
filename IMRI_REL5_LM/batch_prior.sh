#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# Prior arm (run_lm.py --arm $ARM, ARM = prior (default) or prior_2) of the 0PA + REL5_1 template at the IMRI points
# in $POINTS ("1:2:3"): CPU free-fit start, Gaussian prior on the coefficients of width config.PRIOR_WIDTH[ARM].
# Needs SuperKludge_r on PN_v_3 and the CPU fits (EMRI_v_3/results/phase_fit_IMRI_idx{i}_REL5_1.json).
# Each point logs to logs/{ARM}_idx{i}.log. Submit with:
#   qsub -N irp_a -v POINTS=1:2:3:4 -o logs/pbs_prior_a.out -e logs/pbs_prior_a.err batch_prior.sh
#   qsub -N irp2_a -v POINTS=1:2:3:4,ARM=prior_2 -o logs/pbs_prior_2_a.out -e logs/pbs_prior_2_a.err batch_prior.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/IMRI_REL5_LM
ARM=${ARM:-prior}

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    for p in \$(echo $POINTS | tr ':' ' '); do
        LOG=$D/logs/${ARM}_idx\$p.log
        python -u -c 'import few; print(few.__file__)' > \$LOG 2>&1
        python -u run_lm.py --points \$p --arm $ARM >> \$LOG 2>&1
    done
"
