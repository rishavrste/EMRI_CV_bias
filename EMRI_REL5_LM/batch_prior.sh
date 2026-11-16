#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# Prior arm (run_lm.py --arm $ARM, ARM = prior_1 by default) of the 0PA + REL5_1 template at the EMRI points in
# $POINTS ("2:3:6", one after another): start config.PRIOR_START[ARM], Gaussian prior on the coefficients of width
# config.PRIOR_WIDTH[ARM] along config.PRIOR_DIRS[ARM] -> results/$ARM/. Needs SuperKludge_r on PN_v_3 and the CPU
# fits (EMRI_v_3/results/phase_fit_EMRI_idx{i}_REL5_1.json). Each point logs to logs/{ARM}_idx{i}.log. Submit with:
#   qsub -N rel5_pa5 -v POINTS=2:3:6:7:8:10:13:17:20 -o logs/pbs_prior_1.out -e logs/pbs_prior_1.err batch_prior.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_REL5_LM
ARM=${ARM:-prior_1}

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
