#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# Prior arm (run_lm.py --arm $ARM, default prior) of the 0PA + LEAD7_CO template at the points in $POINTS
# ("4:9:14", one after another): start config.PRIOR_START[ARM], Gaussian prior on the coefficients of width
# config.PRIOR_WIDTH[ARM] along config.PRIOR_DIRS[ARM] -> results/$ARM/. Needs SuperKludge_r on LEAD7_CO and the CPU
# fits (EMRI_v_3/results/phase_fit_IMRI_idx{i}_LEAD7_CO.json). Each point logs to logs/{ARM}_idx{i}.log. Submit with:
#   qsub -N il7_p_a -v POINTS=4:9:14 -o logs/pbs_prior_a.out -e logs/pbs_prior_a.err batch_prior.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/IMRI_LEAD7_LM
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
