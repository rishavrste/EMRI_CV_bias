#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# GPU waveform LM of the 1PA + 1PA_REL4 template against the 2PA signal (run_lm.py) at the IMRI points in $POINTS
# ("0:1:2", one after another): full T from the injection with c = 0, then the T ladder if that ends below the 1PA
# floor. Needs SuperKludge_r on 1PA_rel_4, results/seeds.json (make_seeds.py) and results/baseline_1pa.json
# (batch_check.sh). Each point logs to logs/lm_idx{i}.log. Submit with:
#   qsub -N r4_1pa_a -W depend=afterok:<check job> -v POINTS=0:1:2:3:4 -o logs/pbs_lm_a.out -e logs/pbs_lm_a.err batch_lm.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/IMRI_1PA_rel_4
ARM=${ARM:-auto}
TAG=$([ "$ARM" = auto ] && echo "" || echo "${ARM}_")

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    for p in \$(echo $POINTS | tr ':' ' '); do
        LOG=$D/logs/lm_${TAG}idx\$p.log
        python -u -c 'import few, stableemrifisher as s; print(few.__file__, s.__file__)' > \$LOG 2>&1
        python -u run_lm.py --points \$p --arm $ARM >> \$LOG 2>&1
    done
"
