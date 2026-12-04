#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=01:00:00
#PBS -l select=1:ngpus=1:mem=64gb
#PBS -k oed

# GPU checks before the LM jobs: check_model.py (GR limit: c = 0 gives plain 1PA; each coefficient reaches flux.py),
# then make_baseline.py (the 1PA floor). Exits 1 if any check FAILs or the baseline is missing, so the LM jobs can be
# submitted afterok on it.  qsub -N r4_1pa_check -o logs/pbs_check.out -e logs/pbs_check.err batch_check.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/IMRI_1PA_rel_4
singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $D
    python -u check_model.py > logs/check_model.log 2>&1
    python -u make_baseline.py > logs/make_baseline.log 2>&1
    grep -q PASS logs/check_model.log && ! grep -q FAIL logs/check_model.log && test -s results/baseline_1pa.json
"
