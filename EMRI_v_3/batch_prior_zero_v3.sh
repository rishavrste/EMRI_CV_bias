#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=12:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# prior_fit_v3.py --sigma: free CPU phase fit of $FORM with N(0, sigma^2) on every coefficient, at the grid points in
# $GRID_POINTS ("IMRI-0:IMRI-4") for every sigma in $SIGMAS ("1:3:10:30"), all in parallel. CPU only.
# Submit:
#   qsub -N pf_zero -v GRID_POINTS=IMRI-0:IMRI-4,FORM=REL4_1 -o logs/pbs_pf_zero.out -e logs/pbs_pf_zero.err batch_prior_zero_v3.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_v_3
SIGMAS=${SIGMAS:-1:3:10:30}
FORM=${FORM:-REL4_1}

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    cd $D
    for gp in \$(echo $GRID_POINTS | tr ':' ' '); do
        set -- \$(echo \$gp | tr '-' ' ')
        for s in $(echo $SIGMAS | tr ':' ' '); do
            python -u prior_fit_v3.py --grid \$1 --point \$2 --form $FORM --sigma \$s \
                > logs/prior_fit_\$1_idx\$2_${FORM}_zero_s\$s.log 2>&1 &
        done
    done
    wait
"
