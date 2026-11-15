#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=12:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# prior_fit_v3.py (REL5_1) at the grid points in $GRID_POINTS ("EMRI-0:EMRI-4"), for every k in $KS ("1:0.1:0.01")
# and every direction set in $DIRSETS ("u1:u1,w_m2"), all in parallel. CPU only; needs SuperKludge_r on PN_v_3.
# Submit:
#   qsub -N pf_prior -v GRID_POINTS=EMRI-0:EMRI-4:EMRI-16:EMRI-19 -o logs/pbs_pf_prior.out -e logs/pbs_pf_prior.err batch_prior_fit_v3.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_v_3
KS=${KS:-1:0.1:0.01}
DIRSETS=${DIRSETS:-u1:u1,w_m2}

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    cd $D
    for gp in \$(echo $GRID_POINTS | tr ':' ' '); do
        set -- \$(echo \$gp | tr '-' ' ')
        for k in $(echo $KS | tr ':' ' '); do
            for dirs in $(echo $DIRSETS | tr ':' ' '); do
                tag=\$(echo \$dirs | tr ',' '+')
                python -u prior_fit_v3.py --grid \$1 --point \$2 --k \$k --dirs \$dirs \
                    > logs/prior_fit_\$1_idx\$2_\${tag}_k\$k.log 2>&1 &
            done
        done
    done
    wait
"
