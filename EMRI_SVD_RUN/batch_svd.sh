#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=12:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# svd_forms.py: rate fit of every SVD form at all 50 grid tracks, then the dephasing test at EMRI idx0, 4, 7, 19
# and IMRI idx0, 4, in parallel. CPU only. Needs SuperKludge_r on PN_v_3 or LEAD7_CO and
# check_models/results/track_*.npz. Submit:
#   qsub -N svd_forms -o logs/pbs_svd.out -e logs/pbs_svd.err batch_svd.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/EMRI_SVD_RUN

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    cd $D
    python -u svd_forms.py --rates > logs/rates_svd.log 2>&1 &
    for gp in 'EMRI 0' 'EMRI 4' 'EMRI 7' 'EMRI 19' 'IMRI 0' 'IMRI 4'; do
        set -- \$gp
        python -u svd_forms.py --dephase --grid \$1 --point \$2 > logs/dephase_svd_\$1_idx\$2.log 2>&1 &
    done
    wait
"
