#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=12:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# phase_fit.py at the IMRI grid points in $POINTS ("0:1:...:24" by default), all in parallel on one node.
# CPU-only fits on a 1-GPU allocation (hopper gives cores with GPUs; a CPU-only request became 3 GPUs and waited); needs SuperKludge_r on 1PA_rel_4. Submit:
#   qsub -N pf_1pa_rel4 -o logs/pbs_pf.out -e logs/pbs_pf.err batch_phase_fit.sh
module load singularity
D=/home/svu/e1583490/EMRI_CV_bias/IMRI_1PA_rel_4
POINTS=${POINTS:-$(seq -s: 0 24)}

singularity exec -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    cd $D
    mkdir -p logs results
    for p in \$(echo $POINTS | tr ':' ' '); do
        python -u phase_fit.py --point \$p > logs/phase_fit_IMRI_idx\$p.log 2>&1 &
    done
    wait
"
