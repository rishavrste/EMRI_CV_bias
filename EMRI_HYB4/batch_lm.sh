#!/bin/bash
#PBS -P CFP05-CF-131
#PBS -l walltime=72:00:00
#PBS -l select=1:ngpus=1:mem=128gb
#PBS -k oed

# The fit of each EMRI point in $POINTS ("0:1:2", one after another) with run_point.py: the CPU seed if it is not on
# disk yet, then the GPU LM ("full" at T_FULL, the T ladder if that ends below the 0PA overlap).
# Each point logs to logs/lm_idx{p}.log. Submit from this folder:
#   qsub -N emri_hyb4_a -W depend=afterok:<check job> -v POINTS=0:1:2:3:4 -o logs/pbs_lm_a.out -e logs/pbs_lm_a.err batch_lm.sh
module load singularity

singularity exec --nv -e \
/app1/common/singularity-img/hopper/cuda/cuda_12.4.1-cudnn-devel-u22.04.sif \
bash -lc "
    source /home/svu/e1583490/bias_inference_emri/.venv/bin/activate
    cd $PBS_O_WORKDIR
    for p in \$(echo $POINTS | tr ':' ' '); do
        python -u run_point.py --points \$p > logs/lm_idx\$p.log 2>&1
    done
"
