#!/bin/bash
#SBATCH --job-name=tune
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=1-21
#SBATCH --output=/home/%u/logs/%x-%a-%j.out
module load python
source /scratch/$USER/envs/stocknet/bin/activate
cd ~/project/dl/m4_workspace || exit 1
SEED=${SEED:-42}
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" tune_grid.txt)
echo "[tune] cfg $SLURM_ARRAY_TASK_ID seed $SEED: $ARGS"
python train.py --max-empty-days 5 $ARGS --seed $SEED --run-name tune/p5_cfg${SLURM_ARRAY_TASK_ID}_seed${SEED}
