#!/bin/bash -l
#SBATCH --job-name=marl
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-ws333
#SBATCH --qos=course
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --array=0-14

# One array task = one (model, seed) run: task i -> MODELS[i / #SEEDS], SEEDS[i % #SEEDS].
# Defaults give 3 models x 5 seeds = tasks 0-14. Override at submission, e.g.
#   MODELS="nbr_mlp gcn" SEEDS=0 FRAMES=120000 sbatch --array=0-1 --time=00:30:00 --job-name=smoke run_array.sh
#   MODELS=gcn_plain SEEDS="0 1 2" sbatch --array=0-2 run_array.sh
MODELS=(${MODELS:-mlp nbr_mlp gcn})
SEEDS=(${SEEDS:-0 1 2 3 4})
FRAMES=${FRAMES:-10000000}
RADIUS=${RADIUS:-1.0}

i=$SLURM_ARRAY_TASK_ID
NS=${#SEEDS[@]}
if (( i >= ${#MODELS[@]} * NS )); then
  echo "array index $i is out of range for ${#MODELS[@]} models x $NS seeds"; exit 1
fi
MODEL=${MODELS[$((i / NS))]}
SEED=${SEEDS[$((i % NS))]}

C=/course/2026/fall/ds/677/ikoutis/ws333
cd $C/marl
module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate $C/env

echo "job ${SLURM_ARRAY_JOB_ID}_${i} on $(hostname): model=$MODEL seed=$SEED frames=$FRAMES radius=$RADIUS"
nvidia-smi -L
python run_comm.py --model $MODEL --seed $SEED --frames $FRAMES --radius $RADIUS --out results
