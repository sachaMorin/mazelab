#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:1

# Load modules or activate environments if needed
module load anaconda
conda activate mazelab

cd ~/mazelab/train

NUM_SEEDS=5
MODEL=MLP
MAZE=20

python learn_maze_stoch.py --output_folder results_stoch_final --model $MODEL --env_size $MAZE --num_seeds $NUM_SEEDS --num_samples_total 1000 --num_samples_labeled 100 --expert stochastic 
python learn_maze_stoch.py --output_folder results_stoch_final --model $MODEL --env_size $MAZE --num_seeds $NUM_SEEDS --num_samples_total 1000 --num_samples_labeled 1000 --expert stochastic 
python learn_maze_stoch.py --output_folder results_stoch_final --model $MODEL --env_size $MAZE --num_seeds $NUM_SEEDS --num_samples_total 1000 --num_samples_labeled 100 --expert deterministic 
python learn_maze_stoch.py --output_folder results_stoch_final --model $MODEL --env_size $MAZE --num_seeds $NUM_SEEDS --num_samples_total 1000 --num_samples_labeled 1000 --expert deterministic
