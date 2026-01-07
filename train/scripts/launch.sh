#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=18:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:1

# Load modules or activate environments if needed
module load anaconda
conda activate mazelab

cd ~/mazelab/train

#NUM_SEEDS=5
#NUM_INTER=1
#MODEL=LOGISTIC

#for MAZE in 10x10 20x20 50x50; do
#    python learn_maze.py --output_folder results_final_v3 --model $MODEL --num_inter $NUM_INTER --maze $MAZE --num_goals 1 --num_seeds $NUM_SEEDS
#done

NUM_SEEDS=5
NUM_INTER=1
MODEL=MLP

for MAZE in 10x10 20x20 50x50; do
    python learn_maze.py --output_folder results_final_v3 --model $MODEL --num_inter $NUM_INTER --maze $MAZE --num_goals 1 --num_seeds $NUM_SEEDS
done

#MAZE=10x10
#for NUM_GOALS in 3 10; do
#    python learn_maze.py --output_folder results --model $MODEL --num_inter $NUM_INTER --maze $MAZE --num_goals $NUM_GOALS --num_seeds $NUM_SEEDS
#    python learn_maze.py --output_folder results --model $MODEL --num_inter $NUM_INTER --maze $MAZE --num_goals $NUM_GOALS --add_goal --num_seeds $NUM_SEEDS
#done

#python plot.py --output_folder results/plots_20x20_1x_1s/