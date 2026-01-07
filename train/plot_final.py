import enum
import argparse
import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from utils import torch_predict, Direction, markers, colors, load_data, load_maze_img
from plot import plot_labels, aggregated_plot, plot_loss_curves, plot_acc_curves

# Increase matplotlib font sizes for readability
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 13,
})

def aggregated_plot_final(last_plots, args, ax, title="", metric="test_acc", postfix="", linestyle="solid"):
        if args.add_goal:
            postfix += "-GC"
            linestyle = "--"
        
        # Plot last performance averaged over 
        ax.errorbar(args.train_splits, 
                    [np.mean(last_plots[s]["policy"][metric]) for s in args.train_splits],
                    [np.std(last_plots[s]["policy"][metric]) for s in args.train_splits], label="BC"+postfix, capsize=3, marker=".", color="tab:blue", linestyle=linestyle)
        #plt.plot(args.train_splits, [np.mean(data_plots[s]["idm_test_acc"]) for s in args.train_splits], label="IDM Test Accuracy")
        ax.errorbar(args.train_splits, 
                    [np.mean(last_plots[s]["idm"][metric]) for s in args.train_splits],
                    [np.std(last_plots[s]["idm"][metric]) for s in args.train_splits], label="IDM Lab."+postfix, capsize=3, marker=".", color="tab:orange", linestyle=linestyle)
        ax.set_title(title)
        if metric == "test_acc":
            ax.set_ylim(0.2, 1.05)
        elif metric == "test_loss":
            print("")
            #ax.set_ylim(0, 50)
            #ax.set_ylim(0.2, 1.05)
        #ax.set_xlabel("Training Size")
        #ax.set_ylabel("Test accuracy")
        return ax

if __name__ == "__main__":
    ### Maze complexity plot, no conditioning ###
    mazes = ["10x10", "20x20", "50x50"]
    exp_root = 'results_final_v3'
    metric = "test_acc"
    if metric == "test_acc":
        y_label = "Test acc."
    elif metric == "test_loss":
        y_label = "Test CE loss"
    else:
        y_label = "????????"

    # create maze images
    fig, axes = plt.subplots(1, 3, figsize=(10, 2), dpi=300)
    for i, maze in enumerate(mazes):
        # get data folder
        output_folder = f"{exp_root}/MLP_{maze}_1x_5s_1gFalse"
        with open(f"{output_folder}/args.pkl", "rb") as f:
            exp_args = pickle.load(f)
        data_folder = exp_args.data_folder

        # load maze image
        maze_img = load_maze_img(data_folder)
        maze_img = maze_img[:, :, [2, 1, 0]]  # fix RGB
        print(maze_img.min(), maze_img.max(), maze_img.shape)

        # plot
        axes[i].imshow(maze_img)
        #axes[0, i].set_title(f"{maze} maze")
        axes[i].set_ylabel(f"{maze}")
        axes[i].get_xaxis().set_ticks([])
        axes[i].get_yaxis().set_ticks([])
    
    fig.tight_layout()
    fig.savefig(f"{exp_root}/maze_imgs")
    fig.clf()

    # create plot showing maze image next to test accuracy curves for different data split.
    args = {"mlp":{}, "logistic": {}}
    last_plots = {"mlp":{}, "logistic": {}}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.3), dpi=300)

    for i, maze in enumerate(mazes):
        # load output of experiment
        output_folder = f"{exp_root}/MLP_{maze}_1x_5s_1gFalse"
        with open(f"{output_folder}/args.pkl", "rb") as f:
            args['mlp'][maze] = pickle.load(f)
        with open(f"{output_folder}/last_plots.pkl", "rb") as f:
            last_plots['mlp'][maze] = pickle.load(f)
        
        output_folder = f"{exp_root}/LOGISTIC_{maze}_1x_5s_1gFalse"
        with open(f"{output_folder}/args.pkl", "rb") as f:
            args['logistic'][maze] = pickle.load(f)
        with open(f"{output_folder}/last_plots.pkl", "rb") as f:
            last_plots['logistic'][maze] = pickle.load(f)
        
        axes[i] = aggregated_plot_final(last_plots['logistic'][maze], args["logistic"][maze], axes[i], metric=metric, postfix=" (LR)")
        axes[i] = aggregated_plot_final(last_plots['mlp'][maze], args["mlp"][maze], axes[i], metric=metric, postfix=" (MLP)", linestyle='dashed')
        if i == 0:
            axes[i].set_ylabel(y_label)
        axes[i].set_xlabel("Train split")
        axes[i].grid()
    fig.tight_layout()
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.4), ncol=4, frameon=True)
    fig.subplots_adjust(bottom=0.4)
    fig.savefig(f"{exp_root}/maze_size_plot_{metric}")
    fig.clf()
    
    # image based exp
    args = {"cnn":{}, "linear_max_cnn": {}}
    last_plots = {"cnn":{}, "linear_max_cnn": {}}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.3), dpi=300)

    for i, maze in enumerate(mazes):
        # load output of experiment
        output_folder = f"{exp_root}/CNN_{maze}_5s_1gFalse_0.0n"
        with open(f"{output_folder}/args.pkl", "rb") as f:
            args['cnn'][maze] = pickle.load(f)
        with open(f"{output_folder}/last_plots.pkl", "rb") as f:
            last_plots['cnn'][maze] = pickle.load(f)
        
        output_folder = f"{exp_root}/LINEAR_CNN_{maze}_5s_1gFalse_0.0n"
        with open(f"{output_folder}/args.pkl", "rb") as f:
            args['linear_max_cnn'][maze] = pickle.load(f)
        with open(f"{output_folder}/last_plots.pkl", "rb") as f:
            last_plots['linear_max_cnn'][maze] = pickle.load(f)

        axes[i] = aggregated_plot_final(last_plots['linear_max_cnn'][maze], args['linear_max_cnn'][maze], axes[i], metric=metric, postfix=" (1L CNN)")
        axes[i] = aggregated_plot_final(last_plots['cnn'][maze], args["cnn"][maze], axes[i], metric=metric, postfix=" (5L CNN)", linestyle='dashed')
        if i == 0:
            axes[i].set_ylabel(y_label)
        axes[i].set_xlabel("Train split")
        axes[i].grid()
    fig.tight_layout()
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.4), ncol=4, frameon=True)
    fig.subplots_adjust(bottom=0.4)
    fig.savefig(f"{exp_root}/maze_size_plot_img_{metric}")
    fig.clf()
    



    """
    ### Plot goal conditioning ###
    goals = [1, 3, 10]
    args = {}
    last_plots = {}

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.5), dpi=300)
    for i, goal in enumerate(goals):
        for goal_conditioned in [False, True]:
            if goal == 1 and goal_conditioned: 
                continue
            # load output of experiment
            output_folder = f"results/MLP_10x10_1x_5s_{goal}g{goal_conditioned}"
            with open(f"{output_folder}/args.pkl", "rb") as f:
                args[goal] = pickle.load(f)
            with open(f"{output_folder}/last_plots.pkl", "rb") as f:
                last_plots[goal] = pickle.load(f)
            
            if goal_conditioned:
                postfix = "-GC"
            else:
                postfix = ""
            axes[i] = aggregated_plot_final(last_plots[goal], args[goal], axes[i])
            if i == 0:
                axes[i].set_ylabel("Test acc.")
            if i == 1:
                axes[i].set_xlabel("Train split")
            if i == 2:
                #axes[i].legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
                axes[i].legend()
        axes[i].set_title(f"# goals = {goal}")
        axes[i].grid()
    fig.tight_layout()
    fig.savefig("results/goal_plot")
    """

        
        

    
        


    
    
    # plots
    #plot_labels(X_policy, y_policy, "Ground Truth Policy", args, X_train=None, filename=f"{args.output_folder}/ground_truth_policy.png")
    #aggregated_plot(last_plots, args)
    #for TRAIN_SPLIT in args.train_splits:
    #    plot_loss_curves(data_plots, TRAIN_SPLIT, args)
    #    plot_acc_curves(data_plots, TRAIN_SPLIT, args)