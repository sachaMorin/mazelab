from typing import Tuple, List, Optional
import os
import pickle

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import argparse

from training import train_torch_model
from utils import torch_predict
from plot import avg_rew_barplot

# /home/mila/l/lachaseb/mazelab/train/learn_maze_many_sol.py

# Actions: 0=left, 1=right, 2=down, 3=up
ACTION_NAMES = ("left", "right", "down", "up")


class GridEnv:
    """
    Square grid environment.
    State is (row, col) with (0,0) top-left and (n-1,n-1) bottom-right goal.
    Deterministic transitions. No interior walls. Trying to move outside keeps you in place.
    """

    def __init__(self, size: int):
        assert size >= 2, "size must be >= 2"
        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.state = self.start

    def evaluate_policy(self, model, num_episodes: int, device) -> float:
        """
        Evaluate the policy model on the environment.
        Returns the proportion of episodes that reach the goal.
        """
        model.eval()
        successes = 0
        distance_sum = 0
        # import ipdb; ipdb.set_trace()
        with torch.no_grad():
            for _ in range(num_episodes):
                state = self.reset()
                max_steps = int(2.5 * self.size)  # 2 * self.size should be enough
                best_distance = np.inf
                for _ in range(max_steps):
                    # scale state
                    scaled_state = model.scaler.transform(np.array([state]))
                    # Convert state to tensor and get action
                    state_tensor = torch.tensor(scaled_state, dtype=torch.float32).to(device)
                    logits = model(state_tensor)
                    action = logits.argmax(dim=1).item()
                    #print(f"state {state} action {action} ({ACTION_NAMES[action]}) logits {logits}")
                    # Step environment
                    state, _, done = self.step(action)
                    distance = np.abs(state[0] - self.goal[0]) + np.abs(state[1] - self.goal[1])
                    if distance < best_distance:
                        best_distance = distance
                    if done:
                        successes += 1
                        break
                distance_sum += best_distance
        return successes / num_episodes, distance_sum / num_episodes

    def reset(self) -> Tuple[int, int]:
        self.state = self.start
        return self.state

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool]:
        r, c = self.state
        if action == 0:  # left
            nc = max(0, c - 1)
            nr = r
        elif action == 1:  # right
            nc = min(self.size - 1, c + 1)
            nr = r
        elif action == 2:  # down
            nr = min(self.size - 1, r + 1)
            nc = c
        elif action == 3:  # up
            nr = max(0, r - 1)
            nc = c
        else:
            raise ValueError("invalid action")

        self.state = (nr, nc)
        done = self.state == self.goal
        reward = 1.0 if done else 0.0
        return self.state, reward, done


def expert_policy_stoch(state: Tuple[int, int], size: int) -> Optional[np.ndarray]:
    """
    Expert policy:
    - On right border (col == size-1): choose down with prob 1.
    - On bottom border (row == size-1): choose right with prob 1.
    - Else: choose right or down with probability 1/2 each.
    - At goal: return None.
    Returns a length-4 numpy array of probabilities over actions [left,right,down,up].
    """
    # Actions: 0=left, 1=right, 2=down, 3=up
    r, c = state
    goal = (size - 1, size - 1)
    if state == goal:
        return None
    probs = np.zeros(4, dtype=float)
    # If on right border (can't go right), must go down 
    if c == size - 1 and r != size - 1:
        probs[2] = 1.0  # down
        return probs
    # If on bottom border (can't go down), must go right
    if r == size - 1 and c != size - 1:
        probs[1] = 1.0  # right
        return probs
    # Else choose right or down with 1/2 each
    probs[1] = 0.5  # right
    probs[2] = 0.5  # down
    return probs


def expert_policy_det(state: Tuple[int, int], size: int) -> Optional[np.ndarray]:
    # Actions: 0=left, 1=right, 2=down, 3=up
    r, c = state
    goal = (size - 1, size - 1)
    if state == goal:
        return None
    probs = np.zeros(4, dtype=float)
    # If on right border (can't go right), must go down 
    if c == size - 1 and r != size - 1:
        probs[2] = 1.0  # down
        return probs
    # If on bottom border (can't go down), must go right
    if r == size - 1 and c != size - 1:
        probs[1] = 1.0  # right
        return probs
    # Else go right (deterministically)
    probs[1] = 1.0  # right
    #probs[2] = 0.0  # down
    return probs



def sample_trajectory(env: GridEnv, policy, rng: np.random.Generator, max_steps: Optional[int] = None) -> Tuple[List[Tuple[int, int]], List[int]]:
    """
    Sample a single trajectory (states and actions) from the expert policy until the goal is reached.
    Returns lists: states (pre-action states) and actions taken at those states.
    """
    if max_steps is None:
        max_steps = 4 * env.size  # safe upper bound (actual needed is 2*size-2)

    states = []
    actions = []
    state = env.reset()
    for _ in range(max_steps):
        probs = policy(state, env.size)
        if probs is None:
            break
        action = rng.choice(len(probs), p=probs)
        states.append(state)
        actions.append(int(action))
        state, _, done = env.step(action)
        if done:
            states.append(state)
            break
    return states, actions


def generate_dataset(env, policy, n_trajectories: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate dataset by sampling n_trajectories independent rollouts from the expert.
    Returns X, y:
      - X is an array of shape (N, 2) with rows being (row, col) coordinates.
      - y is an array of shape (N,) with integer actions {0,1,2,3}.
    """
    rng = np.random.default_rng(seed)
    X_list = []
    X_next_list = []
    y_list = []
    for _ in range(n_trajectories):
        states, actions = sample_trajectory(env, policy, rng)
        X_list.extend(states[:-1])
        X_next_list.extend(states[1:])
        y_list.extend(actions)
    X_policy = np.array(X_list, dtype=int).reshape(-1, 2)
    X_next = np.array(X_next_list, dtype=int).reshape(-1, 2)
    X_idm = np.concatenate([X_policy, X_next], 1)
    y = np.array(y_list, dtype=int).reshape(-1)

    # shuffle dataset rows consistently
    perm = rng.permutation(X_policy.shape[0])
    X_policy = X_policy[perm]
    X_idm = X_idm[perm]
    y = y[perm]

    return X_policy, X_idm, y

class TorchMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=(100,), activation=nn.ReLU):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(activation())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            self.apply(self._init_weights)  # Xavier initialization
	
        # Feature scaling
        self.scaler = StandardScaler()
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                #m.bias.uniform_(-init_bound, init_bound)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

class TorchLogistic(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.scaler = StandardScaler()

    def forward(self, x):
        return self.linear(x)


def plot_learning_curves(data_plots, output_folder, model_name=None):
    import matplotlib.pyplot as plt

    # Plotting loss curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(data_plots['train_loss']['curve'], label='Train Loss')
    plt.plot(data_plots['test_loss']['curve'], label='Test Loss')
    plt.title(f'Loss Curves ({model_name})')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()

    # Plotting accuracy curves
    plt.subplot(1, 2, 2)
    plt.plot(data_plots['train_acc']['curve'], label='Train Accuracy')
    plt.plot(data_plots['test_acc']['curve'], label='Test Accuracy')
    plt.title(f'Accuracy Curves ({model_name})')
    plt.xlabel('Iterations')
    plt.ylabel('Accuracy')
    plt.legend()

    # Save the plots
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'learning_curves_{model_name}.png'))
    plt.show()


def plot_train_sample_heatmap(X_train, env_size, save_path=None, annotate=False):
            import matplotlib.pyplot as plt
            counts = np.zeros((env_size, env_size), dtype=int)
            # X_train rows are (row, col)
            for r, c in X_train:
                counts[int(r), int(c)] += 1

            fig, ax = plt.subplots(figsize=(6, 6))
            im = ax.imshow(counts, cmap="viridis", origin="upper")
            ax.set_title("Training samples per grid cell")
            ax.set_xlabel("col")
            ax.set_ylabel("row")
            ax.set_xticks(np.arange(env_size))
            ax.set_yticks(np.arange(env_size))
            plt.colorbar(im, ax=ax, label="count")

            if annotate:
                for i in range(env_size):
                    for j in range(env_size):
                        text = ax.text(j, i, counts[i, j], ha="center", va="center", color="w" if counts[i, j] > counts.max()/2 else "k", fontsize=8)

            plt.tight_layout()
            if save_path is not None:
                fig.savefig(save_path, dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learn maze policy with PyTorch.")
    parser.add_argument("--model", type=str, choices=["LOGISTIC", "MLP"], default="MLP", help="Model type: LOGISTIC or MLP")
    parser.add_argument("--max_iter", type=float, default=20000, help="max number of iterations. default is infinite.")
    parser.add_argument("--meta_random_state", type=int, default=9988338, help="Meta random seed")
    parser.add_argument("--env_size", type=int, default=20, help="Size of the env grid")
    parser.add_argument("--expert", type=str, default="stochastic", choices=["stochastic", "deterministic"], help="which expert")
    #parser.add_argument("--num_samples_test", type=int, default=10*100**2, help="Num samples total")
    parser.add_argument("--num_samples_total", type=int, default=1000)
    parser.add_argument("--num_samples_labeled", type=int, default=100)
    parser.add_argument("--num_seeds", type=int, default=1, help="Number of seeds")
    parser.add_argument("--output_folder", type=str, default="", help="Where outputs will be saved")

    args = parser.parse_args()
    args.output_folder = os.path.join(args.output_folder, f"{args.model}_{args.expert}_{args.env_size}env_{args.num_samples_total}n_{args.num_samples_labeled}l_{args.num_seeds}seeds")  # where to save the plots

    np.random.seed(args.meta_random_state)
    RANDOM_STATES = np.random.randint(0, high=1000000, size=args.num_seeds, dtype=int).tolist()

    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)

    env = GridEnv(args.env_size)

    if args.expert == "stochastic":
        expert_policy = expert_policy_stoch
    elif args.expert == "deterministic": 
        expert_policy = expert_policy_det
    else:
        raise NotImplementedError(f"--expert {args} is not implemented.")
    
    data_plots = {}
    last_plots = {}
    last_plots['policy'] = dict(train_loss=[], train_acc=[], avg_rew=[], avg_dist=[])
    last_plots['idm'] = dict(train_loss=[], train_acc=[])
    last_plots['idm_policy'] = dict(train_loss=[], train_acc=[], avg_rew=[], avg_dist=[])


    for RANDOM_STATE in RANDOM_STATES:
        np.random.seed(RANDOM_STATE)
        torch.manual_seed(RANDOM_STATE)

        seed_folder = f"{args.output_folder}/seed{RANDOM_STATE}"
        if not os.path.exists(seed_folder):
            os.makedirs(seed_folder)

        # Randomly sample data (seeded)
        num_samples = args.num_samples_total
        n_trajectories = int(num_samples / (2 * args.env_size - 2))
        X_policy, X_idm, y = generate_dataset(env=env, policy=expert_policy, n_trajectories=n_trajectories, seed=RANDOM_STATE)
        num_samples = X_policy.shape[0]

        # shuffle data
        perm = np.random.choice(range(num_samples), size=num_samples, replace=False)
        X_policy = X_policy[perm]
        X_idm = X_idm[perm]
        y = y[perm]

        X_policy_lab = X_policy[:args.num_samples_labeled]
        X_idm_lab = X_idm[:args.num_samples_labeled]
        y = y[:args.num_samples_labeled]  # throwing out bunch of labels

        plot_train_sample_heatmap(X_policy_lab, args.env_size, seed_folder)

        # Modeling
        if args.model == "LOGISTIC":
            policy_model = TorchLogistic(X_policy.shape[1], 4)
            idm_model = TorchLogistic(X_idm.shape[1], 4)
            idm_policy_model = TorchLogistic(X_policy.shape[1], 4)
        elif args.model == "MLP":
            model_args = dict(hidden_dims=(100, 100, 100, 100, 100))
            policy_model = TorchMLP(X_policy.shape[1], 4, **model_args)
            idm_model = TorchMLP(X_idm.shape[1], 4, **model_args)
            idm_policy_model = TorchMLP(X_policy.shape[1], 4, **model_args)

        else:
            raise ValueError("Unknown MODE: {}".format(args.model))

        X_policy = policy_model.scaler.fit_transform(X_policy)
        X_policy_lab = policy_model.scaler.transform(X_policy_lab)

        X_idm = idm_model.scaler.fit_transform(X_idm)
        X_idm_lab = idm_model.scaler.transform(X_idm_lab)

        idm_policy_model.scaler = policy_model.scaler

        print("BC...")
        policy_model, data_plots["policy"] = train_torch_model(policy_model, X_policy_lab, y, max_iter=args.max_iter, batch_size=512, env=env)
        
        print("IDM labeling...")
        print("1- Train IDM")
        idm_model, data_plots["idm"] = train_torch_model(idm_model, X_idm_lab, y, max_iter=args.max_iter, env=None)  # no env, since idm model can't be used for rollouts
        print("2- Label dataset")
        y_idm = torch_predict(idm_model, X_idm)
        print("3- Train IDM based policy")
        idm_policy_model, data_plots["idm_policy"] = train_torch_model(idm_policy_model, X_policy, y_idm, max_iter=args.max_iter, batch_size=512, env=env)

        # record last performance of the curve
        for key in last_plots["policy"].keys():
            last_plots["policy"][key].append(data_plots["policy"][key]["curve"][-1])
        for key in last_plots["idm"].keys():
            last_plots["idm"][key].append(data_plots['idm'][key]["curve"][-1])
        for key in last_plots["idm_policy"].keys():
            last_plots["idm_policy"][key].append(data_plots['idm_policy'][key]["curve"][-1])
        
        #plot_learning_curves(data_plots["policy"], seed_folder, model_name="policy")
        #plot_learning_curves(data_plots["idm"], seed_folder, model_name="idm")
    
        with open(f"{seed_folder}/data_plots.pkl", "wb") as f:
            pickle.dump(data_plots, f)
    
    # plot avg_reward
    avg_rew_barplot(last_plots, args)

    with open(f"{args.output_folder}/last_plots.pkl", "wb") as f:
        pickle.dump(last_plots, f)
    with open(f"{args.output_folder}/args.pkl", "wb") as f:
        pickle.dump(args, f)

    
