from __future__ import division
from __future__ import print_function

import argparse
import numpy as np

import torch
import torch.nn.functional as F
import torch.optim as optim

from pygcn.utils import load_data, accuracy
from pygcn.models import GCN, MLP

# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--fastmode', action='store_true', default=False,
                    help='Validate during training pass.')
parser.add_argument('--epochs', type=int, default=200,
                    help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.01,
                    help='Initial learning rate.')
parser.add_argument('--weight_decay', type=float, default=5e-4,
                    help='Weight decay (L2 loss on parameters).')
parser.add_argument('--hidden', type=int, default=16,
                    help='Number of hidden units.')
parser.add_argument('--dropout', type=float, default=0.5,
                    help='Dropout rate (1 - keep probability).')
# Ablation & Dose-Response Sweep Arguments
parser.add_argument('--model', type=str, default='gcn', choices=['gcn', 'mlp'],
                    help='Model architecture: gcn or mlp.')
parser.add_argument('--rewire_probs', nargs='+', type=float,
                    default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    help='List of rewiring probabilities for dose-response sweep.')
parser.add_argument('--rewire_method', type=str, default='maslov_sneppen',
                    choices=['maslov_sneppen', 'uniform'],
                    help='Edge rewiring method: degree-preserving maslov_sneppen or uniform.')
parser.add_argument('--seeds', type=int, default=5,
                    help='Number of random seeds per rewiring probability.')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()


def train_and_test_seed(seed, rewiring_prob):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.cuda:
        torch.cuda.manual_seed(seed)

    # Load data with rewiring applied prior to self-loops & symmetric normalization
    adj, features, labels, idx_train, idx_val, idx_test = load_data(
        rewiring_prob=rewiring_prob,
        rewire_method=args.rewire_method
    )

    ModelClass = GCN if args.model == 'gcn' else MLP
    model = ModelClass(nfeat=features.shape[1],
                       nhid=args.hidden,
                       nclass=labels.max().item() + 1,
                       dropout=args.dropout)

    optimizer = optim.Adam(model.parameters(),
                           lr=args.lr, weight_decay=args.weight_decay)

    if args.cuda:
        model.cuda()
        features = features.cuda()
        adj = adj.cuda()
        labels = labels.cuda()
        idx_train = idx_train.cuda()
        idx_val = idx_val.cuda()
        idx_test = idx_test.cuda()

    def train():
        model.train()
        optimizer.zero_grad()
        output = model(features, adj)
        loss_train = F.nll_loss(output[idx_train], labels[idx_train])
        loss_train.backward()
        optimizer.step()

    def test():
        model.eval()
        output = model(features, adj)
        acc_test = accuracy(output[idx_test], labels[idx_test])
        return acc_test.item()

    for _ in range(args.epochs):
        train()

    test_acc = test()
    print(f"  Seed {seed:02d} | p={rewiring_prob:.2f} | Test Acc: {test_acc:.4f}")
    return test_acc


if __name__ == "__main__":
    base_seed = 42
    sweep_probs = [0.0] if args.model == 'mlp' else args.rewire_probs
    results = []

    print(f"\n=== Running {args.model.upper()} Dose-Response Sweep ({args.rewire_method}) ===")
    for p in sweep_probs:
        print(f"\n--- Rewiring Probability p = {p:.2f} ---")
        seed_accs = []
        for i in range(args.seeds):
            acc = train_and_test_seed(base_seed + i, rewiring_prob=p)
            seed_accs.append(acc)

        mean_acc = float(np.mean(seed_accs))
        std_acc = float(np.std(seed_accs))
        results.append((p, mean_acc, std_acc))

    print("\n=======================================================")
    print(f"Summary ({args.model.upper()} | {args.rewire_method} | {args.seeds} seeds)")
    print("=======================================================")
    print(f"{'Rewire Prob (p)':<18} | {'Mean Test Acc':<15} | {'Std Dev':<10}")
    print("-" * 50)
    for p, mean_acc, std_acc in results:
        print(f"{p:<18.2f} | {mean_acc:<15.4f} | {std_acc:<10.4f}")
