# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Trains a CoFrNet classifier on one of the UCI datasets in `datasets.DATASETS`.

    python train.py --dataset=magic                 # 'spectral' preset
    python train.py --dataset=magic --preset=logexp
    python train.py --dataset=magic --width=0       # linear term only: logistic regression

The data is split into stratified train, validation and test sets, and the features are
standardized with the training set's statistics. The weights from the epoch with the lowest
validation loss are kept, evaluated on the test set, and saved to out_dir/ckpt.pt.
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cofrnet import PRESETS, CoFrNet
from datasets import DATASETS, load


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--dataset', required=True, choices=sorted(DATASETS))
    p.add_argument('--preset', default='spectral', choices=sorted(PRESETS))
    p.add_argument('--width', type=int, default=5, help='number of continued fraction ladders')
    p.add_argument('--depth', type=int, default=5, help='depth of each ladder')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-2)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--val_frac', type=float, default=0.2)
    p.add_argument('--test_frac', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=0, help='for the split, the init and the batches')
    p.add_argument('--device', default='cpu')
    p.add_argument('--out_dir', default=None, help='default: out/<dataset>-<preset>-w<width>')
    return p.parse_args()


def split(X, y, val_frac, test_frac, seed):
    """Stratified train / validation / test split."""
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_frac, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_frac / (1 - test_frac), stratify=y_rest, random_state=seed)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


@torch.no_grad()
def evaluate(net, X, y):
    """Cross-entropy loss, accuracy and ROC AUC (one-vs-rest for more than 2 classes)."""
    net.eval()
    logits = net(X)
    prob = logits.softmax(-1).cpu().numpy()
    y_np = y.cpu().numpy()
    auc = (roc_auc_score(y_np, prob[:, 1]) if prob.shape[1] == 2
           else roc_auc_score(y_np, prob, multi_class='ovr'))
    return dict(loss=F.cross_entropy(logits, y).item(),
                acc=(logits.argmax(-1) == y).float().mean().item(), auc=float(auc))


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(
        os.path.dirname(__file__), 'out', f'{args.dataset}-{args.preset}-w{args.width}')
    torch.manual_seed(args.seed)

    X, y, feature_names, class_names = load(args.dataset)
    train, val, test = split(X, y, args.val_frac, args.test_frac, args.seed)
    scaler = StandardScaler().fit(train[0])

    def to_tensors(X, y):
        return (torch.tensor(scaler.transform(X), dtype=torch.float32, device=args.device),
                torch.tensor(y, device=args.device))
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = map(lambda s: to_tensors(*s),
                                                               (train, val, test))
    print(f"{args.dataset}: {len(X):,} rows, {X.shape[1]} features, classes {class_names}; "
          f"train/val/test {len(X_train):,}/{len(X_val):,}/{len(X_test):,}")

    net = CoFrNet.from_preset(args.preset, X.shape[1], len(class_names), args.width,
                              args.depth).to(args.device)
    print(net)
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}")
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best = dict(epoch=-1, val=dict(loss=float('inf')))
    t0 = time.time()
    for epoch in range(args.epochs):
        net.train()
        for idx in torch.randperm(len(X_train), device=args.device).split(args.batch_size):
            loss = F.cross_entropy(net(X_train[idx]), y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val_metrics = evaluate(net, X_val, y_val)
        if not np.isfinite(val_metrics['loss']):
            raise RuntimeError(f"validation loss is {val_metrics['loss']} at epoch {epoch}")
        if val_metrics['loss'] < best['val']['loss']:
            best = dict(epoch=epoch, val=val_metrics, state_dict=copy.deepcopy(net.state_dict()))
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}: train loss {loss.item():.4f}, val loss "
                  f"{val_metrics['loss']:.4f}, acc {val_metrics['acc']:.4f}, "
                  f"auc {val_metrics['auc']:.4f} ({time.time() - t0:.1f}s)")

    net.load_state_dict(best['state_dict'])
    test_metrics = evaluate(net, X_test, y_test)
    print(f"best epoch {best['epoch']}: val loss {best['val']['loss']:.4f}, "
          f"acc {best['val']['acc']:.4f}; test loss {test_metrics['loss']:.4f}, "
          f"acc {test_metrics['acc']:.4f}, auc {test_metrics['auc']:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    torch.save(dict(model_config=net.config(), model=best['state_dict'],
                    scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                    feature_names=feature_names, class_names=class_names, args=vars(args),
                    best_epoch=best['epoch'], val=best['val'], test=test_metrics),
               os.path.join(out_dir, 'ckpt.pt'))
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(dict(args=vars(args), best_epoch=best['epoch'], val=best['val'],
                       test=test_metrics), f, indent=2)


if __name__ == '__main__':
    main()
