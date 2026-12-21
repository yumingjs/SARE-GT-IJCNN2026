"""Training script for SARE-GT on the corporate credit-rating task.

Usage::

    python train.py [--epochs 600] [--hidden_dim 256] [--lr 0.002] ...

See ``python train.py --help`` for the full list of arguments.
"""

import argparse
import math
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import trange

from model import SARE_GT
from dataset import CCRPeerNetworkDataset
from utils import (
    set_seed, setup_logger, WarmupCosineScheduler, compute_metrics,
)


def split_masks(data, seed):
    """Use the provided validation split or reserve part of the training pool."""
    train_mask = data.train_mask
    test_mask = data.test_mask
    val_mask = getattr(data, "val_mask", None)
    if val_mask is None:
        val_mask = torch.zeros_like(train_mask)
    membership = torch.stack((train_mask, val_mask, test_mask)).sum(dim=0)
    if not (membership == 1).all() or not train_mask.any() or not test_mask.any():
        raise ValueError("The splits must partition the graph with nonempty train and test sets.")

    if not val_mask.any():
        val_mask = torch.zeros_like(train_mask)
        train_indices = train_mask.nonzero(as_tuple=True)[0]
        try:
            _, val_indices = train_test_split(
                train_indices.cpu().numpy(), test_size=0.15, random_state=seed,
                stratify=data.y[train_mask].cpu().numpy(),
            )
        except ValueError as error:
            raise ValueError("Cannot reserve a stratified validation split. Provide val_x and val_y.") from error
        val_mask[torch.as_tensor(val_indices, device=val_mask.device)] = True
        train_mask = train_mask & ~val_mask
    return train_mask, val_mask, test_mask


def evaluate(logits, labels):
    return compute_metrics(
        labels.cpu().numpy(), logits.argmax(dim=1).cpu().numpy(),
        num_classes=logits.size(1),
    )


def train(model, data, args, logger):
    """End-to-end SARE-GT training with warmup + cosine schedule.

    Args:
        model: ``SARE_GT`` instance (already on device).
        data: PyG ``Data`` object (already on device).
        args: Parsed CLI arguments.
        logger: Python logger.

    Returns:
        dict: Test metrics from the checkpoint selected by validation QWK.
    """
    if args.epochs < 1 or args.eval_freq < 1:
        raise ValueError("epochs and eval_freq must be positive.")
    train_mask, val_mask, test_mask = split_masks(data, args.seed)
    logger.info(
        f"Split sizes | Train {train_mask.sum().item()} | "
        f"Validation {val_mask.sum().item()} | Test {test_mask.sum().item()}"
    )
    base_lr = min(args.lr * 0.8, 0.0015)
    warmup = args.warmup_epochs * 2

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, weight_decay=args.weight_decay)
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_epochs=warmup, total_epochs=args.epochs,
        base_lr=base_lr, min_lr=args.min_lr)

    logger.info(f"Optimizer: AdamW (lr={base_lr}, wd={args.weight_decay})")
    logger.info(f"Schedule: Warmup({warmup}) + Cosine({args.epochs})")

    best_val_qwk = -math.inf
    best_state = None
    best_epoch = 0

    for epoch in trange(args.epochs, desc="SARE-GT Training"):
        lr = scheduler.step(epoch)

        # -- train step --
        model.train()
        optimizer.zero_grad()
        logits, _ = model(data)
        loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # -- validation --
        if epoch % args.eval_freq == 0 or epoch == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                logits, _ = model(data)
                metrics = evaluate(logits[val_mask], data.y[val_mask])

            logger.info(
                f"Epoch {epoch+1}/{args.epochs} | LR {lr:.6f} | "
                f"Loss {loss.item():.5f} | "
                f"Val Acc {metrics['accuracy']:.4f} | "
                f"F1 {metrics['f1_macro']:.4f} | "
                f"QWK {metrics['qwk']:.4f}"
            )

            val_qwk = metrics["qwk"]
            if math.isfinite(val_qwk) and val_qwk > best_val_qwk:
                best_val_qwk = val_qwk
                best_state = {
                    key: value.detach().to(device="cpu", copy=True)
                    for key, value in model.state_dict().items()
                }
                best_epoch = epoch + 1

    if best_state is None:
        raise ValueError("Validation QWK was undefined at every checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    gate_output = getattr(args, "gate_output", None)
    with torch.no_grad():
        if gate_output:
            logits, _, gate_weights = model(data, return_gate_weights=True)
        else:
            logits, _ = model(data)
        test_logits = logits[test_mask]
        test_labels = data.y[test_mask]
        if test_labels.min().item() < 0 or test_labels.max().item() >= test_logits.size(1):
            raise ValueError("Test labels include a rating outside the development label range.")
        test_metrics = evaluate(test_logits, test_labels)
        if gate_output:
            log_prob = F.log_softmax(test_logits, dim=1)
            entropy = -(log_prob.exp() * log_prob).sum(dim=1)
            values = torch.column_stack((entropy, gate_weights[test_mask])).cpu().numpy()
            np.savetxt(gate_output, values, delimiter=",", comments="",
                       header="predictive_entropy_nats,local_gate,global_gate")
            logger.info(f"Test ExpertGate weights saved to {gate_output}")

    logger.info(f"Selected epoch {best_epoch} by validation QWK {best_val_qwk:.6f}")
    logger.info("Test metrics at the selected checkpoint:")
    for name, value in test_metrics.items():
        logger.info(f"  {name}: {value:.6f}")
    return test_metrics


def main():
    parser = argparse.ArgumentParser(
        description="SARE-GT training for corporate credit rating")
    parser.add_argument("--data_root", type=str, default="./CCRDataset",
                        help="Root directory of the dataset")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight_decay", type=float, default=5e-5)
    parser.add_argument("--warmup_epochs", type=int, default=100)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k_neighbors", type=int, default=15)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=3,
                        help="Number of GAT layers in Local Expert")
    parser.add_argument("--transformer_layers", type=int, default=2,
                        help="Number of Graph Transformer layers")
    parser.add_argument("--pe_dim", type=int, default=16,
                        help="Laplacian positional encoding dimension")
    parser.add_argument("--eval_freq", type=int, default=10)
    parser.add_argument("--save_path", type=str,
                        default="sare_gt_model.pth")
    parser.add_argument("--gate_output", type=str,
                        help="Optional CSV of test predictive entropy and local/global gate weights")
    args = parser.parse_args()

    set_seed(args.seed)
    logger, _ = setup_logger("sare_gt")

    logger.info("SARE-GT: Structure-Aware Robust Enhancement Graph Transformer")
    logger.info(f"Configuration: {vars(args)}")

    # Load dataset
    dataset = CCRPeerNetworkDataset(
        root=args.data_root,
        k_neighbors=args.k_neighbors,
        use_pe=True,
        pe_dim=args.pe_dim,
        use_topo=True,
        topo_features=["degree", "pagerank", "hub_score"],
    )
    data = dataset[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    topo_dim = getattr(data, "topo_dim", 0)
    num_classes = int(data.y[~data.test_mask].max().item()) + 1

    logger.info(f"Nodes: {data.x.size(0)} | Edges: {data.edge_index.size(1)} | "
                f"Features: {data.x.size(1)} | Classes: {num_classes}")

    # Build model
    model = SARE_GT(
        input_dim=data.x.size(1),
        hidden_dim=args.hidden_dim,
        output_dim=num_classes,
        num_layers=args.num_layers,
        topo_dim=topo_dim,
        pe_dim=args.pe_dim,
        transformer_layers=args.transformer_layers,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {n_params:,}")

    # Train
    train(model, data, args, logger)

    # Save
    torch.save(model.state_dict(), args.save_path)
    logger.info(f"Model saved to {args.save_path}")


if __name__ == "__main__":
    main()
