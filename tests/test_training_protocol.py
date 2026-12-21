import csv
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from model import SARE_GT
from train import split_masks, train


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.evaluation_weights = []

    def forward(self, data, *, return_gate_weights=False):
        if not self.training:
            self.evaluation_weights.append(self.weight.item())
        scores = self.weight.expand(data.y.shape[0])
        logits = torch.stack((scores, -scores), dim=1)
        if return_gate_weights:
            return logits, logits, logits.softmax(dim=1)
        return logits, logits


class TrainingProtocolTest(unittest.TestCase):
    def test_legacy_validation_split_preserves_test_rows(self):
        data = SimpleNamespace(
            y=torch.tensor([0, 1] * 12),
            train_mask=torch.arange(24) < 20,
            val_mask=torch.zeros(24, dtype=torch.bool),
            test_mask=torch.arange(24) >= 20,
        )
        train_mask, val_mask, test_mask = split_masks(data, seed=42)
        self.assertTrue(torch.equal(test_mask, data.test_mask))
        self.assertTrue(torch.equal(train_mask | val_mask, data.train_mask))
        self.assertFalse((val_mask & train_mask).any())
        self.assertFalse(data.val_mask.any())
        self.assertTrue(torch.equal(split_masks(data, seed=42)[1], val_mask))

    def test_validation_selects_and_restores_checkpoint_before_test(self):
        data = SimpleNamespace(
            y=torch.tensor([0, 1, 0, 1, 1, 0]),
            train_mask=torch.tensor([True, True, False, False, False, False]),
            val_mask=torch.tensor([False, False, True, True, False, False]),
            test_mask=torch.tensor([False, False, False, False, True, True]),
        )
        model = RecordingModel()
        evaluated_labels = []
        validation_then_test_qwk = iter((0.8, 0.2, 0.3, 0.4))

        def record_metrics(labels, predictions, num_classes):
            evaluated_labels.append(labels.tolist())
            return {"accuracy": 0.5, "f1_macro": 0.5, "qwk": next(validation_then_test_qwk)}

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "gates.csv"
            args = SimpleNamespace(
                lr=0.002, warmup_epochs=0, weight_decay=0.0, epochs=3,
                min_lr=1e-6, eval_freq=1, seed=42, gate_output=output,
            )
            with patch("train.compute_metrics", side_effect=record_metrics):
                metrics = train(model, data, args, logging.getLogger(__name__))
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(evaluated_labels, [[0, 1], [0, 1], [0, 1], [1, 0]])
        self.assertNotEqual(model.evaluation_weights[0], model.evaluation_weights[2])
        self.assertEqual(model.evaluation_weights[0], model.evaluation_weights[3])
        self.assertEqual(model.weight.item(), model.evaluation_weights[0])
        self.assertEqual(metrics["qwk"], 0.4)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(float(row["predictive_entropy_nats"]), 0)
            self.assertAlmostEqual(float(row["local_gate"]) + float(row["global_gate"]), 1)

    def test_both_local_attention_branches_use_edge_attributes(self):
        model = SARE_GT(input_dim=4, hidden_dim=4, num_heads=2, num_layers=1)
        x = torch.tensor([[0.0] * 4, [1.0] * 4, [0.5] * 4])
        edges = torch.tensor([[0, 1], [2, 2]])

        with torch.no_grad():
            for branch in (model.local_trust_gats[0], model.local_disc_gats[0]):
                branch.eval()
                branch.lin.weight.fill_(1)
                branch.att_src.zero_()
                branch.att_dst.zero_()
                branch.lin_edge.weight.fill_(1)
                branch.att_edge.fill_(1)
                first = branch(x, edges, edge_attr=torch.tensor([0.0, 1.0]))
                second = branch(x, edges, edge_attr=torch.tensor([1.0, 0.0]))
                self.assertFalse(torch.allclose(first[2], second[2]))
