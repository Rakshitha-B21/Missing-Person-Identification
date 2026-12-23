import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from backend.app import finetune as ft
from backend.app.automatic import profile_file


class FineTuneTests(unittest.TestCase):
    def test_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for person in range(2):
                directory = root / str(person)
                directory.mkdir()
                for i in range(2):
                    Image.new("RGB", (112, 112), (100 * person, i * 80, 50)).save(directory / f"{i}.jpg")
            dataset = ft.QMULSurvFaceDataset(root)
            model = ft.ResNet50(2, pretrained=False)
            source = root / "resnet50_epoch67.pth"
            output = root / "resnet50_metric.pth"
            torch.save(dict(architecture="resnet50", epoch=67, identity_to_label=dataset.class_to_idx,
                            model_state_dict=model.state_dict()), source)
            sha = ft.digest(source)
            with patch.object(ft, "SOURCE", source), patch.object(ft, "OUTPUT", output), patch.object(
                    ft, "QMULSurvFaceDataset", return_value=dataset):
                ft.train()
                old_hash = ft.digest(output)
                ft.train(contrastive=True)
                self.assertEqual(old_hash, ft.digest(output))
                new = root / "resnet50_contrastive.pth"
                self.assertEqual(ft.load_checkpoint(new)["epoch"], 77)
                self.assertNotEqual(profile_file(root, output), profile_file(root, new))
                with self.assertRaises(SystemExit):
                    ft.train()
            self.assertEqual(sha, ft.digest(source))
            state = ft.load_checkpoint(output)
            self.assertEqual(state["source_sha256"], sha)
            weights = state["model_state_dict"]
            self.assertTrue(torch.equal(weights["backbone.conv1.weight"], model.backbone.conv1.weight))
            self.assertFalse(torch.equal(weights["embedding.weight"], model.embedding.weight))
            self.assertNotEqual(profile_file(root, source), profile_file(root, output))

    def test_invalid_batch(self):
        with self.assertRaises(ValueError):
            ft.metric_loss(torch.eye(2), torch.tensor([0, 1]))
