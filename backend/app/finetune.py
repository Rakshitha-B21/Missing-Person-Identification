"""Fine-tune a separate ResNet50 projection, then run fresh pilot and pair checks."""
import argparse
import random
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from resnet15.dataset import QMULSurvFaceDataset
from resnet15.model import ResNet50
from resnet15.test_checkpoint import load_checkpoint, validate_checkpoint_architecture, validate_identity_mapping
from .calibration import ROOT, digest

SOURCE = ROOT / "checkpoints/resnet50_epoch67.pth"
OUTPUT = ROOT / "checkpoints/resnet50_metric.pth"


def metric_loss(z, labels):
    # Each batch contains pairs of distinct images for at least two identities.
    same = labels[:, None] == labels[None, :]
    different = ~same
    same.fill_diagonal_(False)
    if not same.any(dim=1).all() or not different.any(dim=1).all():
        raise ValueError("Each anchor needs a positive and a negative")
    sims = z @ z.T
    hardest_positive = sims.masked_fill(~same, torch.inf).amin(1)
    hardest_negative = sims.masked_fill(~different, -torch.inf).amax(1)
    return F.relu(.2 + hardest_negative - hardest_positive).mean()


def contrastive_loss(z, labels):
    # Paired batches: each image has one positive, all other identities are negatives.
    scores = z @ z.T / .07
    diagonal = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positives = (labels[:, None] == labels[None, :]) & ~diagonal
    if len(z) < 4 or not (positives.sum(1) == 1).all():
        raise ValueError("Expected two distinct images per identity and at least two identities")
    return F.cross_entropy(scores.masked_fill(diagonal, -torch.inf), positives.long().argmax(1))


def fit(model, data, mapping, device, epochs, contrastive=False):
    rng = random.Random(67)
    by_index = {index: mapping[name] for name, index in data.class_to_idx.items() if name in mapping}
    groups = defaultdict(list)
    for index, (_, label) in enumerate(data.samples):
        if label in by_index:
            groups[by_index[label]].append(index)
    available = [key for key, rows in groups.items() if len(rows) >= 2]
    if len(available) < 2:
        raise ValueError("Need two checkpoint identities with two distinct training photos each.")
    indices, offsets = [], {}
    for key in available:
        rows = rng.sample(groups[key], min(4, len(groups[key])))
        offsets[key] = list(range(len(indices), len(indices) + len(rows)))
        indices.extend(rows)
    model.to(device).eval()
    model.backbone.requires_grad_(False)
    print(f"Frozen backbone on {device}: {len(indices)} images, {len(available)} identities", flush=True)
    features = []
    with torch.no_grad():
        for n, (images, _) in enumerate(DataLoader(Subset(data, indices), batch_size=8)):
            features.append(model.backbone(images.to(device)).cpu())
            if n % 25 == 0:
                print(f"Encoded {min(8*(n+1), len(indices))}/{len(indices)}", flush=True)
    bank = torch.cat(features)
    del features
    # Keep the epoch-67 BN running statistics fixed for small balanced batches.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.00005)
    width = 128 if contrastive else 32
    for epoch in range(epochs):
        rng.shuffle(available)
        losses = []
        for start in range(0, len(available), width):
            keys = available[start:start+width]
            if len(keys) == 1:
                keys.append(available[0])
            rows = [i for key in keys for i in rng.sample(offsets[key], 2)]
            labels = torch.tensor(keys, device=device).repeat_interleave(2)
            optimizer.zero_grad(set_to_none=True)
            z = F.normalize(model.embedding_bn(model.embedding(bank[rows].to(device))), dim=1)
            loss = contrastive_loss(z, labels) if contrastive else metric_loss(z, labels) + .2 * F.cross_entropy(model.classifier(z), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch+1}/{epochs}, mean training loss {sum(losses)/len(losses):.5f}", flush=True)
    return model.cpu()


def train(contrastive=False):
    output = SOURCE.with_name("resnet50_contrastive.pth") if contrastive else OUTPUT
    epochs = 10 if contrastive else 3
    if output.exists():
        raise SystemExit("Candidate already exists. Use --verify-only to check it without retraining.")
    torch.manual_seed(67)
    fingerprint = digest(SOURCE)
    state = load_checkpoint(SOURCE)
    validate_checkpoint_architecture(state)
    if state.get("epoch") != 67:
        raise ValueError("Expected epoch 67")
    mapping = dict(validate_identity_mapping(state["identity_to_label"]))
    model = ResNet50(len(mapping), pretrained=False)
    model.load_state_dict(state["model_state_dict"])
    del state
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit(model, QMULSurvFaceDataset(), mapping, device, epochs, contrastive)
    if digest(SOURCE) != fingerprint:
        raise RuntimeError("Source changed during training")
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        torch.save(dict(architecture="resnet50", epoch=67 + epochs, source_sha256=fingerprint,
                        identity_to_label=mapping, model_state_dict=model.state_dict()), pending)
        # Create only if absent, so concurrent runs cannot replace an existing model.
        import shutil
        with pending.open("rb") as src, output.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Saved candidate {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--contrastive", action="store_true", help="Train a separate paired contrastive projection")
    args = parser.parse_args()
    if not args.verify_only:
        train(args.contrastive)
    from .verify_epoch67 import main
    main(candidate=True, contrastive=args.contrastive)
