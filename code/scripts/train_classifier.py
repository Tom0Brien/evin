"""Train the cooker ON/OFF/UNKNOWN classifier (run on a PC/laptop, not the Pi).

    pip install torch torchvision onnx
    python train_classifier.py --data data/cooker --epochs 15
    scp models/cooker_state.onnx pi@evin.local:~/evin/code/models/

Transfer learning from ImageNet MobileNetV3-Small (1.5 M params, ~20 ms/frame on a Pi 4 via
OpenCV DNN). Heavy augmentation because a home kitchen's lighting changes all day.
Exports ONNX + prints a confusion matrix on the held-out split - aim for zero OFF->ON errors,
because that's the mistake that makes the robot miss a false off.
"""
import argparse, os, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

LABELS = ["off", "on", "unknown"]     # order must match config.json classifier.labels

def recalibrate_bn(net, loader, batches=20):
    """MobileNetV3 uses BatchNorm momentum 0.01, so on small datasets its running statistics lag far
    behind the weights and eval-mode predictions collapse. Re-estimate them with a cumulative average."""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    net.train()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= batches: break
            net(x)
    for m, mo in zip(bns, saved):
        m.momentum = mo
    net.eval()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="models/cooker_state.onnx"); ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0)
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(a.size, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
        transforms.RandomRotation(6),
        transforms.ColorJitter(0.45, 0.45, 0.35, 0.04),
        transforms.RandomApply([transforms.GaussianBlur(5)], p=0.3),
        transforms.ToTensor(), norm])
    val_tf = transforms.Compose([transforms.Resize((a.size, a.size)), transforms.ToTensor(), norm])
    full = datasets.ImageFolder(a.data)
    assert full.classes == [c for c in LABELS if c in full.classes], f"folders must be named {LABELS}"
    idx = list(range(len(full))); random.shuffle(idx)
    nval = max(1, len(idx) // 5)
    tr = Subset(datasets.ImageFolder(a.data, train_tf), idx[nval:])
    va = Subset(datasets.ImageFolder(a.data, val_tf), idx[:nval])
    counts = np.bincount([full.targets[i] for i in idx[nval:]], minlength=len(full.classes))
    w = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.float32); w = w / w.sum() * len(w)
    print("classes", full.classes, "train counts", counts.tolist(), "val", nval)

    weights = None if a.no_pretrained else models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    net = models.mobilenet_v3_small(weights=weights)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, len(full.classes))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    dl_tr = DataLoader(tr, 32, shuffle=True, num_workers=2)
    dl_va = DataLoader(va, 64, num_workers=2)
    dl_bn = DataLoader(Subset(datasets.ImageFolder(a.data, val_tf), idx[nval:]), 32, shuffle=True, num_workers=2)
    best = -1
    for ep in range(a.epochs):
        net.train()
        for x, y in dl_tr:
            opt.zero_grad(); loss = lossf(net(x), y); loss.backward(); opt.step()
        sched.step()
        recalibrate_bn(net, dl_bn)
        cm = np.zeros((len(full.classes),) * 2, int)
        with torch.no_grad():
            for x, y in dl_va:
                for t, p in zip(y, net(x).argmax(1)):
                    cm[t, p] += 1
        acc = np.trace(cm) / cm.sum()
        print(f"epoch {ep+1}/{a.epochs} loss {loss.item():.3f} val acc {acc:.3f}")
        if acc >= best:
            best = acc; best_cm = cm; torch.save(net.state_dict(), "best.pt")
    net.load_state_dict(torch.load("best.pt")); net.eval()
    print("confusion matrix (rows = truth, cols = predicted):", full.classes); print(best_cm)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.onnx.export(net, torch.zeros(1, 3, a.size, a.size), a.out, input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    print("exported", a.out, f"(best val acc {best:.3f})")

if __name__ == "__main__":
    main()
