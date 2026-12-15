"""Train an independent ResNet-18 classifier on folders of cropped vehicle images."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("vehicle-10"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("runs/vehicle10_resnet18.pth"))
    args = parser.parse_args()
    if not args.data.is_dir() or args.epochs < 1:
        parser.error("Provide an ImageFolder directory and a positive epoch count.")

    import torch
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, models

    torch.manual_seed(42)
    weights = models.ResNet18_Weights.DEFAULT
    dataset = datasets.ImageFolder(args.data, transform=weights.transforms())
    train_size = int(len(dataset) * 0.8)
    if len(dataset.classes) < 2 or train_size < 2:
        parser.error("Need at least two classes and two training images.")
    train, val = random_split(dataset, [train_size, len(dataset) - train_size])
    train_loader = DataLoader(train, batch_size=32, shuffle=True)
    val_loader = DataLoader(val, batch_size=32)
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, len(dataset.classes))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    best = -1
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        correct = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                predicted = model(images.to(device)).argmax(1).cpu()
                correct += (predicted == labels).sum().item()
        print(f"Epoch {epoch + 1} · validation accuracy {correct / len(val):.2%}")
        if correct > best:
            best = correct
            torch.save(model.state_dict(), args.output)
            args.output.with_suffix(".classes.txt").write_text("\n".join(dataset.classes), encoding="utf-8")


if __name__ == "__main__":
    main()
