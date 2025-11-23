import argparse
import os
import torch
import torch.nn as nn
from torch.optim import SGD
from src.dataset import get_svhn_loaders
from src.models.custom_cnn import CustomCNN
from tqdm import tqdm

def train(args):
    # Select device (GPU if available, else CPU)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Get SVHN data loaders for train, validation, and test sets
    train_loader, val_loader, test_loader = get_svhn_loaders(
        batch_size=args.batch, img_size=args.img_size
    )

    # Initialize model, loss function, optimizer, and learning rate scheduler
    model = CustomCNN(num_classes=11, in_channels=3).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1)

    best_val = 0.0
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Training loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        # Iterate over training batches
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch}"):
            X = X.to(device)
            y = (y % 10).to(device)  # Ensure labels are in [0, 10]
            opt.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            opt.step()

            train_loss += loss.item() * X.size(0)
            preds = out.argmax(dim=1)
            train_correct += (preds == y).sum().item()
            train_total += X.size(0)

        scheduler.step()

        # Validation loop
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        model.eval()
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                y = (y % 10).to(device)
                out = model(X)
                loss = criterion(out, y)
                val_loss += loss.item() * X.size(0)
                preds = out.argmax(dim=1)
                val_correct += (preds == y).sum().item()
                val_total += X.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        print(f"Epoch {epoch}: train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        # Save best model based on validation accuracy
        if val_acc > best_val:
            best_val = val_acc
            path = os.path.join(args.checkpoint_dir, "custom_cnn.pth")
            torch.save(model.state_dict(), path)
            print(f"Saved best model to {path}")

    # Final test evaluation
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            y = (y % 10).to(device)
            out = model(X)
            preds = out.argmax(dim=1)
            test_correct += (preds == y).sum().item()
            test_total += X.size(0)
    print("Test acc:", test_correct / test_total)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--img_size", type=int, default=64, help="Input image size")
    parser.add_argument("--device", default=None, help="Device to use (cuda or cpu)")
    parser.add_argument("--checkpoint_dir", default="checkpoints", help="Directory to save checkpoints")
    args = parser.parse_args()
    train(args)
