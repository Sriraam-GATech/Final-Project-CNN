from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

def get_svhn_loaders(
    root="data/svhn",
    batch_size=64,
    img_size=64,
    val_frac=0.1,
    workers=4
):
    """
    Returns DataLoaders for SVHN dataset with train, validation, and test splits.

    Args:
        root (str): Directory to store/load SVHN data.
        batch_size (int): Batch size for DataLoaders.
        img_size (int): Size to resize images to (img_size x img_size).
        val_frac (float): Fraction of training data to use for validation.
        workers (int): Number of worker threads for DataLoader.

    Returns:
        train_loader, val_loader, test_loader: DataLoader objects for each split.
    """

    # Define transformations for training data (augmentation + normalization)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor()
    ])

    # Load full training set with transformations
    train_full = datasets.SVHN(
        root=root,
        split="train",
        download=True,
        transform=transform
    )

    # Load test set with only resizing and tensor conversion
    test = datasets.SVHN(
        root=root,
        split="test",
        download=True,
        transform=transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor()
        ])
    )

    # Split training set into train and validation subsets
    n = len(train_full)
    val_n = int(n * val_frac)
    train_n = n - val_n
    train, val = random_split(train_full, [train_n, val_n])

    # Create DataLoaders for each split
    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers
    )
    val_loader = DataLoader(
        val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers
    )
    test_loader = DataLoader(
        test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers
    )

    return train_loader, val_loader, test_loader
