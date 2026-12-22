import torch
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader, Subset


class CrackDataset:

    def __init__(
        self,
        data_dir="data",
        batch_size=16,
        train_ratio=0.8,
        val_ratio=0.1,
    ):

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        # -------------------------------------------------
        # Training Transform
        # -------------------------------------------------
        self.train_transform = transforms.Compose([
            transforms.Resize((224, 224)),

            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # -------------------------------------------------
        # Validation / Test Transform
        # -------------------------------------------------
        self.test_transform = transforms.Compose([
            transforms.Resize((224, 224)),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.225],
                std=[0.229, 0.224, 0.225]
            )
        ])

    # -------------------------------------------------
    # Create Dataset With Transform
    # -------------------------------------------------

    def _create_dataset(self, transform):

        return datasets.ImageFolder(
            root=self.data_dir,
            transform=transform
        )

    # -------------------------------------------------
    # Data Loaders
    # -------------------------------------------------

    def get_loaders(self):

        # -------------------------------------------------
        # First create a temporary dataset only to obtain
        # the class names and indices.
        # -------------------------------------------------

        base_dataset = datasets.ImageFolder(
            root=self.data_dir
        )

        classes = base_dataset.classes

        print(f"\nClass Mapping : {base_dataset.class_to_idx}")

        # -------------------------------------------------
        # Calculate split sizes
        # -------------------------------------------------

        total_size = len(base_dataset)

        train_size = int(total_size * self.train_ratio)
        val_size = int(total_size * self.val_ratio)
        test_size = total_size - train_size - val_size

        # -------------------------------------------------
        # Reproducible split
        # -------------------------------------------------

        generator = torch.Generator().manual_seed(42)

        indices = torch.randperm(
            total_size,
            generator=generator
        ).tolist()

        train_indices = indices[:train_size]

        val_indices = indices[
            train_size:
            train_size + val_size
        ]

        test_indices = indices[
            train_size + val_size:
        ]

        # -------------------------------------------------
        # Create separate datasets
        # -------------------------------------------------

        train_dataset_full = self._create_dataset(
            self.train_transform
        )

        val_dataset_full = self._create_dataset(
            self.test_transform
        )

        test_dataset_full = self._create_dataset(
            self.test_transform
        )

        # -------------------------------------------------
        # Create subsets
        # -------------------------------------------------

        train_dataset = Subset(
            train_dataset_full,
            train_indices
        )

        val_dataset = Subset(
            val_dataset_full,
            val_indices
        )

        test_dataset = Subset(
            test_dataset_full,
            test_indices
        )

        # -------------------------------------------------
        # DataLoaders
        # -------------------------------------------------

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )

        print(f"\nClasses : {classes}")
        print(f"Training Images   : {len(train_dataset)}")
        print(f"Validation Images : {len(val_dataset)}")
        print(f"Testing Images    : {len(test_dataset)}")

        return (
            train_loader,
            val_loader,
            test_loader,
            classes
        )