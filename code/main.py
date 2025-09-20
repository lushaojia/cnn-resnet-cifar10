import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import v2
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
import numpy as np
import csv
import argparse
import random
from tqdm import tqdm

from models.convnet import ConvNet
from models.resnet32 import ResNet32


CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

NUM_EPOCHS = 100

def load_cifar10(transforms):
    train_dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transforms)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_dataset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transforms)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)

    return train_dataloader, test_dataloader

def visualize_cifar10(transforms):
    data = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transforms)
    class_images = {}

    for image, label in data:
        label = label
        if label not in class_images:
            class_images[label] = image
        if len(class_images) == 10:
            break

    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for idx, (label, img) in enumerate(class_images.items()):
        ax = axes[idx // 5, idx % 5]
        img = img.squeeze().permute(1, 2, 0).numpy()  # Convert tensor to numpy image
        ax.imshow(img)
        ax.set_title(CLASSES[label])
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("classes.png")

def get_cifar10_stats():
    cifar10_train = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]))
    imgs = [example[0] for example in cifar10_train]
    imgs = torch.stack(imgs, dim=0).numpy()
    mean_r = imgs[:,0,:,:].mean()
    mean_g = imgs[:,1,:,:].mean()
    mean_b = imgs[:,2,:,:].mean()

    std_r = imgs[:,0,:,:].std()
    std_g = imgs[:,1,:,:].std()
    std_b = imgs[:,2,:,:].std()
    return ((mean_r, mean_g, mean_b), (std_r, std_g, std_b))

def get_unaugmented_cifar10():
    # No augmentations, only normalization
    mean, std = get_cifar10_stats()
    mean_r, mean_g, mean_b = mean
    std_r, std_g, std_b = std

    transforms = v2.Compose([
        v2.ToImage(), 
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((mean_r, mean_g, mean_b), (std_r, std_g, std_b))
    ])
    train_dataloader, test_dataloader = load_cifar10(transforms)
    return train_dataloader, test_dataloader

def visualize_augmentation(transform_name, transform, num_examples):
    # Load raw images without transform
    dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True)
    fig, axes = plt.subplots(num_examples, 2, figsize=(6, 2 * num_examples))

    for i in range(num_examples):
        orig_img, _ = dataset[i]
        
        # Apply your transform
        augmented_img = transform(orig_img)

        # Convert to numpy for plotting
        orig_img_np = np.array(orig_img)
        augmented_img_np = augmented_img.permute(1, 2, 0).cpu().numpy()

        axes[i, 0].imshow(orig_img_np)
        axes[i, 0].set_title("Original")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(augmented_img_np)
        axes[i, 1].set_title("Augmented")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(f"{transform_name}.png")

def get_augmented_cifar10():
    mean, std = get_cifar10_stats()
    mean_r, mean_g, mean_b = mean
    std_r, std_g, std_b = std

    transforms = v2.Compose([
        v2.ToImage(), 
        v2.ToDtype(torch.float32, scale=True),
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.Normalize((mean_r, mean_g, mean_b), (std_r, std_g, std_b))
    ])
    train_dataloader, _ = load_cifar10(transforms)

    return train_dataloader


def train_unaugmented(model, train_dataloader, test_dataloader):
    # Setting up
    loss_function = nn.CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr = 0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=0)

    # Metrics
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []

    model = model.to("cuda")
    print("Starting training...")
    print(f"The model is on device: {next(model.parameters()).device}")
    for epoch in tqdm(range(NUM_EPOCHS)):
        print(f"Epoch {epoch + 1}")
        model.train()
        batch_train_loss = 0
        train_correct = 0
        for train_x, train_y in train_dataloader:
            train_x, train_y = train_x.to(device="cuda"), train_y.to(device="cuda")
            optimizer.zero_grad()
            predictions = model(train_x)
            train_loss = loss_function(predictions, train_y)
            train_loss.backward()

            optimizer.step()
            batch_train_loss += train_loss.detach().cpu().numpy()
            
            predicted_probs = torch.softmax(predictions, dim=1)
            predicted_classes = torch.argmax(predicted_probs, dim=1)
            train_correct += (predicted_classes == train_y).sum().item()
        
        print(f"Train loss: {batch_train_loss / len(train_dataloader)}")
        train_losses.append(batch_train_loss / len(train_dataloader))
        train_accuracy = train_correct / len(train_dataloader.dataset)
        print(f"Train accuracy: {train_accuracy}")
        train_accuracies.append(train_accuracy)

        if epoch % 2 == 0:
            model.eval()
            batch_test_loss = 0
            test_correct = 0
            with torch.no_grad():
                for test_x, test_y in test_dataloader:
                    test_x, test_y = test_x.to(device="cuda"), test_y.to(device="cuda")
                    predictions = model(test_x)
                    test_loss = loss_function(predictions, test_y)
                    batch_test_loss += test_loss.detach().cpu().numpy()

                    predicted_probs = torch.softmax(predictions, dim=1)
                    predicted_classes = torch.argmax(predicted_probs, dim=1)
                    test_correct += (predicted_classes == test_y).sum().item()

            print(f"Test loss: {batch_test_loss / len(test_dataloader)}")
            test_losses.append(batch_test_loss / len(test_dataloader))
            test_accuracy = test_correct / len(test_dataloader.dataset)
            print(f"Test accuracy: {test_accuracy}")
            test_accuracies.append(test_accuracy)

        scheduler.step()

    print("Finished training")
    return train_losses, train_accuracies, test_losses, test_accuracies

def train_augmented(model):
    # Setting up
    loss_function = nn.CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr = 0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=0)

    # Initialize test dataloader
    _, test_dataloader = get_unaugmented_cifar10()

    # Metrics
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []

    model = model.to("cuda")
    print("Starting training...")
    print(f"The model is on device: {next(model.parameters()).device}")
    for epoch in tqdm(range(NUM_EPOCHS)):
        print(f"Epoch {epoch + 1}")
        model.train()
        batch_train_loss = 0
        train_correct = 0

        # Initialize freshly augmented training samples every epoch
        train_dataloader = get_augmented_cifar10()

        for train_x, train_y in train_dataloader:
            train_x, train_y = train_x.to(device="cuda"), train_y.to(device="cuda")
            optimizer.zero_grad()
            predictions = model(train_x)
            train_loss = loss_function(predictions, train_y)
            train_loss.backward()

            optimizer.step()
            batch_train_loss += train_loss.detach().cpu().numpy()
            
            predicted_probs = torch.softmax(predictions, dim=1)
            predicted_classes = torch.argmax(predicted_probs, dim=1)
            train_correct += (predicted_classes == train_y).sum().item()
        
        print(f"Train loss: {batch_train_loss / len(train_dataloader)}")
        train_losses.append(batch_train_loss / len(train_dataloader))
        train_accuracy = train_correct / len(train_dataloader.dataset)
        print(f"Train accuracy: {train_accuracy}")
        train_accuracies.append(train_accuracy)

        if epoch % 2 == 0:
            model.eval()
            batch_test_loss = 0
            test_correct = 0
            with torch.no_grad():
                for test_x, test_y in test_dataloader:
                    test_x, test_y = test_x.to(device="cuda"), test_y.to(device="cuda")
                    predictions = model(test_x)
                    test_loss = loss_function(predictions, test_y)
                    batch_test_loss += test_loss.detach().cpu().numpy()

                    predicted_probs = torch.softmax(predictions, dim=1)
                    predicted_classes = torch.argmax(predicted_probs, dim=1)
                    test_correct += (predicted_classes == test_y).sum().item()

            print(f"Test loss: {batch_test_loss / len(test_dataloader)}")
            test_losses.append(batch_test_loss / len(test_dataloader))
            test_accuracy = test_correct / len(test_dataloader.dataset)
            print(f"Test accuracy: {test_accuracy}")
            test_accuracies.append(test_accuracy)

        scheduler.step()

    print("Finished training")
    return train_losses, train_accuracies, test_losses, test_accuracies

def write_results(model, train_losses, train_accuracies, test_losses, test_accuracies):
    with open(model + '.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train Loss', 'Train Accuracy', 'Test Loss', 'Test Accuracy'])

        for epoch in range(len(train_losses)):
            if epoch % 2 == 0:
                test_loss = test_losses[epoch // 2]
                test_acc = test_accuracies[epoch // 2]
            else:
                test_loss = ''
                test_acc = ''

            writer.writerow([
                epoch + 1,
                train_losses[epoch],
                train_accuracies[epoch],
                test_loss,
                test_acc
            ])

def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model_name', type=str, required=True,
                        help='Name of the model to train (e.g., ConvNet, ResNet)')
    
    parser.add_argument('--augmented', action='store_true',
                        help='Use data augmentation during training')
    
    args = parser.parse_args()
    return args

if __name__ == "__main__":    
    # crop = v2.Compose([
    #     v2.ToImage(), 
    #     v2.ToDtype(torch.float32, scale=True),
    #     v2.RandomCrop(32, padding=4),
    # ])
    # visualize_augmentation('crop', crop, 2)
    # flip = v2.Compose([
    #     v2.ToImage(), 
    #     v2.ToDtype(torch.float32, scale=True),
    #     v2.RandomHorizontalFlip(p=1),
    # ])
    # visualize_augmentation('flip', flip, 2)

    args = parse_args()
    
    if args.model_name == 'small_convnet':
        model = ConvNet(16)
    elif args.model_name == 'big_convnet':
        model = ConvNet(64)
    elif args.model_name == 'resnet32_a':
        model = ResNet32()

    if not args.augmented:
        train_dataloader, test_dataloader = get_unaugmented_cifar10()
        train_loss, train_acc, test_loss, test_acc = train_unaugmented(model, train_dataloader, test_dataloader)
        augmented = ''
    else:
        train_loss, train_acc, test_loss, test_acc = train_augmented(model)
        augmented = '_augmented'

    write_results(f"{args.model_name}" + augmented, train_loss, train_acc, test_loss, test_acc)