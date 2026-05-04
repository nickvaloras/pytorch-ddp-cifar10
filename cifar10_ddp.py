import argparse
import time
 
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
 
# --------------------------------------
# Command line arguments
# --------------------------------------
 
parser = argparse.ArgumentParser(
    description="CIFAR-10 example",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--batch-size",
    type=int,
    default=32,
    help="Batch size for training",
)
parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="Number of epochs for training",
)
parser.add_argument(
    "--lr",
    type=float,
    default=0.001,
    help="Learning rate (single GPU)",
)
parser.add_argument(
    "--target-accuracy",
    type=float,
    default=0.85,
    help="Target accuracy for early stopping",
)
parser.add_argument(
    "--patience",
    type=int,
    default=2,
    help="Number of epochs that meet the target accuracy for early stopping",
)
parser.add_argument(
    "--model",
    type=str,
    default="WideResNet",
    choices=["SimpleConvNet", "WideResNet"],
    help="Model architecture to use",
)
parser.add_argument(
    "--num-nodes",
    type=int,
    default=1,
    help="Number of compute nodes",
)
parser.add_argument(
    "--node-id",
    type=int,
    default=0,
    help="Node ID (0-indexed)",
)
parser.add_argument(
    "--num-gpus",
    type=int,
    default=1,
    help="Number of GPUs per node",
)
 
args = parser.parse_args()
 
# --------------------------------------
# Model: SimpleConvNet
# --------------------------------------
 
 
class SimpleConvNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, num_classes)
 
    def forward(self, x):
        z = self.conv1(x)
        z = F.relu(z)
        z = self.conv2(z)
        z = F.relu(z)
        z = F.max_pool2d(z, 2)
        z = torch.flatten(z, 1)
        z = self.fc1(z)
        z = F.relu(z)
        y = self.fc2(z)
        return y
 
 
# --------------------------------------
# Model: WideResNet
# --------------------------------------
 
 
# Standard convolution block followed by batch normalization
class cbrblock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(cbrblock, self).__init__()
        self.cbr = nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                stride=(1, 1),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
        )
 
    def forward(self, x):
        out = self.cbr(x)
        return out
 
 
# Basic residual block
class conv_block(nn.Module):
    def __init__(self, input_channels, output_channels, scale_input):
        super(conv_block, self).__init__()
        self.scale_input = scale_input
        if self.scale_input:
            self.scale = nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=1,
                stride=(1, 1),
                padding="same",
            )
        self.layer1 = cbrblock(input_channels, output_channels)
        self.dropout = nn.Dropout(p=0.01)
        self.layer2 = cbrblock(output_channels, output_channels)
 
    def forward(self, x):
        residual = x
        out = self.layer1(x)
        out = self.dropout(out)
        out = self.layer2(out)
        if self.scale_input:
            residual = self.scale(residual)
        out = out + residual
 
        return out
 
 
# Overall network
class WideResNet(nn.Module):
    def __init__(self, num_classes):
        super(WideResNet, self).__init__()
        nChannels = [3, 16, 160, 320, 640]
 
        self.input_block = cbrblock(nChannels[0], nChannels[1])
 
        # Module with alternating components employing input scaling
        self.block1 = conv_block(nChannels[1], nChannels[2], True)
        self.block2 = conv_block(nChannels[2], nChannels[2], False)
        self.pool1 = nn.MaxPool2d(2)
        self.block3 = conv_block(nChannels[2], nChannels[3], True)
        self.block4 = conv_block(nChannels[3], nChannels[3], False)
        self.pool2 = nn.MaxPool2d(2)
        self.block5 = conv_block(nChannels[3], nChannels[4], True)
        self.block6 = conv_block(nChannels[4], nChannels[4], False)
 
        # Global average pooling
        self.pool = nn.AvgPool2d(7)
 
        # Feature flattening followed by linear layer
        self.flat = nn.Flatten()
        self.fc = nn.Linear(nChannels[4], num_classes)
 
    def forward(self, x):
        z = self.input_block(x)
        z = self.block1(z)
        z = self.block2(z)
        z = self.pool1(z)
        z = self.block3(z)
        z = self.block4(z)
        z = self.pool2(z)
        z = self.block5(z)
        z = self.block6(z)
        z = self.pool(z)
        z = self.flat(z)
        y = self.fc(z)
        return y
 
 
# --------------------------------------
# Training loop
# --------------------------------------
 
 
def train(model, optimizer, train_loader, loss_fn, device):
    total_labels = 0
    correct_labels = 0
    model.train()
    for images, labels in train_loader:
        # transfer images and labels to GPU device
        labels = labels.to(device)
        images = images.to(device)
 
        # set all parameter gradients to zero to avoid gradient accumulation
        optimizer.zero_grad()
 
        # run forward pass
        outputs = model(images)
        loss = loss_fn(outputs, labels)
 
        # run backward pass
        loss.backward()
 
        # update model parameters
        optimizer.step()
 
        predictions = torch.max(outputs, 1)[1]
        total_labels += len(labels)
        correct_labels += (predictions == labels).sum()
 
    t_accuracy = correct_labels / total_labels
 
    return t_accuracy
 
 
def test(model, test_loader, loss_fn, device):
    total_labels = 0
    correct_labels = 0
    loss_total = 0
    model.eval()
 
    with torch.no_grad():
        for images, labels in test_loader:
            # transfer images and labels to GPU device
            labels = labels.to(device)
            images = images.to(device)
 
            # run forward pass
            outputs = model(images)
            loss = loss_fn(outputs, labels)
 
            # extract predicted labels and compute validation loss and accuracy
            predictions = torch.max(outputs, 1)[1]
            total_labels += len(labels)
            correct_labels += (predictions == labels).sum()
            loss_total += loss
 
    v_accuracy = correct_labels / total_labels
    v_loss = loss_total / len(test_loader)
 
    return v_accuracy, v_loss
 
 
# --------------------------------------
# Main (per-worker entry point)
# --------------------------------------
 
 
def main(local_rank, args):
    # fix random seed
    torch.manual_seed(123)
 
    # load the dataset and augment it with several transformations
    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),  # Flips the image w.r.t horizontal axis
            transforms.RandomRotation(10),  # Rotates the image to a specified angle
            transforms.RandomAffine(
                0, shear=10, scale=(0.8, 1.2)
            ),  # Performs actions like zooms, change shear angles.
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2
            ),  # Set the color params
            transforms.ToTensor(),  # Convert the image to tensor so that it can work with torch
            transforms.Normalize(
                (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
            ),  # Normalize all the images
        ]
    )
 
    transform_test = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
 
    train_set = torchvision.datasets.CIFAR10(
        "./data", download=True, transform=transform_train
    )
    test_set = torchvision.datasets.CIFAR10(
        "./data", download=True, train=False, transform=transform_test
    )
 
    # create training data loader
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        drop_last=True,
        shuffle=True,
        num_workers=2,
        prefetch_factor=2,
        persistent_workers=True,
        pin_memory=True if torch.cuda.is_available() else False,
    )
 
    # create testing data loader
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=args.batch_size,
        drop_last=False,
        shuffle=False,
    )
 
    # set the number of target labels
    num_classes = 10
 
    # decide which device to use (CPU or GPU)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
 
    # create the model and move to GPU device if available
    if args.model == "SimpleConvNet":
        model = SimpleConvNet(num_classes).to(device)
    else:
        model = WideResNet(num_classes).to(device)
 
    # define the loss function
    loss_fn = nn.CrossEntropyLoss()
 
    # define the SGD optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
 
    # print all arguments
    print("Arguments:", args, "\n")
 
    # --------------------------------------
    # Training
    # --------------------------------------
 
    # init empty list to store the validation accuracy
    val_accuracy = []
 
    # initialize the total training time
    total_time = 0.0
 
    # run training loop over epochs
    for epoch in range(args.epochs):
 
        # run training loop over batches
        start_time = time.time()
        t_accuracy = train(model, optimizer, train_loader, loss_fn, device)
        epoch_time = time.time() - start_time
 
        # accumulate the total training time
        total_time += epoch_time
 
        # compute and print image throughput (images per second) for each epoch
        images_per_sec = len(train_loader) * args.batch_size / epoch_time
 
        # run testing
        v_accuracy, v_loss = test(model, test_loader, loss_fn, device)
        val_accuracy.append(v_accuracy)
 
        print(
            "Epoch = {:2d}: Epoch Time = {:5.3f}, Cumul. Time = {:5.3f}, Samples/Sec = {:5.3f}, Training Accuracy = {:5.3f}, Validation Loss = {:5.3f}, Validation Accuracy = {:5.3f}".format(
                epoch + 1,
                epoch_time,
                total_time,
                images_per_sec,
                t_accuracy,
                v_loss,
                val_accuracy[-1],
            )
        )
 
        # check for early stopping based on the validation accuracy
        # Assesses if the number of epochs determined by `patience` exceeds a certain `target_accuracy`.
        if args.patience <= epoch and all(
            args.target_accuracy <= acc for acc in val_accuracy[-args.patience :]
        ):
            print("Early stopping after epoch {}".format(epoch + 1))
            break
 

# --------------------------------------
# Entry point: spawn one worker per GPU
# --------------------------------------
 
 
if __name__ == "__main__":
    mp.spawn(main, nprocs=args.num_gpus, args=(args,))