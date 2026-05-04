import argparse
import time
 
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
 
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
 
 
class WideResNet(nn.Module):
    def __init__(self, num_classes):
        super(WideResNet, self).__init__()
        nChannels = [3, 16, 160, 320, 640]
 
        self.input_block = cbrblock(nChannels[0], nChannels[1])
 
        self.block1 = conv_block(nChannels[1], nChannels[2], True)
        self.block2 = conv_block(nChannels[2], nChannels[2], False)
        self.pool1 = nn.MaxPool2d(2)
        self.block3 = conv_block(nChannels[2], nChannels[3], True)
        self.block4 = conv_block(nChannels[3], nChannels[3], False)
        self.pool2 = nn.MaxPool2d(2)
        self.block5 = conv_block(nChannels[3], nChannels[4], True)
        self.block6 = conv_block(nChannels[4], nChannels[4], False)
 
        self.pool = nn.AvgPool2d(7)
 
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
        labels = labels.to(device)
        images = images.to(device)
 
        optimizer.zero_grad()
 
        outputs = model(images)
        loss = loss_fn(outputs, labels)
 
        loss.backward()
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
            labels = labels.to(device)
            images = images.to(device)
 
            outputs = model(images)
            loss = loss_fn(outputs, labels)
 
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
    # DDP setup: identity, process group, GPU pinning
    world_size = args.num_nodes * args.num_gpus
    global_rank = args.node_id * args.num_gpus + local_rank
 
    dist.init_process_group(
        backend="nccl",
        world_size=world_size,
        rank=global_rank,
    )
 
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
 
    torch.manual_seed(123)
 
    # Data loading and augmentation
    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
 
    transform_test = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
 
    if global_rank == 0:
        torchvision.datasets.CIFAR10("./data", download=True)

    dist.barrier()

    train_set = torchvision.datasets.CIFAR10("./data", train=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR10("./data", train=False, transform=transform_test)

    train_sampler = DistributedSampler(train_set, shuffle=True)
    test_sampler = DistributedSampler(test_set, shuffle=False)
 
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_sampler,
        drop_last=True,
        num_workers=2,
        prefetch_factor=2,
        persistent_workers=True,
        pin_memory=True if torch.cuda.is_available() else False,
    )
 
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=args.batch_size,
        sampler=test_sampler,
        drop_last=False,
        num_workers=2,
    )
 
    num_classes = 10
 
    # Build model on the assigned GPU
    if args.model == "SimpleConvNet":
        model = SimpleConvNet(num_classes).to(device)
    else:
        model = WideResNet(num_classes).to(device)

    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
 
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if global_rank == 0:
        print("Arguments:", args, "\n")
 
    # --------------------------------------
    # Training
    # --------------------------------------
 
    val_accuracy = []
    total_time = 0.0
 
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        start_time = time.time()
        t_accuracy = train(model, optimizer, train_loader, loss_fn, device)
        epoch_time = time.time() - start_time
 
        total_time += epoch_time
 
        local_ips = len(train_loader) * args.batch_size / epoch_time
        ips_tensor = torch.tensor(local_ips, device=device)

        dist.reduce(ips_tensor, dst=0, op=dist.ReduceOp.SUM)

        images_per_sec = ips_tensor.item()
 
        v_accuracy, v_loss = test(model, test_loader, loss_fn, device)
        metrics = torch.tensor([v_loss, v_accuracy], device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.AVG)

        v_loss = metrics[0].item()
        v_accuracy = metrics[1].item()
        val_accuracy.append(v_accuracy)
 
        if global_rank == 0:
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
        
 
        if global_rank == 0 and args.patience <= epoch and all(
            args.target_accuracy <= acc for acc in val_accuracy[-args.patience :]
        ):
            print("Early stopping after epoch {}".format(epoch + 1))
            break
 
    dist.destroy_process_group()
 
 
# --------------------------------------
# Entry point: spawn one worker per GPU
# --------------------------------------
 
 
if __name__ == "__main__":
    mp.spawn(main, nprocs=args.num_gpus, args=(args,))