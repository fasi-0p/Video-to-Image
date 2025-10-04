# video_to_image.py

import os
import glob
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import time

# -----------------------------
# Configuration
# -----------------------------
VIDEO_DIR = "/kaggle/input/ucf101/UCF101/UCF-101/BasketballDunk"
CHECKPOINT_DIR = "/kaggle/working/"
OUTPUT_DIR = "/kaggle/working/"
NUM_FRAMES = 8 #increase only if you got high computation resources  # frames per video
BATCH_SIZE = 1
EPOCHS = 50
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224  # For ResNet input

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Dataset Class
# -----------------------------
class VideoDataset(Dataset):
    def __init__(self, video_dir, transform=None, num_frames=16):
        self.video_paths = glob.glob(os.path.join(video_dir, "*.*"))
        self.transform = transform
        self.num_frames = num_frames

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        cap = cv2.VideoCapture(video_path)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)

        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                continue
            if i in frame_indices:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame)
                if self.transform:
                    frame = self.transform(frame)
                frames.append(frame)
        cap.release()
        frames = torch.stack(frames)  # [num_frames, 3, H, W]
        return frames

# -----------------------------
# Model Definition
# -----------------------------
class VideoToImageModel(nn.Module):
    def __init__(self, embedding_dim=512, output_channels=3, image_size=224):
        super(VideoToImageModel, self).__init__()
        # Encoder
        resnet = models.resnet18(pretrained=True)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])  # Remove last FC
        self.embedding_dim = embedding_dim
        
        # Aggregator (mean pooling across frames)
        self.aggregator = nn.Identity()
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(self.embedding_dim, 512 * 7 * 7),
            nn.Unflatten(1, (512, 7, 7)),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 14x14
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 28x28
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 56x56
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),  # 224x224
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )


    def forward(self, x):
        # x: [num_frames, 3, H, W]
        batch_size, num_frames, C, H, W = x.size()
        x = x.view(-1, C, H, W)  # [num_frames, 3, H, W]
        embeddings = self.encoder(x).view(num_frames, -1)  # [num_frames, embedding_dim]
        aggregated = embeddings.mean(dim=0, keepdim=True)  # [1, embedding_dim]
        out = self.decoder(aggregated)
        return out

# -----------------------------
# Training Utilities
# -----------------------------
def save_checkpoint(model, optimizer, epoch, loss, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }, path)

def load_checkpoint(model, optimizer, path):
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    return model, optimizer, start_epoch

# -----------------------------
# Main Training Loop
# -----------------------------
def train():
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    dataset = VideoDataset(VIDEO_DIR, transform=transform, num_frames=NUM_FRAMES)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = VideoToImageModel().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    # Resume from latest checkpoint if exists
    checkpoints = glob.glob(os.path.join(CHECKPOINT_DIR, "checkpoint_epoch_*.pth"))
    if checkpoints:
        latest_ckpt = max(checkpoints, key=os.path.getctime)
        model, optimizer, start_epoch = load_checkpoint(model, optimizer, latest_ckpt)
        print(f"Resuming from checkpoint: {latest_ckpt}")
    else:
        start_epoch = 0
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_loss = 0
        for frames in tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            frames = frames.squeeze(0).to(DEVICE)  # [num_frames, 3, H, W]
            optimizer.zero_grad()
            output = model(frames.unsqueeze(0))  # add batch dim
            target = frames.mean(dim=0, keepdim=True)  # reference image
            loss = criterion(output, target.unsqueeze(0))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
    
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")
        print("Time: ",time.ctime(time.time()) [10:-4])
        
    
        # Save checkpoint
        checkpoint_list=[48, 49 , 50]
        if epoch in checkpoint_list:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth")
            save_checkpoint(model, optimizer, epoch, avg_loss, checkpoint_path)
    
        # Save reconstructed image after this epoch
        model.eval()
        with torch.no_grad():
            # Use all frames of current batch to generate epoch image
            epoch_image = output.squeeze(0).cpu()
            epoch_image_pil = transforms.ToPILImage()(epoch_image)
            epoch_image_pil.save(os.path.join(OUTPUT_DIR, f"final_image_epoch_{epoch}.jpg"))
        model.train()


# -----------------------------
# Entry Point
# -----------------------------
if __name__ == "__main__":
    train()
