"""
Training script for video deepfake detection model.
Supports training on FaceForensics++, Celeb-DF, and DFDC datasets.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import json
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from loguru import logger
import sys

sys.path.append(str(Path(__file__).parent.parent))

from model.video_model import create_video_model
from utils.preprocess_video import VideoPreprocessor


class VideoDataset(Dataset):
    """Dataset for video deepfake detection."""
    
    def __init__(
        self,
        video_paths: List[str],
        labels: List[int],
        preprocessor: VideoPreprocessor,
        max_frames: int = 10,
        frame_interval: int = 3
    ):
        """
        Initialize dataset.
        
        Args:
            video_paths: List of video file paths
            labels: List of labels (0=Real, 1=Fake)
            preprocessor: Video preprocessor instance
            max_frames: Maximum frames per video
            frame_interval: Frame extraction interval
        """
        self.video_paths = video_paths
        self.labels = labels
        self.preprocessor = preprocessor
        self.max_frames = max_frames
        self.frame_interval = frame_interval
    
    def __len__(self) -> int:
        return len(self.video_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get video tensor and label."""
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        try:
            # Process video
            tensor, metadata, frames = self.preprocessor.process_video(
                video_path, self.frame_interval
            )
            
            # Ensure we have correct number of frames
            if tensor.shape[0] < self.max_frames:
                # Pad with zeros if needed
                padding = self.max_frames - tensor.shape[0]
                tensor = torch.cat([
                    tensor,
                    torch.zeros(padding, *tensor.shape[1:])
                ], dim=0)
            elif tensor.shape[0] > self.max_frames:
                # Truncate
                tensor = tensor[:self.max_frames]
            
            return tensor, label
            
        except Exception as e:
            logger.error(f"Error processing video {video_path}: {str(e)}")
            # Return dummy data
            return torch.zeros(self.max_frames, 3, 224, 224), label


def load_dataset(
    dataset_path: str,
    dataset_type: str = 'faceforensics'
) -> Tuple[List[str], List[int]]:
    """
    Load dataset paths and labels.
    
    Args:
        dataset_path: Path to dataset root
        dataset_type: Type of dataset ('faceforensics', 'celebdf', 'dfdc')
        
    Returns:
        Tuple of (video_paths, labels)
    """
    video_paths = []
    labels = []
    
    dataset_path = Path(dataset_path)
    
    if dataset_type == 'faceforensics':
        # FaceForensics++ structure: real/ and fake/
        real_videos = list((dataset_path / 'real').glob('*.mp4'))
        fake_videos = list((dataset_path / 'fake').glob('*.mp4'))
        
        video_paths.extend([str(v) for v in real_videos])
        labels.extend([0] * len(real_videos))
        
        video_paths.extend([str(v) for v in fake_videos])
        labels.extend([1] * len(fake_videos))
        
    elif dataset_type == 'celebdf':
        # Celeb-DF structure
        real_videos = list((dataset_path / 'real').glob('*.mp4'))
        fake_videos = list((dataset_path / 'fake').glob('*.mp4'))
        
        video_paths.extend([str(v) for v in real_videos])
        labels.extend([0] * len(real_videos))
        
        video_paths.extend([str(v) for v in fake_videos])
        labels.extend([1] * len(fake_videos))
    
    logger.info(f"Loaded {len(video_paths)} videos: {labels.count(0)} real, {labels.count(1)} fake")
    
    return video_paths, labels


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc='Training')
    
    for batch_idx, (videos, labels) in enumerate(pbar):
        videos = videos.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
    
    # Calculate metrics
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """Validate model."""
    model.eval()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for videos, labels in tqdm(dataloader, desc='Validation'):
            videos = videos.to(device)
            labels = labels.to(device)
            
            outputs = model(videos)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def train_model(
    dataset_path: str,
    save_path: str = 'deepfake_video_model.pt',
    num_epochs: int = 20,
    batch_size: int = 4,
    learning_rate: float = 0.0001,
    device: str = 'cuda'
):
    """
    Train video deepfake detection model.
    
    Args:
        dataset_path: Path to dataset
        save_path: Path to save trained model
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device to train on
    """
    logger.info("Starting video model training...")
    
    # Setup device
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load dataset
    video_paths, labels = load_dataset(dataset_path)
    
    # Train-val split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        video_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    logger.info(f"Train: {len(train_paths)}, Val: {len(val_paths)}")
    
    # Create preprocessor
    preprocessor = VideoPreprocessor(max_frames=10)
    
    # Create datasets
    train_dataset = VideoDataset(train_paths, train_labels, preprocessor)
    val_dataset = VideoDataset(val_paths, val_labels, preprocessor)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    # Create model
    model = create_video_model(device=str(device))
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    
    # Training loop
    best_val_loss = float('inf')
    history = {'train': [], 'val': []}
    
    for epoch in range(num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                   f"Acc: {train_metrics['accuracy']:.4f}, "
                   f"F1: {train_metrics['f1']:.4f}")
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        logger.info(f"Val - Loss: {val_metrics['loss']:.4f}, "
                   f"Acc: {val_metrics['accuracy']:.4f}, "
                   f"F1: {val_metrics['f1']:.4f}")
        
        # Save history
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        # Learning rate scheduling
        scheduler.step(val_metrics['loss'])
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'val_accuracy': val_metrics['accuracy'],
                'history': history
            }, save_path)
            logger.info(f"Model saved to {save_path}")
    
    logger.info("Training complete!")
    
    # Save final history
    with open(save_path.replace('.pt', '_history.json'), 'w') as f:
        json.dump(history, f, indent=2)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train video deepfake detection model')
    parser.add_argument('--dataset', type=str, required=True, help='Path to dataset')
    parser.add_argument('--save_path', type=str, default='deepfake_video_model.pt', help='Save path')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    train_model(
        dataset_path=args.dataset,
        save_path=args.save_path,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device
    )
