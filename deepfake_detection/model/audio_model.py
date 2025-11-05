"""
Audio Deepfake Detection Model
Uses CNN/GRU for audio deepfake detection from MFCC features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from loguru import logger


class AudioCNN(nn.Module):
    """CNN for audio feature extraction from spectrograms/MFCC."""
    
    def __init__(self, input_channels: int = 120, feature_dim: int = 256):
        """
        Initialize Audio CNN.
        
        Args:
            input_channels: Number of input channels (3 * n_mfcc for MFCC + deltas)
            feature_dim: Output feature dimension
        """
        super(AudioCNN, self).__init__()
        
        # Convolutional layers
        self.conv_layers = nn.Sequential(
            # Conv block 1
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Conv block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Conv block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
            
            # Conv block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Feature projection
        self.feature_projection = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        logger.info(f"AudioCNN initialized with feature_dim={feature_dim}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 1, n_mfcc, time_steps)
            
        Returns:
            Features of shape (batch_size, feature_dim)
        """
        features = self.conv_layers(x)
        features = features.view(features.size(0), -1)
        features = self.feature_projection(features)
        return features


class AudioGRU(nn.Module):
    """GRU for temporal audio sequence analysis."""
    
    def __init__(
        self,
        input_dim: int = 120,
        hidden_dim: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3
    ):
        """
        Initialize GRU module.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of GRU layers
            bidirectional: Whether to use bidirectional GRU
            dropout: Dropout probability
        """
        super(AudioGRU, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Calculate output dimension
        self.output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        logger.info(f"AudioGRU initialized: hidden_dim={hidden_dim}, layers={num_layers}")
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Tuple of (output, last_hidden_state)
        """
        # GRU forward pass
        output, hidden = self.gru(x)
        
        # Get last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            last_hidden = hidden[-1]
        
        return output, last_hidden


class AudioDeepfakeDetector(nn.Module):
    """
    Complete model for audio deepfake detection.
    Combines CNN and GRU for spatio-temporal analysis.
    """
    
    def __init__(
        self,
        input_channels: int = 120,
        gru_hidden: int = 256,
        gru_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3
    ):
        """
        Initialize Audio Deepfake Detector.
        
        Args:
            input_channels: Number of input channels (MFCC features)
            gru_hidden: GRU hidden dimension
            gru_layers: Number of GRU layers
            num_classes: Number of output classes
            dropout: Dropout probability
        """
        super(AudioDeepfakeDetector, self).__init__()
        
        # GRU for temporal modeling
        self.gru = AudioGRU(
            input_dim=input_channels,
            hidden_dim=gru_hidden,
            num_layers=gru_layers,
            bidirectional=True,
            dropout=dropout
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(self.gru.output_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
            nn.Softmax(dim=1)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.gru.output_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        logger.info(f"AudioDeepfakeDetector initialized")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_channels, time_steps)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Transpose to (batch_size, time_steps, input_channels)
        x = x.transpose(1, 2)
        
        # GRU temporal analysis
        gru_output, gru_hidden = self.gru(x)
        
        # Attention mechanism
        attention_weights = self.attention(gru_output)
        attended_features = torch.sum(gru_output * attention_weights, dim=1)
        
        # Classification
        logits = self.classifier(attended_features)
        
        return logits


class HybridAudioDetector(nn.Module):
    """
    Hybrid model combining CNN and GRU for audio deepfake detection.
    """
    
    def __init__(
        self,
        input_channels: int = 120,
        cnn_feature_dim: int = 256,
        gru_hidden: int = 128,
        num_classes: int = 2,
        dropout: float = 0.3
    ):
        """
        Initialize Hybrid Audio Detector.
        
        Args:
            input_channels: Number of input channels
            cnn_feature_dim: CNN feature dimension
            gru_hidden: GRU hidden dimension
            num_classes: Number of output classes
            dropout: Dropout probability
        """
        super(HybridAudioDetector, self).__init__()
        
        # CNN path for spectral features
        self.cnn = AudioCNN(input_channels, cnn_feature_dim)
        
        # GRU path for temporal features
        self.gru = AudioGRU(
            input_dim=input_channels,
            hidden_dim=gru_hidden,
            num_layers=2,
            bidirectional=True,
            dropout=dropout
        )
        
        # Fusion layer
        combined_dim = cnn_feature_dim + self.gru.output_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        logger.info(f"HybridAudioDetector initialized")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_channels, time_steps)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # CNN path: add channel dimension
        x_cnn = x.unsqueeze(1)  # (batch, 1, channels, time)
        cnn_features = self.cnn(x_cnn)
        
        # GRU path: transpose for sequence
        x_gru = x.transpose(1, 2)  # (batch, time, channels)
        _, gru_features = self.gru(x_gru)
        
        # Concatenate features
        combined_features = torch.cat([cnn_features, gru_features], dim=1)
        
        # Classification
        logits = self.classifier(combined_features)
        
        return logits


def create_audio_model(
    model_type: str = 'gru',
    input_channels: int = 120,
    device: str = 'cuda'
) -> nn.Module:
    """
    Factory function to create audio deepfake detection model.
    
    Args:
        model_type: Type of model ('gru', 'cnn', or 'hybrid')
        input_channels: Number of input channels
        device: Device to load model on
        
    Returns:
        Initialized model
    """
    if model_type == 'gru':
        model = AudioDeepfakeDetector(
            input_channels=input_channels,
            gru_hidden=256,
            gru_layers=2,
            num_classes=2,
            dropout=0.3
        )
    elif model_type == 'hybrid':
        model = HybridAudioDetector(
            input_channels=input_channels,
            cnn_feature_dim=256,
            gru_hidden=128,
            num_classes=2,
            dropout=0.3
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    model = model.to(device)
    logger.info(f"Audio model created and moved to {device}")
    
    return model


if __name__ == '__main__':
    # Test model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_audio_model(model_type='gru', device=str(device))
    
    # Test input (batch_size, input_channels, time_steps)
    batch_size = 4
    input_channels = 120  # 40 MFCC + 40 delta + 40 delta-delta
    time_steps = 300
    
    x = torch.randn(batch_size, input_channels, time_steps).to(device)
    
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
