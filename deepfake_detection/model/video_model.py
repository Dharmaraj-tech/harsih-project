"""
CNN-RNN Video Deepfake Detection Model
Combines CNN for spatial feature extraction and RNN for temporal analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Tuple, Optional
from loguru import logger


class XceptionFeatureExtractor(nn.Module):
    """Xception-based feature extractor for frame-level features."""
    
    def __init__(self, pretrained: bool = True, feature_dim: int = 512):
        """
        Initialize Xception feature extractor.
        
        Args:
            pretrained: Whether to use pretrained weights
            feature_dim: Dimension of output features
        """
        super(XceptionFeatureExtractor, self).__init__()
        
        # Load pretrained Xception (using EfficientNet as alternative since Xception not in torchvision)
        self.base_model = models.efficientnet_b0(pretrained=pretrained)
        
        # Remove classifier
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Identity()
        
        # Add custom feature projection
        self.feature_projection = nn.Sequential(
            nn.Linear(in_features, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        logger.info(f"XceptionFeatureExtractor initialized with feature_dim={feature_dim}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Features of shape (batch_size, feature_dim)
        """
        features = self.base_model(x)
        features = self.feature_projection(features)
        return features


class ResNetFeatureExtractor(nn.Module):
    """ResNet-based feature extractor for frame-level features."""
    
    def __init__(self, pretrained: bool = True, feature_dim: int = 512):
        """
        Initialize ResNet feature extractor.
        
        Args:
            pretrained: Whether to use pretrained weights
            feature_dim: Dimension of output features
        """
        super(ResNetFeatureExtractor, self).__init__()
        
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Remove final FC layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Add custom feature projection
        self.feature_projection = nn.Sequential(
            nn.Linear(2048, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        logger.info(f"ResNetFeatureExtractor initialized with feature_dim={feature_dim}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Features of shape (batch_size, feature_dim)
        """
        features = self.features(x)
        features = features.view(features.size(0), -1)
        features = self.feature_projection(features)
        return features


class TemporalLSTM(nn.Module):
    """LSTM for temporal sequence analysis."""
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3
    ):
        """
        Initialize LSTM module.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            bidirectional: Whether to use bidirectional LSTM
            dropout: Dropout probability
        """
        super(TemporalLSTM, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Calculate output dimension
        self.output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        logger.info(f"TemporalLSTM initialized: hidden_dim={hidden_dim}, layers={num_layers}")
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Tuple of (output, last_hidden_state)
        """
        # LSTM forward pass
        output, (hidden, cell) = self.lstm(x)
        
        # Get last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            last_hidden = hidden[-1]
        
        return output, last_hidden


class CNNRNNDeepfakeDetector(nn.Module):
    """
    Complete CNN-RNN model for video deepfake detection.
    Combines spatial CNN features with temporal RNN analysis.
    """
    
    def __init__(
        self,
        cnn_type: str = 'efficientnet',
        feature_dim: int = 512,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3
    ):
        """
        Initialize CNN-RNN model.
        
        Args:
            cnn_type: Type of CNN ('efficientnet' or 'resnet')
            feature_dim: Feature dimension from CNN
            lstm_hidden: LSTM hidden dimension
            lstm_layers: Number of LSTM layers
            num_classes: Number of output classes (2 for binary)
            dropout: Dropout probability
        """
        super(CNNRNNDeepfakeDetector, self).__init__()
        
        # CNN Feature Extractor
        if cnn_type == 'efficientnet':
            self.cnn = XceptionFeatureExtractor(pretrained=True, feature_dim=feature_dim)
        elif cnn_type == 'resnet':
            self.cnn = ResNetFeatureExtractor(pretrained=True, feature_dim=feature_dim)
        else:
            raise ValueError(f"Unsupported CNN type: {cnn_type}")
        
        # Temporal LSTM
        self.lstm = TemporalLSTM(
            input_dim=feature_dim,
            hidden_dim=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=dropout
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(self.lstm.output_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
            nn.Softmax(dim=1)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.lstm.output_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        logger.info(f"CNNRNNDeepfakeDetector initialized: {cnn_type} + LSTM")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, 3, H, W)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        batch_size, seq_len, c, h, w = x.shape
        
        # Extract CNN features for each frame
        # Reshape to (batch_size * seq_len, 3, H, W)
        x_reshaped = x.view(batch_size * seq_len, c, h, w)
        
        # Extract features
        cnn_features = self.cnn(x_reshaped)
        
        # Reshape back to (batch_size, seq_len, feature_dim)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)
        
        # LSTM temporal analysis
        lstm_output, lstm_hidden = self.lstm(cnn_features)
        
        # Attention mechanism
        attention_weights = self.attention(lstm_output)
        attended_features = torch.sum(lstm_output * attention_weights, dim=1)
        
        # Classification
        logits = self.classifier(attended_features)
        
        return logits
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features without classification (for visualization).
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, 3, H, W)
            
        Returns:
            Features of shape (batch_size, lstm_output_dim)
        """
        batch_size, seq_len, c, h, w = x.shape
        
        x_reshaped = x.view(batch_size * seq_len, c, h, w)
        cnn_features = self.cnn(x_reshaped)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)
        
        _, lstm_hidden = self.lstm(cnn_features)
        
        return lstm_hidden


def create_video_model(
    model_type: str = 'efficientnet',
    pretrained: bool = True,
    device: str = 'cuda'
) -> CNNRNNDeepfakeDetector:
    """
    Factory function to create video deepfake detection model.
    
    Args:
        model_type: Type of CNN backbone
        pretrained: Whether to use pretrained weights
        device: Device to load model on
        
    Returns:
        Initialized model
    """
    model = CNNRNNDeepfakeDetector(
        cnn_type=model_type,
        feature_dim=512,
        lstm_hidden=256,
        lstm_layers=2,
        num_classes=2,
        dropout=0.3
    )
    
    model = model.to(device)
    logger.info(f"Model created and moved to {device}")
    
    return model


if __name__ == '__main__':
    # Test model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_video_model(device=str(device))
    
    # Test input
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, 3, 224, 224).to(device)
    
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
