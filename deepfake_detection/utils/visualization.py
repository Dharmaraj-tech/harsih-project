"""
Visualization utilities for deepfake detection.
Includes charts, spectrograms, heatmaps, and result displays.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import librosa
import librosa.display
from loguru import logger


# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)


def plot_confidence_bar(
    prediction: str,
    confidence: float,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot confidence bar chart.
    
    Args:
        prediction: Prediction label ('Real' or 'Fake')
        confidence: Confidence score (0-1)
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    
    labels = ['Real', 'Fake']
    if prediction == 'Real':
        values = [confidence, 1 - confidence]
        colors = ['green', 'red']
    else:
        values = [1 - confidence, confidence]
        colors = ['green', 'red']
    
    bars = ax.barh(labels, values, color=colors, alpha=0.7)
    
    # Add percentage labels
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax.text(val / 2, bar.get_y() + bar.get_height() / 2,
                f'{val * 100:.1f}%',
                ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    
    ax.set_xlim(0, 1)
    ax.set_xlabel('Confidence', fontsize=12)
    ax.set_title(f'Detection Result: {prediction}', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Confidence bar saved to {save_path}")
    
    return fig


def plot_training_history(
    history: Dict[str, List[Dict]],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot training history (loss and metrics).
    
    Args:
        history: Training history dictionary
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs = range(1, len(history['train']) + 1)
    
    # Extract metrics
    train_loss = [h['loss'] for h in history['train']]
    val_loss = [h['loss'] for h in history['val']]
    train_acc = [h['accuracy'] for h in history['train']]
    val_acc = [h['accuracy'] for h in history['val']]
    train_f1 = [h['f1'] for h in history['train']]
    val_f1 = [h['f1'] for h in history['val']]
    train_prec = [h['precision'] for h in history['train']]
    val_prec = [h['precision'] for h in history['val']]
    
    # Loss
    axes[0, 0].plot(epochs, train_loss, 'b-o', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, val_loss, 'r-s', label='Validation', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, train_acc, 'b-o', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, val_acc, 'r-s', label='Validation', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Score
    axes[1, 0].plot(epochs, train_f1, 'b-o', label='Train', linewidth=2)
    axes[1, 0].plot(epochs, val_f1, 'r-s', label='Validation', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].set_title('Training and Validation F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Precision
    axes[1, 1].plot(epochs, train_prec, 'b-o', label='Train', linewidth=2)
    axes[1, 1].plot(epochs, val_prec, 'r-s', label='Validation', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Precision')
    axes[1, 1].set_title('Training and Validation Precision')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Training history saved to {save_path}")
    
    return fig


def plot_mel_spectrogram(
    audio: np.ndarray,
    sr: int = 16000,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot mel spectrogram for audio visualization.
    
    Args:
        audio: Audio waveform
        sr: Sample rate
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Waveform
    librosa.display.waveshow(audio, sr=sr, ax=axes[0])
    axes[0].set_title('Waveform', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True, alpha=0.3)
    
    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    img = librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel', ax=axes[1])
    axes[1].set_title('Mel Spectrogram', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Frequency (Hz)')
    fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Spectrogram saved to {save_path}")
    
    return fig


def plot_frame_grid(
    frames: List[np.ndarray],
    max_frames: int = 9,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot grid of video frames.
    
    Args:
        frames: List of frames
        max_frames: Maximum number of frames to display
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    n_frames = min(len(frames), max_frames)
    n_cols = 3
    n_rows = (n_frames + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(n_frames):
        row = idx // n_cols
        col = idx % n_cols
        
        axes[row, col].imshow(frames[idx])
        axes[row, col].set_title(f'Frame {idx + 1}')
        axes[row, col].axis('off')
    
    # Hide unused subplots
    for idx in range(n_frames, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Frame grid saved to {save_path}")
    
    return fig


def create_confidence_gauge(
    confidence: float,
    prediction: str
) -> go.Figure:
    """
    Create interactive confidence gauge using Plotly.
    
    Args:
        confidence: Confidence score (0-1)
        prediction: Prediction label
        
    Returns:
        Plotly figure
    """
    color = 'green' if prediction == 'Real' else 'red'
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Confidence: {prediction}", 'font': {'size': 24}},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'lightgray'},
                {'range': [50, 75], 'color': 'gray'},
                {'range': [75, 100], 'color': 'darkgray'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=400,
        font={'size': 14}
    )
    
    return fig


def plot_metrics_summary(
    metrics: Dict[str, float],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot metrics summary bar chart.
    
    Args:
        metrics: Dictionary of metric names and values
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(metric_names)))
    bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.8)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Metrics summary saved to {save_path}")
    
    return fig


def visualize_detection_result(
    file_path: str,
    prediction: str,
    confidence: float,
    file_type: str = 'video',
    frames: Optional[List[np.ndarray]] = None,
    audio: Optional[np.ndarray] = None,
    sr: int = 16000,
    save_dir: Optional[str] = None
) -> Dict[str, str]:
    """
    Create comprehensive visualization of detection result.
    
    Args:
        file_path: Path to input file
        prediction: Prediction label
        confidence: Confidence score
        file_type: 'video' or 'audio'
        frames: Video frames (for video)
        audio: Audio waveform (for audio)
        sr: Sample rate (for audio)
        save_dir: Directory to save visualizations
        
    Returns:
        Dictionary of saved file paths
    """
    saved_files = {}
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    # Confidence bar
    conf_fig = plot_confidence_bar(prediction, confidence, 
                                    str(save_dir / 'confidence.png') if save_dir else None)
    plt.close(conf_fig)
    if save_dir:
        saved_files['confidence'] = str(save_dir / 'confidence.png')
    
    # Type-specific visualizations
    if file_type == 'video' and frames is not None and len(frames) > 0:
        frame_fig = plot_frame_grid(frames, save_path=str(save_dir / 'frames.png') if save_dir else None)
        plt.close(frame_fig)
        if save_dir:
            saved_files['frames'] = str(save_dir / 'frames.png')
    
    elif file_type == 'audio' and audio is not None:
        spec_fig = plot_mel_spectrogram(audio, sr, 
                                        str(save_dir / 'spectrogram.png') if save_dir else None)
        plt.close(spec_fig)
        if save_dir:
            saved_files['spectrogram'] = str(save_dir / 'spectrogram.png')
    
    logger.info(f"Visualizations created: {list(saved_files.keys())}")
    
    return saved_files
