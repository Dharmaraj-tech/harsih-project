"""Model modules for deepfake detection."""

from .video_model import CNNRNNDeepfakeDetector, create_video_model
from .audio_model import AudioDeepfakeDetector, HybridAudioDetector, create_audio_model

__all__ = [
    'CNNRNNDeepfakeDetector',
    'create_video_model',
    'AudioDeepfakeDetector',
    'HybridAudioDetector',
    'create_audio_model'
]
