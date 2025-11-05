"""
Prediction and Inference Engine
Handles model loading and inference for both video and audio deepfake detection.
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from loguru import logger
import sys

sys.path.append(str(Path(__file__).parent.parent))

from model.video_model import create_video_model
from model.audio_model import create_audio_model
from utils.preprocess_video import VideoPreprocessor, get_video_info
from utils.preprocess_audio import AudioPreprocessor, get_audio_info
from utils.visualization import visualize_detection_result
from utils.report_generator import create_detection_report


class DeepfakeDetector:
    """Unified deepfake detector for video and audio."""
    
    def __init__(
        self,
        video_model_path: Optional[str] = None,
        audio_model_path: Optional[str] = None,
        device: str = 'cuda'
    ):
        """
        Initialize detector.
        
        Args:
            video_model_path: Path to trained video model
            audio_model_path: Path to trained audio model
            device: Device to run inference on
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        logger.info(f"Detector initialized on {self.device}")
        
        # Initialize video components
        self.video_model = None
        self.video_preprocessor = None
        if video_model_path and Path(video_model_path).exists():
            self._load_video_model(video_model_path)
        
        # Initialize audio components
        self.audio_model = None
        self.audio_preprocessor = None
        if audio_model_path and Path(audio_model_path).exists():
            self._load_audio_model(audio_model_path)
    
    def _load_video_model(self, model_path: str):
        """Load video detection model."""
        try:
            logger.info(f"Loading video model from {model_path}")
            
            self.video_model = create_video_model(device=str(self.device))
            checkpoint = torch.load(model_path, map_location=self.device)
            self.video_model.load_state_dict(checkpoint['model_state_dict'])
            self.video_model.eval()
            
            self.video_preprocessor = VideoPreprocessor(max_frames=10)
            
            logger.info("Video model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading video model: {str(e)}")
            self.video_model = None
    
    def _load_audio_model(self, model_path: str):
        """Load audio detection model."""
        try:
            logger.info(f"Loading audio model from {model_path}")
            
            self.audio_model = create_audio_model(device=str(self.device))
            checkpoint = torch.load(model_path, map_location=self.device)
            self.audio_model.load_state_dict(checkpoint['model_state_dict'])
            self.audio_model.eval()
            
            self.audio_preprocessor = AudioPreprocessor()
            
            logger.info("Audio model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading audio model: {str(e)}")
            self.audio_model = None
    
    def detect_video(
        self,
        video_path: str,
        return_frames: bool = True
    ) -> Dict:
        """
        Detect deepfake in video file.
        
        Args:
            video_path: Path to video file
            return_frames: Whether to return sample frames
            
        Returns:
            Dictionary containing prediction results
        """
        if self.video_model is None:
            raise ValueError("Video model not loaded")
        
        logger.info(f"Analyzing video: {video_path}")
        
        try:
            # Preprocess video
            tensor, metadata, frames = self.video_preprocessor.process_video(video_path)
            
            if tensor.shape[0] == 0:
                return {
                    'error': 'No faces detected in video',
                    'prediction': 'Unknown',
                    'confidence': 0.0
                }
            
            # Ensure correct shape for model
            max_frames = 10
            if tensor.shape[0] < max_frames:
                padding = max_frames - tensor.shape[0]
                tensor = torch.cat([
                    tensor,
                    torch.zeros(padding, *tensor.shape[1:])
                ], dim=0)
            elif tensor.shape[0] > max_frames:
                tensor = tensor[:max_frames]
            
            # Add batch dimension
            tensor = tensor.unsqueeze(0).to(self.device)
            
            # Inference
            with torch.no_grad():
                logits = self.video_model(tensor)
                probabilities = F.softmax(logits, dim=1)
                prediction_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, prediction_idx].item()
            
            prediction = 'Real' if prediction_idx == 0 else 'Fake'
            
            # Get video info
            video_info = get_video_info(video_path)
            
            result = {
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': {
                    'real': probabilities[0, 0].item(),
                    'fake': probabilities[0, 1].item()
                },
                'metadata': {
                    'num_frames_analyzed': len(metadata),
                    'video_info': video_info
                }
            }
            
            if return_frames:
                result['sample_frames'] = frames[:9]  # Return first 9 frames
            
            logger.info(f"Video analysis complete: {prediction} ({confidence:.2%})")
            
            return result
            
        except Exception as e:
            logger.error(f"Error during video detection: {str(e)}")
            return {
                'error': str(e),
                'prediction': 'Unknown',
                'confidence': 0.0
            }
    
    def detect_audio(
        self,
        audio_path: str,
        return_waveform: bool = True
    ) -> Dict:
        """
        Detect deepfake in audio file.
        
        Args:
            audio_path: Path to audio file
            return_waveform: Whether to return audio waveform
            
        Returns:
            Dictionary containing prediction results
        """
        if self.audio_model is None:
            raise ValueError("Audio model not loaded")
        
        logger.info(f"Analyzing audio: {audio_path}")
        
        try:
            # Preprocess audio
            tensor, metadata = self.audio_preprocessor.process_audio(audio_path)
            
            # Move to device
            tensor = tensor.to(self.device)
            
            # Inference
            with torch.no_grad():
                logits = self.audio_model(tensor)
                probabilities = F.softmax(logits, dim=1)
                prediction_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, prediction_idx].item()
            
            prediction = 'Real' if prediction_idx == 0 else 'Fake'
            
            # Get audio info
            audio_info = get_audio_info(audio_path)
            
            result = {
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': {
                    'real': probabilities[0, 0].item(),
                    'fake': probabilities[0, 1].item()
                },
                'metadata': {
                    'audio_info': audio_info,
                    'processing_info': metadata
                }
            }
            
            if return_waveform:
                audio, sr = self.audio_preprocessor.load_audio(audio_path)
                result['waveform'] = audio
                result['sample_rate'] = sr
            
            logger.info(f"Audio analysis complete: {prediction} ({confidence:.2%})")
            
            return result
            
        except Exception as e:
            logger.error(f"Error during audio detection: {str(e)}")
            return {
                'error': str(e),
                'prediction': 'Unknown',
                'confidence': 0.0
            }
    
    def detect(
        self,
        file_path: str,
        file_type: Optional[str] = None,
        generate_report: bool = False,
        report_path: Optional[str] = None,
        visualization_dir: Optional[str] = None
    ) -> Dict:
        """
        Detect deepfake in video or audio file (auto-detect type).
        
        Args:
            file_path: Path to media file
            file_type: Type of file ('video' or 'audio'), auto-detect if None
            generate_report: Whether to generate PDF report
            report_path: Path to save report
            visualization_dir: Directory to save visualizations
            
        Returns:
            Dictionary containing detection results
        """
        file_path_obj = Path(file_path)
        
        # Auto-detect file type
        if file_type is None:
            video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
            audio_exts = {'.wav', '.mp3', '.m4a', '.flac', '.ogg'}
            
            if file_path_obj.suffix.lower() in video_exts:
                file_type = 'video'
            elif file_path_obj.suffix.lower() in audio_exts:
                file_type = 'audio'
            else:
                return {
                    'error': f'Unsupported file type: {file_path_obj.suffix}',
                    'prediction': 'Unknown',
                    'confidence': 0.0
                }
        
        # Run detection
        if file_type == 'video':
            result = self.detect_video(str(file_path_obj))
        elif file_type == 'audio':
            result = self.detect_audio(str(file_path_obj))
        else:
            return {
                'error': f'Invalid file type: {file_type}',
                'prediction': 'Unknown',
                'confidence': 0.0
            }
        
        # Add file info
        result['file_name'] = file_path_obj.name
        result['file_type'] = file_type
        
        # Generate visualizations
        if visualization_dir and 'error' not in result:
            frames = result.get('sample_frames')
            audio = result.get('waveform')
            sr = result.get('sample_rate', 16000)
            
            viz_paths = visualize_detection_result(
                file_path=str(file_path_obj),
                prediction=result['prediction'],
                confidence=result['confidence'],
                file_type=file_type,
                frames=frames,
                audio=audio,
                sr=sr,
                save_dir=visualization_dir
            )
            
            result['visualization_paths'] = viz_paths
        
        # Generate PDF report
        if generate_report and 'error' not in result:
            if report_path is None:
                report_path = f"reports/detection_report_{file_path_obj.stem}.pdf"
            
            success = create_detection_report(
                output_path=report_path,
                file_name=file_path_obj.name,
                file_type=file_type,
                prediction=result['prediction'],
                confidence=result['confidence'],
                visualization_paths=result.get('visualization_paths'),
                metrics=None,  # Can add model metrics here
                additional_info=None
            )
            
            if success:
                result['report_path'] = report_path
        
        return result


def predict_file(
    file_path: str,
    video_model_path: Optional[str] = None,
    audio_model_path: Optional[str] = None,
    device: str = 'cuda'
) -> Dict:
    """
    Convenience function for single file prediction.
    
    Args:
        file_path: Path to media file
        video_model_path: Path to video model
        audio_model_path: Path to audio model
        device: Device to use
        
    Returns:
        Prediction results
    """
    detector = DeepfakeDetector(
        video_model_path=video_model_path,
        audio_model_path=audio_model_path,
        device=device
    )
    
    return detector.detect(file_path)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Detect deepfakes in media files')
    parser.add_argument('--file', type=str, required=True, help='Path to media file')
    parser.add_argument('--video_model', type=str, help='Path to video model')
    parser.add_argument('--audio_model', type=str, help='Path to audio model')
    parser.add_argument('--type', type=str, choices=['video', 'audio'], help='File type')
    parser.add_argument('--report', action='store_true', help='Generate PDF report')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    detector = DeepfakeDetector(
        video_model_path=args.video_model,
        audio_model_path=args.audio_model,
        device=args.device
    )
    
    result = detector.detect(
        file_path=args.file,
        file_type=args.type,
        generate_report=args.report
    )
    
    print("\n" + "=" * 50)
    print("DETECTION RESULT")
    print("=" * 50)
    print(f"File: {result.get('file_name', 'Unknown')}")
    print(f"Type: {result.get('file_type', 'Unknown')}")
    print(f"Prediction: {result.get('prediction', 'Unknown')}")
    print(f"Confidence: {result.get('confidence', 0) * 100:.2f}%")
    
    if 'probabilities' in result:
        print(f"Real probability: {result['probabilities']['real'] * 100:.2f}%")
        print(f"Fake probability: {result['probabilities']['fake'] * 100:.2f}%")
    
    if 'report_path' in result:
        print(f"Report saved to: {result['report_path']}")
    
    print("=" * 50)
