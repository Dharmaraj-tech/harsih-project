"""
Security utilities for file validation and sanitization.
"""

import os
try:
    import magic
    MAGIC_AVAILABLE = True
except ImportError:
    MAGIC_AVAILABLE = False
from pathlib import Path
from typing import Tuple, Optional
import hashlib
from loguru import logger
from datetime import datetime
import json


class FileValidator:
    """Validates and sanitizes uploaded files."""
    
    # Allowed file extensions and MIME types
    ALLOWED_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}
    ALLOWED_AUDIO_EXTENSIONS = {'.wav', '.mp3', '.m4a'}
    
    ALLOWED_VIDEO_MIMES = {
        'video/mp4',
        'video/x-msvideo',
        'video/quicktime',
        'video/x-matroska'
    }
    
    ALLOWED_AUDIO_MIMES = {
        'audio/wav',
        'audio/x-wav',
        'audio/mpeg',
        'audio/mp4'
    }
    
    # Maximum file sizes (in bytes)
    MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100 MB
    MAX_AUDIO_SIZE = 50 * 1024 * 1024   # 50 MB
    
    def __init__(self):
        """Initialize validator."""
        logger.info("FileValidator initialized")
    
    def validate_file(
        self,
        file_path: str,
        expected_type: Optional[str] = None
    ) -> Tuple[bool, str]:
        """
        Validate uploaded file.
        
        Args:
            file_path: Path to file
            expected_type: Expected file type ('video' or 'audio')
            
        Returns:
            Tuple of (is_valid, message)
        """
        file_path = Path(file_path)
        
        # Check if file exists
        if not file_path.exists():
            return False, "File does not exist"
        
        # Check file extension
        ext = file_path.suffix.lower()
        
        if expected_type == 'video':
            if ext not in self.ALLOWED_VIDEO_EXTENSIONS:
                return False, f"Invalid video extension: {ext}"
        elif expected_type == 'audio':
            if ext not in self.ALLOWED_AUDIO_EXTENSIONS:
                return False, f"Invalid audio extension: {ext}"
        else:
            # Auto-detect
            if ext not in self.ALLOWED_VIDEO_EXTENSIONS and ext not in self.ALLOWED_AUDIO_EXTENSIONS:
                return False, f"Unsupported file extension: {ext}"
        
        # Check file size
        file_size = file_path.stat().st_size
        
        if ext in self.ALLOWED_VIDEO_EXTENSIONS:
            if file_size > self.MAX_VIDEO_SIZE:
                return False, f"Video file too large: {file_size / 1024 / 1024:.2f} MB (max: 100 MB)"
            max_size = self.MAX_VIDEO_SIZE
        else:
            if file_size > self.MAX_AUDIO_SIZE:
                return False, f"Audio file too large: {file_size / 1024 / 1024:.2f} MB (max: 50 MB)"
            max_size = self.MAX_AUDIO_SIZE
        
        if file_size == 0:
            return False, "File is empty"
        
        # Validate MIME type (if magic is available)
        if MAGIC_AVAILABLE:
            try:
                mime = magic.from_file(str(file_path), mime=True)
                
                if ext in self.ALLOWED_VIDEO_EXTENSIONS:
                    if mime not in self.ALLOWED_VIDEO_MIMES:
                        logger.warning(f"MIME type mismatch: {mime} for {ext}")
                        # Don't reject, just warn (some systems report different MIME types)
                elif ext in self.ALLOWED_AUDIO_EXTENSIONS:
                    if mime not in self.ALLOWED_AUDIO_MIMES:
                        logger.warning(f"MIME type mismatch: {mime} for {ext}")
            except Exception as e:
                logger.warning(f"Could not validate MIME type: {str(e)}")
        else:
            logger.debug("python-magic not available, skipping MIME type validation")
        
        logger.info(f"File validated: {file_path.name} ({file_size / 1024:.2f} KB)")
        
        return True, "File is valid"
    
    def sanitize_filename(self, filename: str) -> str:
        """
        Sanitize filename to prevent directory traversal and other attacks.
        
        Args:
            filename: Original filename
            
        Returns:
            Sanitized filename
        """
        # Remove path components
        filename = os.path.basename(filename)
        
        # Remove potentially dangerous characters
        dangerous_chars = '<>:"|?*\\/\0'
        for char in dangerous_chars:
            filename = filename.replace(char, '_')
        
        # Limit length
        name, ext = os.path.splitext(filename)
        if len(name) > 200:
            name = name[:200]
        
        sanitized = name + ext
        
        logger.debug(f"Sanitized filename: {filename} -> {sanitized}")
        
        return sanitized
    
    def get_file_hash(self, file_path: str) -> str:
        """
        Calculate SHA256 hash of file.
        
        Args:
            file_path: Path to file
            
        Returns:
            Hex digest of file hash
        """
        sha256_hash = hashlib.sha256()
        
        with open(file_path, 'rb') as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        
        return sha256_hash.hexdigest()


class ActivityLogger:
    """Logs all detection activities securely."""
    
    def __init__(self, log_dir: str = 'logs'):
        """
        Initialize activity logger.
        
        Args:
            log_dir: Directory to store logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = self.log_dir / 'activity.log'
        
        logger.info(f"ActivityLogger initialized: {self.log_file}")
    
    def log_upload(
        self,
        filename: str,
        file_size: int,
        file_hash: str,
        user_ip: Optional[str] = None
    ):
        """Log file upload event."""
        event = {
            'timestamp': datetime.now().isoformat(),
            'event_type': 'upload',
            'filename': filename,
            'file_size': file_size,
            'file_hash': file_hash,
            'user_ip': user_ip or 'unknown'
        }
        
        self._write_log(event)
    
    def log_prediction(
        self,
        filename: str,
        file_hash: str,
        prediction: str,
        confidence: float,
        processing_time: float,
        user_ip: Optional[str] = None
    ):
        """Log prediction event."""
        event = {
            'timestamp': datetime.now().isoformat(),
            'event_type': 'prediction',
            'filename': filename,
            'file_hash': file_hash,
            'prediction': prediction,
            'confidence': confidence,
            'processing_time': processing_time,
            'user_ip': user_ip or 'unknown'
        }
        
        self._write_log(event)
    
    def log_error(
        self,
        error_type: str,
        error_message: str,
        filename: Optional[str] = None,
        user_ip: Optional[str] = None
    ):
        """Log error event."""
        event = {
            'timestamp': datetime.now().isoformat(),
            'event_type': 'error',
            'error_type': error_type,
            'error_message': error_message,
            'filename': filename,
            'user_ip': user_ip or 'unknown'
        }
        
        self._write_log(event)
    
    def _write_log(self, event: dict):
        """Write log entry to file."""
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(event) + '\n')
            
            logger.debug(f"Logged event: {event['event_type']}")
            
        except Exception as e:
            logger.error(f"Failed to write log: {str(e)}")
    
    def get_recent_logs(self, n: int = 100) -> list:
        """
        Get recent log entries.
        
        Args:
            n: Number of recent entries to retrieve
            
        Returns:
            List of log entries
        """
        if not self.log_file.exists():
            return []
        
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Get last n lines
            recent_lines = lines[-n:] if len(lines) > n else lines
            
            logs = []
            for line in recent_lines:
                try:
                    logs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            
            return logs
            
        except Exception as e:
            logger.error(f"Failed to read logs: {str(e)}")
            return []


def cleanup_old_files(directory: str, max_age_hours: int = 24):
    """
    Clean up old files from directory.
    
    Args:
        directory: Directory to clean
        max_age_hours: Maximum file age in hours
    """
    directory = Path(directory)
    
    if not directory.exists():
        return
    
    now = datetime.now()
    deleted_count = 0
    
    for file_path in directory.iterdir():
        if file_path.is_file():
            # Get file modification time
            mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
            age_hours = (now - mtime).total_seconds() / 3600
            
            if age_hours > max_age_hours:
                try:
                    file_path.unlink()
                    deleted_count += 1
                    logger.debug(f"Deleted old file: {file_path.name}")
                except Exception as e:
                    logger.error(f"Failed to delete {file_path}: {str(e)}")
    
    if deleted_count > 0:
        logger.info(f"Cleaned up {deleted_count} old files from {directory}")


# Global instances
file_validator = FileValidator()
activity_logger = ActivityLogger()
