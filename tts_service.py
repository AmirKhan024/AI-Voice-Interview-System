"""
TTS Service Module - gTTS (Google Text-to-Speech)
Provides reliable online text-to-speech for interview questions.
"""
import io
import os
import tempfile
from gtts import gTTS

def text_to_speech(text: str) -> bytes:
    """
    Convert text to speech audio bytes (WAV format) using gTTS.
    
    Args:
        text: The text to convert to speech
        
    Returns:
        Audio data as bytes (MP3 format, compatible with browser)
    """
    try:
        # Create gTTS object
        tts = gTTS(text=text, lang='en', slow=False)
        
        # Save to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
            tmp_path = tmp_file.name
            
        tts.save(tmp_path)
        
        # Read the file back
        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
            
        # Clean up
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
            
        return audio_bytes
        
    except Exception as e:
        print(f"Error in gTTS: {e}")
        raise e

def preload_model():
    """No preload needed for gTTS (online service)."""
    pass
