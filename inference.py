"""Inference script for testing TTS model."""

import os
import torch
import numpy as np
import soundfile as sf
import librosa
from config import Config
from data_loader import CharacterCodec
from models.tts_model import TTSModel


class TTSInference:
    """Inference engine for TTS model."""
    
    def __init__(self, checkpoint_path, device=None):
        """Initialize inference engine."""
        print(f"\n{'='*60}")
        print(f"[STATUS] Initializing TTS Inference")
        print(f"{'='*60}")
        
        if device is None:
            self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        print(f"[INFO] Device: {self.device}")
        if "cuda" in str(self.device):
            print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        
        self.codec = CharacterCodec()
        print(f"[INFO] Vocabulary size: {self.codec.vocab_size}")
        
        # Display inference config
        print(f"\n{'─'*60}")
        print(f"[CONFIG] Inference Configuration:")
        print(f"{'─'*60}")
        print(f"[CONFIG] ENCODER_HIDDEN:       {Config.ENCODER_HIDDEN}")
        print(f"[CONFIG] N_MELS:               {Config.N_MELS}")
        print(f"[CONFIG] SAMPLE_RATE:          {Config.SAMPLE_RATE}")
        print(f"[CONFIG] N_FFT:                {Config.N_FFT}")
        print(f"[CONFIG] HOP_LENGTH:           {Config.HOP_LENGTH}")
        print(f"[CONFIG] OUTPUT_PATH:          {Config.OUTPUT_PATH}")
        print(f"{'─'*60}\n")
        
        # Load model
        print(f"[STATUS] Creating model...")
        self.model = TTSModel(
            vocab_size=self.codec.vocab_size,
            hidden_dim=Config.ENCODER_HIDDEN,
            num_mels=Config.N_MELS
        ).to(self.device)
        
        # Load checkpoint
        print(f"[STATUS] Loading checkpoint from {checkpoint_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"[STATUS] ✓ Model loaded successfully!")
        print(f"[INFO] Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"{'='*60}\n")
    
    def text_to_mel(self, text, max_len=None):
        """Convert text to mel spectrogram."""
        # Encode text
        text_indices = self.codec.encode(text)
        text_tensor = torch.tensor([text_indices], dtype=torch.long).to(self.device)
        
        print(f"[INFO] Input text: '{text}'")
        print(f"[INFO] Text length: {len(text_indices)} characters")
        
        with torch.no_grad():
            # Generate mel spectrogram (model will estimate length from text)
            decoder_output, refined_output = self.model(text_tensor, teacher_forcing=False)
        
        mel_spec = refined_output[0].cpu().numpy()  # (seq_len, n_mels)
        print(f"[INFO] Generated mel shape: {mel_spec.shape}")
        
        return mel_spec
    
    def mel_to_audio(self, mel_spec, vocoder='griffin_lim'):
        """Convert mel spectrogram to audio."""
        if vocoder == 'griffin_lim':
            # Reverse normalization
            mel_spec = mel_spec * 40 - 40
            mel_spec = librosa.db_to_power(mel_spec)
            
            # Convert mel to linear spectrogram
            linear_spec = librosa.feature.inverse.mel_to_stft(mel_spec.T, n_fft=Config.N_FFT)
            
            # Griffin-Lim algorithm
            audio = librosa.griffinlim(linear_spec, hop_length=Config.HOP_LENGTH)
        else:
            raise ValueError(f"Unknown vocoder: {vocoder}")
        
        return audio
    
    def synthesize(self, text, output_path=None, vocoder='griffin_lim'):
        """Synthesize speech from text."""
        print(f"\n[STATUS] Synthesizing: '{text}'")
        
        # Text to mel
        mel_spec = self.text_to_mel(text)
        print(f"[INFO] Mel spectrogram shape: {mel_spec.shape}")
        
        # Mel to audio
        print(f"[STATUS] Converting mel to audio (vocoder: {vocoder})...")
        audio = self.mel_to_audio(mel_spec, vocoder)
        print(f"[INFO] Audio shape: {audio.shape}")
        
        # Normalize audio
        audio = audio / (np.max(np.abs(audio)) + 1e-9)
        
        # Save audio if output path provided
        if output_path:
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            sf.write(output_path, audio, Config.SAMPLE_RATE)
            print(f"[SAVE] ✓ Audio saved to {output_path}")
        
        return audio, mel_spec


def test_model(checkpoint_path=None, text_samples=None):
    """Test the model with sample texts."""
    
    if checkpoint_path is None:
        checkpoint_path = os.path.join(Config.CHECKPOINT_PATH, "best_model.pt")
    
    if text_samples is None:
        text_samples = [
            "hello world",
            "welcome to text to speech",
            "pytorch is awesome"
        ]
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"[ERROR] Checkpoint not found at {checkpoint_path}")
        print("[INFO] Please train the model first using train.py")
        return
    
    # Initialize inference engine
    tts = TTSInference(checkpoint_path)
    
    # Create output directory
    os.makedirs(Config.OUTPUT_PATH, exist_ok=True)
    
    # Generate speech for each sample
    print("\n" + "="*60)
    print("[STATUS] TTS Model Batch Testing")
    print("="*60)
    
    successful = 0
    failed = 0
    
    for i, text in enumerate(text_samples):
        output_path = os.path.join(Config.OUTPUT_PATH, f"output_{i:03d}.wav")
        try:
            audio, mel_spec = tts.synthesize(text, output_path)
            print(f"[SUCCESS] ✓ Generated audio for: '{text}'")
            successful += 1
        except Exception as e:
            print(f"[ERROR] ✗ Failed for '{text}': {e}")
            failed += 1
    
    print("\n" + "="*60)
    print(f"[STATUS] Testing completed!")
    print(f"[INFO] Successful: {successful} | Failed: {failed}")
    print(f"[INFO] Output directory: {Config.OUTPUT_PATH}")
    print("="*60 + "\n")


def interactive_mode(checkpoint_path=None):
    """Interactive mode for testing."""
    
    if checkpoint_path is None:
        checkpoint_path = os.path.join(Config.CHECKPOINT_PATH, "best_model.pt")
    
    if not os.path.exists(checkpoint_path):
        print(f"[ERROR] Checkpoint not found at {checkpoint_path}")
        print("[INFO] Please train the model first using train.py")
        return
    
    tts = TTSInference(checkpoint_path)
    os.makedirs(Config.OUTPUT_PATH, exist_ok=True)
    
    print("\n" + "="*60)
    print("[STATUS] TTS Model - Interactive Mode")
    print("="*60)
    print("[INFO] Type your text to synthesize (or 'quit' to exit):")
    print("="*60 + "\n")
    
    counter = 0
    while True:
        text = input("[INPUT] Enter text: ").strip()
        
        if text.lower() == 'quit':
            print("[STATUS] Exiting interactive mode...")
            break
        
        if not text:
            print("[INFO] Please enter some text.")
            continue
        
        output_path = os.path.join(Config.OUTPUT_PATH, f"interactive_{counter:03d}.wav")
        try:
            audio, mel_spec = tts.synthesize(text, output_path)
            print(f"[SUCCESS] ✓ Audio generated successfully!\n")
            counter += 1
        except Exception as e:
            print(f"[ERROR] ✗ Error: {e}\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        interactive_mode()
    else:
        test_model()
