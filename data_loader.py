"""Data loading utilities for TTS training."""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import librosa
import soundfile as sf
from config import Config


class CharacterCodec:
    """Convert between characters and indices."""
    
    def __init__(self):
        self.chars = "abcdefghijklmnopqrstuvwxyz0123456789.,!?'\" "
        self.char2idx = {c: i for i, c in enumerate(self.chars)}
        self.idx2char = {i: c for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)
    
    def encode(self, text):
        """Convert text to indices."""
        text = text.lower()
        return [self.char2idx.get(c, 0) for c in text]
    
    def decode(self, indices):
        """Convert indices to text."""
        return ''.join([self.idx2char.get(idx, '') for idx in indices])


class TTSDataset(Dataset):
    """Dataset for TTS training."""
    
    def __init__(self, audio_dir, text_file, sample_rate=22050, max_samples=None):
        self.audio_dir = audio_dir
        self.sample_rate = sample_rate
        self.codec = CharacterCodec()
        
        # Load metadata
        self.samples = []
        if os.path.exists(text_file):
            with open(text_file, 'r') as f:
                for line in f:
                    parts = line.strip().split('|')
                    if len(parts) >= 3:
                        filename = parts[0]
                        # Use normalized text (third field)
                        text = parts[2]
                        # Add .wav extension if not present
                        if not filename.endswith('.wav'):
                            filename = filename + '.wav'
                        self.samples.append((filename, text))
        
        # Limit to max_samples if specified
        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[:max_samples]
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        audio_file, text = self.samples[idx]
        audio_path = os.path.join(self.audio_dir, audio_file)
        
        # Load audio
        try:
            wav, sr = librosa.load(audio_path, sr=self.sample_rate)
            # Normalize audio
            wav = wav / (np.max(np.abs(wav)) + 1e-9)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            wav = np.zeros(self.sample_rate)
        
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=wav,
            sr=self.sample_rate,
            n_fft=Config.N_FFT,
            hop_length=Config.HOP_LENGTH,
            win_length=Config.WIN_LENGTH,
            n_mels=Config.N_MELS,
            fmin=Config.F_MIN,
            fmax=Config.F_MAX
        )
        
        # Convert to dB scale
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec = (mel_spec + 40) / 40  # Normalize to [0, 1]
        
        # Encode text
        text_indices = self.codec.encode(text)
        
        return {
            'text': torch.tensor(text_indices, dtype=torch.long),
            'mel': torch.tensor(mel_spec.T, dtype=torch.float32),  # (seq_len, n_mels)
            'text_str': text,
            'audio_path': audio_path
        }


def collate_fn(batch):
    """Custom collate function for padding sequences."""
    # Pad text sequences
    text_lengths = [len(item['text']) for item in batch]
    max_text_len = max(text_lengths)
    
    texts = torch.zeros(len(batch), max_text_len, dtype=torch.long)
    for i, item in enumerate(batch):
        texts[i, :len(item['text'])] = item['text']
    
    # Pad mel sequences
    mel_lengths = [item['mel'].size(0) for item in batch]
    max_mel_len = max(mel_lengths)
    
    mels = torch.zeros(len(batch), max_mel_len, batch[0]['mel'].size(-1), dtype=torch.float32)
    for i, item in enumerate(batch):
        mels[i, :item['mel'].size(0)] = item['mel']
    
    return {
        'text': texts,
        'mel': mels,
        'text_lengths': torch.tensor(text_lengths),
        'mel_lengths': torch.tensor(mel_lengths),
        'text_str': [item['text_str'] for item in batch]
    }


def create_dummy_dataset(output_dir, num_samples=10):
    """Create dummy dataset for testing."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Sample texts
    texts = [
        "hello world",
        "welcome to text to speech",
        "this is a test",
        "pytorch is awesome",
        "machine learning rocks",
        "neural networks are powerful",
        "deep learning is cool",
        "artificial intelligence",
        "computer vision",
        "natural language processing"
    ]
    
    metadata = []
    for i in range(num_samples):
        # Generate dummy audio (white noise)
        duration = 2  # seconds
        sr = Config.SAMPLE_RATE
        audio = np.random.randn(sr * duration).astype(np.float32) * 0.1
        
        filename = f"sample_{i:04d}.wav"
        filepath = os.path.join(output_dir, filename)
        sf.write(filepath, audio, sr)
        
        text = texts[i % len(texts)]
        metadata.append(f"{filename}|{text}")
    
    # Write metadata file
    metadata_file = os.path.join(output_dir, "metadata.csv")
    with open(metadata_file, 'w') as f:
        f.write('\n'.join(metadata))
    
    print(f"Created dummy dataset with {num_samples} samples in {output_dir}")
    return metadata_file


def get_data_loader(audio_dir, metadata_file, batch_size=32, shuffle=True, num_workers=0, max_samples=None):
    """Create data loader for training.
    
    Args:
        max_samples: Limit number of samples to use (None = use all)
    """
    dataset = TTSDataset(audio_dir, metadata_file, max_samples=max_samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers
    )
    return loader
