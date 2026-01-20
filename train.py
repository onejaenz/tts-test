"""Training script for TTS model."""

import os
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
import numpy as np
from config import Config
from data_loader import get_data_loader, create_dummy_dataset, CharacterCodec
from models.tts_model import TTSModel


def train_epoch(model, train_loader, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    loss_fn = nn.MSELoss(reduction='none')
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}", unit="batch")
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move data to device
        text = batch['text'].to(device)
        mel = batch['mel'].to(device)
        mel_lengths = batch['mel_lengths'].to(device)
        
        # Forward pass
        decoder_output, refined_output = model(text, mel, teacher_forcing=True)
        
        # Compute loss with masking for padded frames
        decoder_loss_raw = loss_fn(decoder_output, mel)
        refined_loss_raw = loss_fn(refined_output, mel)
        
        # Create mask for valid frames
        max_len = mel.size(1)
        mask = torch.arange(max_len, device=device).unsqueeze(0) < mel_lengths.unsqueeze(1)
        mask = mask.unsqueeze(-1)  # (batch, seq_len, 1)
        
        # Apply mask to losses
        decoder_loss = (decoder_loss_raw * mask).sum() / mask.sum()
        refined_loss = (refined_loss_raw * mask).sum() / mask.sum()
        total_loss_batch = decoder_loss + refined_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss_batch.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP_THRESHOLD)
        
        optimizer.step()
        
        total_loss += total_loss_batch.item()
        progress_bar.set_postfix({'loss': total_loss_batch.item()})
    
    return total_loss / len(train_loader)


def validate(model, val_loader, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    loss_fn = nn.MSELoss(reduction='none')
    
    with torch.no_grad():
        for batch in val_loader:
            text = batch['text'].to(device)
            mel = batch['mel'].to(device)
            mel_lengths = batch['mel_lengths'].to(device)
            
            decoder_output, refined_output = model(text, mel, teacher_forcing=True)
            
            # Compute loss with masking for padded frames
            decoder_loss_raw = loss_fn(decoder_output, mel)
            refined_loss_raw = loss_fn(refined_output, mel)
            
            # Create mask for valid frames
            max_len = mel.size(1)
            mask = torch.arange(max_len, device=device).unsqueeze(0) < mel_lengths.unsqueeze(1)
            mask = mask.unsqueeze(-1)  # (batch, seq_len, 1)
            
            # Apply mask to losses
            decoder_loss = (decoder_loss_raw * mask).sum() / mask.sum()
            refined_loss = (refined_loss_raw * mask).sum() / mask.sum()
            total_loss += (decoder_loss + refined_loss).item()
    
    return total_loss / len(val_loader)


def train_model(num_epochs=100, batch_size=32, learning_rate=1e-3):
    """Main training loop."""
    
    # Set device
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"[STATUS] TTS Model Training")
    print(f"{'='*60}")
    print(f"[INFO] Device: {device}")
    if "cuda" in str(device):
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Config.MAX_SAMPLES: {Config.MAX_SAMPLES}")
    
    # Display all config parameters
    print(f"\n{'─'*60}")
    print(f"[CONFIG] Training Configuration:")
    print(f"{'─'*60}")
    print(f"[CONFIG] NUM_EPOCHS:           {num_epochs}")
    print(f"[CONFIG] BATCH_SIZE:           {batch_size}")
    print(f"[CONFIG] LEARNING_RATE:        {learning_rate}")
    print(f"[CONFIG] GRAD_CLIP_THRESHOLD:  {Config.GRAD_CLIP_THRESHOLD}")
    print(f"[CONFIG] ENCODER_HIDDEN:       {Config.ENCODER_HIDDEN}")
    print(f"[CONFIG] N_MELS:               {Config.N_MELS}")
    print(f"[CONFIG] DATA_PATH:            {Config.DATA_PATH}")
    print(f"[CONFIG] CHECKPOINT_PATH:      {Config.CHECKPOINT_PATH}")
    print(f"[CONFIG] MAX_SAMPLES:          {Config.MAX_SAMPLES}")
    print(f"{'─'*60}\n")
    
    # Create dummy dataset if needed
    audio_dir = Config.DATA_PATH
    metadata_file = os.path.join(audio_dir, "metadata.csv")
    
    if not os.path.exists(metadata_file):
        print(f"[STATUS] Creating dummy dataset in {audio_dir}...")
        create_dummy_dataset(audio_dir, num_samples=20)
        print(f"[STATUS] ✓ Dummy dataset created")
    else:
        print(f"[STATUS] Found metadata file: {metadata_file}")
    
    # Get character codec to determine vocab size
    codec = CharacterCodec()
    print(f"[INFO] Vocabulary size: {codec.vocab_size}")
    
    # Create data loader
    print(f"[STATUS] Loading data from {audio_dir}...")
    train_loader = get_data_loader(
        audio_dir, 
        metadata_file,
        batch_size=batch_size,
        shuffle=True,
        max_samples=Config.MAX_SAMPLES
    )
    print(f"[STATUS] ✓ Data loaded | Batches: {len(train_loader)} | Batch size: {batch_size}")
    
    # Create model
    print(f"[STATUS] Creating model...")
    model = TTSModel(
        vocab_size=codec.vocab_size,
        hidden_dim=Config.ENCODER_HIDDEN,
        num_mels=Config.N_MELS
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Model parameters: {total_params:,} (trainable: {trainable_params:,})")
    print(f"[STATUS] ✓ Model created and moved to {device}")
    
    # Create optimizer
    optimizer = Adam(model.parameters(), lr=learning_rate)
    print(f"[INFO] Optimizer: Adam | Learning rate: {learning_rate}")
    
    # Create checkpoint directory
    os.makedirs(Config.CHECKPOINT_PATH, exist_ok=True)
    print(f"[INFO] Checkpoint directory: {Config.CHECKPOINT_PATH}")
    
    # Training loop
    best_loss = float('inf')
    
    print(f"[STATUS] Starting training for {num_epochs} epochs...")
    print(f"{'='*60}\n")
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch)
        
        print(f"[EPOCH {epoch:3d}/{num_epochs}] Train Loss: {train_loss:.4f}")
        
        # Save checkpoint
        if train_loss < best_loss:
            best_loss = train_loss
            checkpoint_path = os.path.join(Config.CHECKPOINT_PATH, "best_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_loss,
            }, checkpoint_path)
            print(f"[SAVE] ✓ Best model saved (loss: {train_loss:.4f})")
        
        # Save periodic checkpoint
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(Config.CHECKPOINT_PATH, f"model_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_loss,
            }, checkpoint_path)
            print(f"[SAVE] ✓ Periodic checkpoint saved (epoch {epoch})")
    
    print(f"\n{'='*60}")
    print(f"[STATUS] Training completed!")
    print(f"[INFO] Best loss: {best_loss:.4f}")
    print(f"[INFO] Best model: {os.path.join(Config.CHECKPOINT_PATH, 'best_model.pt')}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    train_model(
        num_epochs=Config.NUM_EPOCHS,
        batch_size=Config.BATCH_SIZE,
        learning_rate=Config.LEARNING_RATE
    )
