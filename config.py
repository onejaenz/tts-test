"""Configuration for TTS model and training."""

class Config:
    # Audio parameters
    SAMPLE_RATE = 22050
    N_MELS = 80
    N_FFT = 1024
    HOP_LENGTH = 256
    WIN_LENGTH = 1024
    F_MIN = 40
    F_MAX = 7600
    
    # Model parameters
    ENCODER_HIDDEN = 256
    DECODER_HIDDEN = 256
    POSTNET_HIDDEN = 512
    NUM_MELS = 80
    NUM_FREQ = 513
    
    # Training parameters
    LEARNING_RATE = 1e-3
    BATCH_SIZE = 32
    NUM_EPOCHS = 50 
    GRAD_CLIP_THRESHOLD = 1.0
    MAX_SAMPLES = 50  # Limit training samples (None = use all)
    
    # Data paths
    DATA_PATH = "./data"
    CHECKPOINT_PATH = "./checkpoints"
    OUTPUT_PATH = "./output"
    
    # Device
    DEVICE = "cuda"  # or "cpu"
