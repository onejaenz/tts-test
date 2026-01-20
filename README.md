# Custom TTS System with PyTorch

A complete Text-to-Speech (TTS) system built with PyTorch, featuring a custom voice model with encoder-decoder architecture.

## Features

- **Custom Voice Model**: Encoder-Decoder architecture with attention mechanism
- **Spectrogram Generation**: Mel-spectrogram based acoustic modeling
- **PostNet Refinement**: Improves spectrogram quality
- **Griffin-Lim Vocoder**: Converts spectrograms to audio
- **Training Pipeline**: Complete training loop with checkpointing
- **Inference Engine**: Easy-to-use interface for speech synthesis
- **Interactive Mode**: Real-time text-to-speech testing

## Project Structure

```
tts-test/
├── data/                 # Audio data and metadata
├── models/              # Model definitions
├── checkpoints/         # Saved model checkpoints
├── output/             # Generated audio outputs
├── config.py           # Configuration settings
├── data_loader.py      # Data loading utilities
├── models/
│   └── tts_model.py    # TTS model architecture
├── train.py            # Training script
├── inference.py        # Inference script
└── requirements.txt    # Dependencies
```

## Installation

1. Clone or navigate to the project directory:
```bash
cd /home/onejae/tts-test
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Your Data

Your training data should have:
- WAV audio files in `data/` directory
- A `metadata.txt` file with format: `filename|text`

Example metadata.txt:
```
sample_001.wav|hello world
sample_002.wav|welcome to text to speech
sample_003.wav|pytorch is awesome
```

For testing, the system can generate dummy data automatically.

### 2. Train the Model

```bash
python train.py
```

Training parameters can be modified in `config.py`:
- `NUM_EPOCHS`: Number of training epochs (default: 100)
- `BATCH_SIZE`: Batch size (default: 32)
- `LEARNING_RATE`: Learning rate (default: 1e-3)

Checkpoints are automatically saved to `checkpoints/` directory.

### 3. Test the Model

#### Batch Testing
```bash
python inference.py
```

This will generate audio for predefined test sentences.

#### Interactive Mode
```bash
python inference.py interactive
```

This opens an interactive prompt where you can type text and generate speech in real-time.

## Model Architecture

### Encoder
- Character embedding layer
- Bidirectional LSTM
- Linear projection to hidden dimension

### Decoder
- LSTM-based spectrogram prediction
- Attention mechanism over encoder outputs
- Mel-spectrogram generation

### PostNet
- 5-layer convolutional network
- Batch normalization and dropout
- Residual connection for refinement

### Vocoder
- Griffin-Lim algorithm for mel-to-audio conversion

## Configuration

Edit `config.py` to customize:

**Audio Parameters:**
- `SAMPLE_RATE`: Audio sample rate (22050 Hz)
- `N_MELS`: Number of mel frequency bins (80)
- `N_FFT`: FFT window size (1024)

**Model Parameters:**
- `ENCODER_HIDDEN`: Encoder hidden dimension (256)
- `DECODER_HIDDEN`: Decoder hidden dimension (256)
- `NUM_MELS`: Number of mel bins (80)

**Training Parameters:**
- `LEARNING_RATE`: Learning rate (0.001)
- `BATCH_SIZE`: Batch size (32)
- `NUM_EPOCHS`: Number of epochs (100)

## Output

Generated audio files are saved to `output/` directory as WAV files.

## Tips for Better Results

1. **Dataset Quality**: Use clean, high-quality audio recordings
2. **Consistent Voice**: Keep the same speaker throughout training data
3. **Text Diversity**: Include diverse text samples in training
4. **Longer Training**: Increase `NUM_EPOCHS` for better quality
5. **Data Augmentation**: Consider adding audio augmentation techniques
6. **Hyperparameter Tuning**: Experiment with learning rate and batch size

## Future Improvements

- Add WaveGlow/WaveNet vocoders for better audio quality
- Implement multi-speaker support
- Add phoneme-based encoding
- Include FastSpeech2 architecture
- Add emotion/prosody control
- Implement data augmentation techniques

## Requirements

- Python 3.8+
- PyTorch 2.0+
- librosa (audio processing)
- soundfile (WAV I/O)
- numpy, scipy, matplotlib

## License

This project is provided as-is for educational purposes.
