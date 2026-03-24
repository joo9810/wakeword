import torch
import torch.nn as nn
import bc_resnet_model
import torchaudio.transforms as T
import onnx
import os

# Configuration for model and paths
MODEL_PATH = './train_model/best_horiya2_11.pt'
ONNX_PATH = './train_model/best_horiya2_11.onnx'
SCALE = 2
N_CLASS = 2
SAMPLE_RATE = 16000
WINDOW_SEC = 1

# Pipeline wrapper to include pre-processing in the ONNX graph
class WakeWordPipeline(nn.Module):
    def __init__(self, mel_transform, base_model):
        super().__init__()
        self.mel_transform = mel_transform
        self.base_model = base_model

    def forward(self, waveform):
        # Apply mel-spectrogram and log transformation
        mel = self.mel_transform(waveform)
        mel_log = (mel + 1e-9).log2().unsqueeze(1) # Shape: (B, 1, F, T)
        return self.base_model(mel_log)

# Initialize model architecture matching the trained checkpoint
print(f"Loading PyTorch model from {MODEL_PATH}...")
model = bc_resnet_model.BcResNetModel(
    n_class=N_CLASS,
    scale=SCALE,
    use_subspectral=True
)
# Update head layer for 2-class wakeword detection
model.head_conv = nn.Conv2d(32 * SCALE, N_CLASS, kernel_size=1)
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

# Prepare Mel-Spectrogram transform
to_mel = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    f_max=8000,
    n_mels=40
)

# Instantiate the pipeline with pre-processing
pipeline = WakeWordPipeline(to_mel, model)
pipeline.eval()

# Dummy raw audio input for export
dummy_audio = torch.randn(1, SAMPLE_RATE * WINDOW_SEC)

# Export integrated pipeline to ONNX with dynamic time axis for raw audio
print(f"Exporting integrated pipeline to ONNX at {ONNX_PATH}...")
torch.onnx.export(
    pipeline,
    dummy_audio,
    ONNX_PATH,
    export_params=True,
    opset_version=15,
    do_constant_folding=True,
    input_names=['audio_input'],
    output_names=['output'],
    dynamic_axes={'audio_input': {1: 'time'}}
)

# Combine external weights into a single ONNX file
if os.path.exists(ONNX_PATH + ".data"):
    print("Merging external data into single ONNX file...")
    combined_model = onnx.load(ONNX_PATH)
    onnx.save_model(combined_model, ONNX_PATH, save_as_external_data=False)
    os.remove(ONNX_PATH + ".data")

print("Conversion and merging successful!")
