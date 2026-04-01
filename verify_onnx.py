import torch
import torch.nn as nn
import onnxruntime as ort
import numpy as np
import bc_resnet_model
import torchaudio.transforms as T

# Configuration
MODEL_PATH = './train_model/best_horiya2_11.pt'
ONNX_PATH = './train_model/best_horiya2_11.onnx'
SCALE = 2
N_CLASS = 2
SAMPLE_RATE = 16000
WINDOW_SEC = 1

# Pipeline wrapper to match the exported ONNX logic
class WakeWordPipeline(nn.Module):
    def __init__(self, mel_transform, base_model):
        super().__init__()
        self.mel_transform = mel_transform
        self.base_model = base_model

    def forward(self, waveform):
        mel = self.mel_transform(waveform)
        mel_log = (mel + 1e-9).log2().unsqueeze(1)
        return self.base_model(mel_log)

# Load original model and wrap it in the pipeline
print("Loading PyTorch pipeline...")
base_model = bc_resnet_model.BcResNetModel(n_class=N_CLASS, scale=SCALE, use_subspectral=True)
base_model.head_conv = nn.Conv2d(32 * SCALE, N_CLASS, kernel_size=1)
base_model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
base_model.eval()

to_mel = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=1024, f_max=8000, n_mels=40)
pt_pipeline = WakeWordPipeline(to_mel, base_model)
pt_pipeline.eval()

# Load integrated ONNX model
print("Loading integrated ONNX model...")
ort_session = ort.InferenceSession(ONNX_PATH)

# Generate raw audio input
dummy_audio = torch.randn(1, SAMPLE_RATE * WINDOW_SEC)

# Compare inference results between PyTorch pipeline and ONNX
with torch.no_grad():
    pt_output = pt_pipeline(dummy_audio).numpy()

onnx_input = {ort_session.get_inputs()[0].name: dummy_audio.numpy()}
onnx_output = ort_session.run(None, onnx_input)[0]

print(f"\nPyTorch output: {pt_output}")
print(f"ONNX output:    {onnx_output}")

diff = np.abs(pt_output - onnx_output)
max_diff = np.max(diff)
print(f"\nMax difference: {max_diff:.6e}")

if max_diff < 1e-4:
    print("Verification SUCCESS: Integrated pipeline is consistent!")
else:
    print("Verification FAILED: Output difference detected.")
