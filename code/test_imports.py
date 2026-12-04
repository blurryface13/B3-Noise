#!/usr/bin/env python3
"""
Full smoke test - requires torch and other dependencies installed
Tests model instantiation and forward passes
"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from networks.models.EncoderDecoder import EncoderDecoder
from networks.models.Discriminator import Discriminator
from networks.models.Noiser import Noise

print("=== DWSF Smoke Test ===\n")
print("✓ Imports successful")

H, W = 128, 128
message_length = 30
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ Device: {device}")

try:
    encoder_decoder = EncoderDecoder(H, W, message_length, noise_layers=[]).to(device)
    discriminator = Discriminator().to(device)
    noiser = Noise([]).to(device)
    print("✓ Models instantiated")
except Exception as e:
    print(f"✗ Model instantiation failed: {e}")
    sys.exit(1)

batch_size = 2
dummy_image = torch.randn(batch_size, 3, 256, 256).to(device)
dummy_message = torch.randint(0, 2, (batch_size, message_length)).float().to(device)
print(f"✓ Input shapes: image {dummy_image.shape}, message {dummy_message.shape}")

try:
    with torch.no_grad():
        encoded_image, noised_image, decoded_message = encoder_decoder(dummy_image, dummy_message)
        print(f"✓ Forward pass successful")
        print(f"  - Encoded: {encoded_image.shape}")
        print(f"  - Noised: {noised_image.shape}")
        print(f"  - Decoded: {decoded_message.shape}")
except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    sys.exit(1)

try:
    with torch.no_grad():
        disc_output = discriminator(encoded_image)
        print(f"✓ Discriminator pass successful: {disc_output.shape}")
except Exception as e:
    print(f"✗ Discriminator failed: {e}")
    sys.exit(1)

print("\n✓ All smoke tests passed!")
print("  Models can be instantiated and forward passes work correctly.")
print("  Ready for training with actual COCO dataset.")
