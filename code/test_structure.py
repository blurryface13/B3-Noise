#!/usr/bin/env python3
"""
Minimal smoke test - verifies code structure and imports
Run this after installing requirements.txt
"""
import sys
from pathlib import Path

print("=== DWSF Code Structure Verification ===\n")

required_files = [
    'train.py',
    'embed.py',
    'extract.py',
    'common.py',
    'networks/models/EncoderDecoder.py',
    'networks/models/Encoder.py',
    'networks/models/Decoder.py',
    'networks/models/Discriminator.py',
    'networks/models/Noiser.py',
    'networks/noise_layers/print_proxy.py',
    'networks/noise_layers/identity.py',
    'networks/noise_layers/jpeg.py',
    'networks/noise_layers/combined.py',
    'utils/util.py',
    'utils/dataset.py',
    'requirements.txt'
]

missing = []
for f in required_files:
    if not Path(f).exists():
        missing.append(f)
        print(f"✗ Missing: {f}")
    else:
        print(f"✓ Found: {f}")

if missing:
    print(f"\n✗ {len(missing)} files missing!")
    sys.exit(1)

print(f"\n✓ All {len(required_files)} core files present")
print("\n=== To run full test with PyTorch: ===")
print("1. Install dependencies: pip install -r requirements.txt")
print("2. Run: python test_imports.py")
