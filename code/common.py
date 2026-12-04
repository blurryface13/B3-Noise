import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from networks.models.Encoder import Encoder
from networks.models.Decoder import Decoder
from utils.crc import crc as _crc8
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
H = W = 128
ML = 30
CRC_BITS = 8
PAYLOAD = ML - CRC_BITS
def load_models(run_dir, epoch='best', encoder_blocks=4):
    enc = Encoder(H=H, W=W, message_length=ML, encoder_blocks=encoder_blocks).to(DEV).eval()
    dec = Decoder(message_length=ML).to(DEV).eval()
    enc.load_state_dict(torch.load(f'{run_dir}/pth/encoder_{epoch}.pth', map_location='cpu'))
    dec.load_state_dict(torch.load(f'{run_dir}/pth/decoder_{epoch}.pth', map_location='cpu'))
    return enc, dec
def quant(x):
    x = torch.clamp((x + 1) * 127.5, 0, 255).int()
    return (x / 255. - 0.5) / 0.5
def make_message(use_crc=True, rng=None):
    r = rng if rng is not None else np.random
    if use_crc:
        payload = r.choice([0, 1], (1, PAYLOAD)).astype(int)
        full = _crc8(payload, 'encode')
        return full[0].astype(int)
    return r.choice([0, 1], (ML,)).astype(int)
def crc_pass(bits30):
    arr = np.asarray(bits30, dtype=int).reshape(1, ML)
    arr[arr != 0] = 1
    return _crc8(arr, 'decode') == 1
@torch.no_grad()
def embed_block(encoder, cover_s, msg, embed_size=128, residual_clip=None):
    m = torch.tensor(msg, dtype=torch.float32, device=cover_s.device).view(1, ML)
    img128 = cover_s if embed_size == 128 else \
        F.interpolate(cover_s, (128, 128), mode='bicubic', align_corners=False)
    enc128 = torch.clamp(encoder(img128, m), -1, 1)
    res128 = enc128 - img128
    if embed_size == 128:
        res_s = res128
    else:
        res_s = F.interpolate(res128, (embed_size, embed_size), mode='bicubic', align_corners=False)
    if residual_clip is not None:
        res_s = torch.clamp(res_s, -residual_clip, residual_clip)
    return torch.clamp(cover_s + res_s, -1, 1)
@torch.no_grad()
def decode_block(decoder, img_s):
    if img_s.shape[-1] != 128 or img_s.shape[-2] != 128:
        img_s = F.interpolate(img_s, (128, 128), mode='bicubic', align_corners=False)
    return decoder(img_s)
def to_bits(prob_msg):
    return (prob_msg.detach().cpu().numpy().reshape(-1) > 0.5).astype(int)
def bit_acc(msg_true, bits_pred):
    a = np.asarray(msg_true, dtype=int).reshape(-1)
    b = np.asarray(bits_pred, dtype=int).reshape(-1)
    return float((a == b).mean())
def save_messages(path, msg_map, meta=None):
    obj = {'meta': meta or {}, 'messages': {k: list(map(int, v)) for k, v in msg_map.items()}}
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
def load_messages(path):
    with open(path) as f:
        obj = json.load(f)
    msgs = {k: np.array(v, dtype=int) for k, v in obj['messages'].items()}
    return msgs, obj.get('meta', {})