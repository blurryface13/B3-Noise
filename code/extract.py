import os, sys, glob, argparse
import numpy as np
import torch
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wm_common as C
from utils.util import setup_seed
from networks.noise_layers.identity import Identity
from networks.noise_layers.gaussian_noise import RandomGN
from networks.noise_layers.gaussian_filter import RandomGF
from networks.noise_layers.jpeg import RandomJpegTest, RandomJpegSS
from networks.noise_layers.combined import Combined, Joint
from networks.noise_layers.print_proxy_v3 import (
    RandomPoisson, RandomCSBDistortion, RandomHalftoneScale, RandomPrintFull)
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
def load_img(path, size=None):
    img = Image.open(path).convert('RGB')
    if size is not None:
        img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return (t - 0.5) / 0.5
def build_noise(spec):
    layer = eval(spec)
    if hasattr(layer, 'to'):
        layer = layer.to(C.DEV)
    return layer
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--epoch', default='best')
    ap.add_argument('--msg_json', required=True, help='wm_embed 产出的 messages.json')
    ap.add_argument('--mode', choices=['noise', 'folder'], required=True)
    ap.add_argument('--enc_dir', help='[noise模式] 编码图目录')
    ap.add_argument('--captured_dir', help='[folder模式] 真实采集图目录')
    ap.add_argument('--noise', default='Identity()', help='[noise模式] noise layer 表达式')
    ap.add_argument('--seed', type=int, default=100)
    args = ap.parse_args()
    setup_seed(args.seed)
    _, dec = C.load_models(args.run, args.epoch)
    msgs, meta = C.load_messages(args.msg_json)
    src_dir = args.enc_dir if args.mode == 'noise' else args.captured_dir
    assert src_dir, '需要 --enc_dir (noise) 或 --captured_dir (folder)'
    noiser = build_noise(args.noise) if args.mode == 'noise' else None
    found = []
    for p in sorted(glob.glob(os.path.join(src_dir, '*'))):
        if not p.lower().endswith(IMG_EXT):
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in msgs:
            found.append((stem, p))
    n_total = len(msgs)
    n_eval = len(found)
    assert n_eval > 0, f'{src_dir} 中没有与 messages.json 匹配的图（按文件名 stem）'
    accs, crc_flags = [], []
    use_crc = meta.get('use_crc', False)
    for stem, p in found:
        img = load_img(p).to(C.DEV)
        if args.mode == 'noise':
            img = C.quant(img)
            img = noiser([img, img])
        prob = C.decode_block(dec, img)
        bits = C.to_bits(prob)
        accs.append(C.bit_acc(msgs[stem], bits))
        if use_crc:
            crc_flags.append(1 if C.crc_pass(bits) else 0)
    print(f'\n=== extract [{args.mode}]  run={os.path.basename(args.run.rstrip("/"))}@{args.epoch} ===')
    if args.mode == 'noise':
        print(f'noise      : {args.noise}')
    print(f'evaluated  : {n_eval}/{n_total} 张（文件夹∩messages.json）')
    print(f'bit_acc    : {100*np.mean(accs):.2f}%   (min {100*np.min(accs):.1f} / '
          f'max {100*np.max(accs):.1f})')
    if use_crc:
        print(f'CRC-pass   : {100*np.mean(crc_flags):.2f}%   '
              f'({int(np.sum(crc_flags))}/{n_eval} 条整条消息无误)')
    else:
        print('CRC-pass   : (嵌入时未启用 CRC)')
if __name__ == '__main__':
    main()