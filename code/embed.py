import os, sys, glob, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wm_common as C
from utils.util import setup_seed
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
def load_cover(path, size):
    img = Image.open(path).convert('RGB').resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return (t - 0.5) / 0.5
def save_img(t, path):
    t = ((t.clamp(-1, 1) + 1) * 0.5).squeeze(0).permute(1, 2, 0).cpu().numpy()
    Image.fromarray((t * 255).round().astype(np.uint8)).save(path)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cover_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--run', required=True, help='run dir，含 pth/encoder_*.pth')
    ap.add_argument('--epoch', default='best')
    ap.add_argument('--embed_size', type=int, default=128)
    ap.add_argument('--residual_clip', type=float, default=None,
                    help='可选残差幅度上限(如0.2)；默认不裁剪，保留模型嵌入强度')
    ap.add_argument('--no_crc', action='store_true', help='不使用 CRC8（纯 30bit 随机）')
    ap.add_argument('--limit', type=int, default=0, help='只处理前 N 张(0=全部)')
    ap.add_argument('--seed', type=int, default=100)
    args = ap.parse_args()
    setup_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    use_crc = not args.no_crc
    os.makedirs(args.out_dir, exist_ok=True)
    enc, _ = C.load_models(args.run, args.epoch)
    files = sorted([p for p in glob.glob(os.path.join(args.cover_dir, '*'))
                    if p.lower().endswith(IMG_EXT)])
    if args.limit > 0:
        files = files[:args.limit]
    assert files, f'no images in {args.cover_dir}'
    msg_map = {}
    psnrs = []
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        cover = load_cover(p, args.embed_size).to(C.DEV)
        msg = C.make_message(use_crc=use_crc, rng=rng)
        enc_img = C.embed_block(enc, cover, msg, embed_size=args.embed_size,
                                residual_clip=args.residual_clip)
        save_img(enc_img, os.path.join(args.out_dir, f'{stem}.png'))
        msg_map[stem] = msg
        mse = F.mse_loss(enc_img.clamp(-1, 1), cover).item()
        psnrs.append(10 * np.log10(4.0 / max(mse, 1e-12)))
    meta = {
        'run': args.run, 'epoch': args.epoch, 'embed_size': args.embed_size,
        'use_crc': use_crc, 'payload_bits': C.PAYLOAD if use_crc else C.ML,
        'message_length': C.ML, 'seed': args.seed, 'count': len(files),
    }
    C.save_messages(os.path.join(args.out_dir, 'messages.json'), msg_map, meta)
    print(f'[embed] {len(files)} 张 → {args.out_dir}')
    print(f'[embed] embed_size={args.embed_size}  use_crc={use_crc}  '
          f'mean PSNR(enc vs cover)={np.mean(psnrs):.2f} dB')
    print(f'[embed] messages.json 已保存（按文件名 stem 存储，{len(msg_map)} 条）')
if __name__ == '__main__':
    main()