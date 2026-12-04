import time
import kornia
import lpips
from argparse import ArgumentParser
from networks.models.EncoderDecoder import EncoderDecoder
from networks.models.Discriminator import Discriminator
from networks.models.Noiser import Noise
from utils.util import setup_seed, save_overview_image, decoded_message_error_rate_message_batch,  decoded_message_error_rate_bit_batch
from utils.dataset import *
setup_seed(100)
if __name__ == '__main__':
    parser = ArgumentParser(description='Running code')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--train_dataset_path', type=str, default='./')
    parser.add_argument('--val_dataset_path', type=str, default='./')
    parser.add_argument('--save_path', type=str, default='./')
    parser.add_argument('--geom', type=str, default='none', choices=['none', 'light'],
                        help="geometric attacks: none, or light (mild crop/resize/rotate)")
    parser.add_argument('--encode_weight', type=float, default=0.4,
                        help="image-fidelity weight (raise to recover PSNR)")
    parser.add_argument('--lpips_weight', type=float, default=0.0,
                        help="perceptual (LPIPS) loss weight; 0 disables (start small, e.g. 0.05)")
    parser.add_argument('--lpips_net', type=str, default='alex', choices=['alex', 'vgg'],
                        help="LPIPS backbone")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr_min', type=float, default=1e-5,
                        help="cosine-decay floor LR (stabilizes late training)")
    parser.add_argument('--dis_floor', type=float, default=0.1,
                        help="anneal dis_weight to dis_floor*base over the last 40%% of epochs")
    parser.add_argument('--dis_weight', type=float, default=1e-3,
                        help="base adversarial (PatchGAN) loss weight")
    parser.add_argument('--pretrained_encoder', type=str, default=None,
                        help="path to encoder .pth to resume from")
    parser.add_argument('--pretrained_decoder', type=str, default=None,
                        help="path to decoder .pth to resume from")
    parser.add_argument('--pretrained_discriminator', type=str, default=None,
                        help="path to discriminator .pth to resume from")
    args = parser.parse_args()
    H = 128
    W = 128
    message_length = 30
    batch_size = args.batch_size
    save_pth_path = args.save_path + '/pth/'
    save_image_path = args.save_path + '/image/'
    if os.path.exists(save_pth_path) == False:
        os.makedirs(save_pth_path)
    if os.path.exists(save_image_path) == False:
        os.makedirs(save_image_path)
    device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.RandomCrop((H, W), pad_if_needed=True, padding_mode='reflect'),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
    train_dataset_path = args.train_dataset_path
    val_dataset_path = args.val_dataset_path
    train_dataset = EdDataset(train_dataset_path, transform)
    val_dataset = EdDataset(val_dataset_path, transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
    from networks.noise_layers.print_proxy_v3 import (
        RandomPoisson, RandomPrintFull)
    _base_tr = ("Identity(), RandomJpegSS(50,100,padding=True), "
                "RandomGN(3,10), RandomGN(10,20), "
                "RandomPoisson(), RandomPrintFull()")
    _base_va = ("Identity(), RandomJpegTest(50,100), "
                "RandomGN(3,10), RandomGN(10,20), "
                "RandomPoisson(), RandomPrintFull()")
    _geom = "" if args.geom == 'none' else \
        ", RandomCrop(0.85,1,target_size=128), RandomResize(0.8,1.25,target_size=128), RandomRotate(10)"
    train_noise_layer = [f"Combined([{_base_tr}{_geom}])"]
    val_noise_layer = [f"Combined([{_base_va}{_geom}])"]
    print(f"[noise] geom={args.geom}  encode_weight={args.encode_weight}")
    print("[noise] train:", train_noise_layer[0])
    encoder_decoder = EncoderDecoder(H=H, W=W, message_length=message_length, noise_layers=train_noise_layer)
    discriminator = Discriminator()
    val_noiser = Noise(val_noise_layer)
    encoder_decoder.to(device)
    discriminator.to(device)
    val_noiser.to(device)
    if args.pretrained_encoder:
        encoder_decoder.encoder.load_state_dict(torch.load(args.pretrained_encoder, map_location=device))
        print(f"[resume] encoder  ← {args.pretrained_encoder}")
    if args.pretrained_decoder:
        encoder_decoder.decoder.load_state_dict(torch.load(args.pretrained_decoder, map_location=device))
        print(f"[resume] decoder  ← {args.pretrained_decoder}")
    if args.pretrained_discriminator:
        discriminator.load_state_dict(torch.load(args.pretrained_discriminator, map_location=device))
        print(f"[resume] disc     ← {args.pretrained_discriminator}")
    EPOCHS = args.epochs
    optimizer = torch.optim.AdamW(encoder_decoder.parameters(), lr=args.lr)
    optimizer_dis = torch.optim.AdamW(discriminator.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=args.lr_min)
    sched_dis = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dis, T_max=EPOCHS, eta_min=args.lr_min)
    mseloss = torch.nn.MSELoss().to(device)
    binaryloss = torch.nn.BCEWithLogitsLoss().to(device)
    ssim_loss = kornia.losses.MS_SSIMLoss(data_range=2, alpha=0.5).to(device)
    lpips_weight = args.lpips_weight
    lpips_fn = None
    if lpips_weight > 0:
        lpips_fn = lpips.LPIPS(net=args.lpips_net, verbose=False).to(device)
        for p in lpips_fn.parameters():
            p.requires_grad_(False)
        lpips_fn.eval()
    print(f"[loss] lpips_weight={lpips_weight}" + (f" net={args.lpips_net}" if lpips_weight > 0 else " (disabled)"))
    min_loss = 1000000
    dis_weight_base = args.dis_weight
    def dis_w(ep):
        t0 = int(0.6 * EPOCHS)
        if ep < t0:
            return dis_weight_base
        frac = (ep - t0) / max(1, EPOCHS - t0)
        return dis_weight_base * (1.0 - (1.0 - args.dis_floor) * frac)
    encode_weight = args.encode_weight
    decode_weight = 1
    best_epoch = 0
    label_cover = torch.full((batch_size, 1), 1, dtype=torch.float, device=device)
    label_encoded = torch.full((batch_size, 1), 0, dtype=torch.float, device=device)
    for epoch in range(EPOCHS):
        start = time.time()
        dis_weight = dis_w(epoch)
        cur_lr = optimizer.param_groups[0]['lr']
        print(f"[epoch {epoch}] lr={cur_lr:.2e}  dis_weight={dis_weight:.2e}")
        train_en_loss_tmp = 0
        train_de_loss_tmp = 0
        train_en_dis_loss_tmp = 0
        train_dis_lossT_tmp = 0
        train_dis_lossF_tmp = 0
        train_loss_tmp = 0
        train_overview_tensors = None
        encoder_decoder.encoder.train()
        encoder_decoder.decoder.train()
        discriminator.train()
        print("========training=============")
        for batch_idx, batch_data in enumerate(train_loader):
            images = batch_data
            images = images.to(device)
            ori_images = images.clone().detach()
            messages = np.random.choice([0, 1], (images.shape[0], message_length))
            ori_messages = np.copy(messages)
            ori_messages = torch.Tensor(ori_messages).to(device)
            messages = torch.Tensor(messages).to(device)
            encode_images = encoder_decoder.encoder(images, messages)
            encode_images = torch.clamp(encode_images, -1, 1)
            noised_images = encoder_decoder.noise([encode_images, images])
            decode_messages = encoder_decoder.decoder(noised_images)
            d_cover = discriminator(images)
            train_d_cover_loss = binaryloss(d_cover, label_cover[:d_cover.shape[0]])
            d_encoded = discriminator(encode_images.detach())
            train_d_encoded_loss = binaryloss(d_encoded, label_encoded[:d_encoded.shape[0]])
            train_d_loss = train_d_encoded_loss + train_d_cover_loss
            optimizer_dis.zero_grad()
            train_d_loss.backward()
            optimizer_dis.step()
            train_dis_lossF_tmp += train_d_encoded_loss.item()
            train_dis_lossT_tmp += train_d_cover_loss.item()
            g_encoded = discriminator(encode_images)
            train_gen_loss = binaryloss(g_encoded, label_cover[:g_encoded.shape[0]])
            train_mse_loss = mseloss(images, encode_images)
            train_msssim_loss = ssim_loss(images, encode_images)
            train_encode_loss = train_mse_loss + 0.005 * train_msssim_loss
            train_decode_loss = mseloss(decode_messages, messages)
            train_lpips_loss = lpips_fn(images, encode_images).mean() if lpips_fn is not None \
                else torch.zeros((), device=device)
            train_loss = (dis_weight * train_gen_loss + encode_weight * train_encode_loss
                          + decode_weight * train_decode_loss + lpips_weight * train_lpips_loss)
            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
            train_en_dis_loss_tmp += train_gen_loss.item()
            train_en_loss_tmp += train_encode_loss.item()
            train_de_loss_tmp += train_decode_loss.item()
            train_loss_tmp += train_loss.item()
            if batch_idx == 0:
                train_overview_tensors = (
                    images.detach().cpu(),
                    encode_images.detach().cpu(),
                    noised_images.detach().cpu(),
                )
            if batch_idx % 100 == 0:
                print(
                    'Train Epoch: {} [{}/{}]\tD_loss: {} = DisF:{} + DisT:{}\n\tEn_De_loss: {} = Gen:{} + En:{}=MSE-{}+MSSIM-{}, De:{}'.format(
                        epoch, batch_idx, len(train_dataset) // batch_size,
                                          train_d_encoded_loss.item() + train_d_cover_loss.item(),
                        train_d_encoded_loss.item(), train_d_cover_loss.item(), train_loss.item(),
                        train_gen_loss.item(), train_encode_loss.item(),
                        train_mse_loss.item(), train_msssim_loss, train_decode_loss.item()))
            del (
                images, ori_images, messages, ori_messages, encode_images, noised_images,
                decode_messages, d_cover, d_encoded, train_d_cover_loss, train_d_encoded_loss,
                train_d_loss, g_encoded, train_gen_loss, train_mse_loss, train_msssim_loss,
                train_encode_loss, train_decode_loss, train_loss
            )
        print('>>>>>>>Train Epoch: {} \tD_loss: = DisF:{} + DisT:{}\n\tEn_De_loss: {} = Gen:{} + En:{} + De:{}'.format(
            epoch, train_dis_lossF_tmp, train_dis_lossT_tmp,
            train_loss_tmp, train_en_dis_loss_tmp, train_en_loss_tmp, train_de_loss_tmp))
        print("========evaluating=============")
        error_rate_bit_all = 0
        error_rate_message_all = 0
        psnr_all = 0
        ssim_all = 0
        lpips_all = 0.
        val_loss_tmp = 0.
        val_en_loss_tmp = 0.
        val_de_loss_tmp = 0.
        val_en_dis_loss_tmp = 0.
        val_loss_tmp = 0.
        val_count = 0
        encoder_decoder.encoder.eval()
        encoder_decoder.decoder.eval()
        discriminator.eval()
        with torch.no_grad():
            for batch_idx_val, batch_data_val in enumerate(val_loader):
                val_count += 1
                images = batch_data_val
                images = images.to(device)
                ori_images = images.clone().detach()
                messages = np.random.choice([0, 1], (images.shape[0], message_length))
                ori_messages = np.copy(messages)
                ori_messages = torch.Tensor(ori_messages).to(device)
                messages = torch.Tensor(messages)
                messages = messages.to(device)
                encode_images = encoder_decoder.encoder(images, messages)
                encode_images = torch.clamp(encode_images, -1, 1)
                encode_images = torch.clamp((encode_images + 1) * 127.5, 0, 255).int()
                encode_images = (encode_images / 255. - 0.5) / 0.5
                noised_images = val_noiser([encode_images, images])
                noised_images = torch.clamp((noised_images + 1) * 127.5, 0, 255).int()
                noised_images = (noised_images / 255. - 0.5) / 0.5
                decode_messages = encoder_decoder.decoder(noised_images)
                g_encoded = discriminator(encode_images)
                val_gen_loss = binaryloss(g_encoded, label_cover[:g_encoded.shape[0]])
                val_mse_loss = mseloss(images, encode_images)
                val_msssim_loss = ssim_loss(images, encode_images)
                val_encode_loss = val_mse_loss + 0.005 * val_msssim_loss
                val_decode_loss = mseloss(decode_messages, messages)
                val_lpips_loss = lpips_fn(images, encode_images).mean() if lpips_fn is not None \
                    else torch.zeros((), device=device)
                val_loss = (dis_weight * val_gen_loss + encode_weight * val_encode_loss
                            + decode_weight * val_decode_loss + lpips_weight * val_lpips_loss)
                val_loss_tmp += val_loss.item()
                val_en_dis_loss_tmp += val_gen_loss.item()
                val_en_loss_tmp += val_encode_loss.item()
                val_de_loss_tmp += val_decode_loss.item()
                if batch_idx_val == 0:
                    print(messages[0])
                    print(decode_messages[0])
                    print('val loss:', val_loss, ' gen loss:', val_gen_loss, 'encode loss:', val_encode_loss,
                          'decode loss:', val_decode_loss)
                    sections = []
                    if train_overview_tensors is not None:
                        train_images, train_encode_images, train_noised_images = train_overview_tensors
                        sections.append(("Train", [
                            ("Original", (train_images + 1) / 2.),
                            ("Encoded", (train_encode_images + 1) / 2.),
                            ("Noised", (train_noised_images + 1) / 2.),
                            ("Residual", ((train_encode_images - train_images + 1) / 2.).clamp(0, 1)),
                        ]))
                    sections.append(("Val", [
                        ("Original", (images.detach().cpu() + 1) / 2.),
                        ("Encoded", (encode_images.detach().cpu() + 1) / 2.),
                        ("Noised", (noised_images.detach().cpu() + 1) / 2.),
                        ("Residual", ((encode_images.detach().cpu() - images.detach().cpu() + 1) / 2.).clamp(0, 1)),
                    ]))
                    save_overview_image(save_image_path + '/epoch-{}-overview.png'.format(epoch), sections)
                error_rate_bit_all += decoded_message_error_rate_bit_batch(messages, decode_messages)
                error_rate_message_all += decoded_message_error_rate_message_batch(messages, decode_messages)
                psnr_all += (-kornia.losses.psnr_loss(encode_images.detach(), images, max_val=2.0)).item()
                ssim_all += (1 - 2 * kornia.losses.ssim_loss(encode_images.detach(), images, max_val=1.0, window_size=5, reduction="mean")).item()
                lpips_all += float(val_lpips_loss)
                del (
                    images, ori_images, messages, ori_messages, encode_images, noised_images,
                    decode_messages, g_encoded, val_gen_loss, val_mse_loss, val_msssim_loss,
                    val_encode_loss, val_decode_loss, val_loss
                )
            print('loss: {}'.format(val_loss_tmp / val_count))
            print('error_bit: {}'.format(error_rate_bit_all / val_count))
            print('error_message: {}'.format(error_rate_message_all / val_count))
            print('psnr: {}'.format(psnr_all / val_count))
            print('ssim: {}'.format(ssim_all / val_count))
            print('lpips: {}'.format(lpips_all / val_count))
            if (epoch + 1) % 5 == 0:
                torch.save(encoder_decoder.encoder.state_dict(), save_pth_path + '/encoder_{}.pth'.format(epoch))
                torch.save(encoder_decoder.decoder.state_dict(), save_pth_path + '/decoder_{}.pth'.format(epoch))
                torch.save(discriminator.state_dict(), save_pth_path + '/discriminator_{}.pth'.format(epoch))
        if val_loss_tmp < min_loss:
            min_loss = val_loss_tmp
            torch.save(encoder_decoder.encoder.state_dict(), save_pth_path + '/encoder_best.pth')
            torch.save(encoder_decoder.decoder.state_dict(), save_pth_path + '/decoder_best.pth')
            torch.save(discriminator.state_dict(), save_pth_path + '/discriminator_best.pth')
            best_epoch = epoch
            print('save on epoch-{}'.format(epoch))
        sched.step(); sched_dis.step()
        end = time.time()
        print('Time(epoch-{}):{}'.format(epoch, end - start))