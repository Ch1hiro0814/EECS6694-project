# train_diffusion.py
import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from models.vae import VAE
from models.diffusion import SimpleUNet, Diffusion


# 加载已经训练好的 VAE，并冻结参数
def load_trained_vae(ckpt_path: str, device, latent_dim: int = 64) -> VAE:
    vae = VAE(latent_dim=latent_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    vae.load_state_dict(ckpt["model_state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    return vae


def main():
    # ===== 超参数 =====
    image_size = 32
    latent_dim = 128
    batch_size = 128
    num_epochs = 150
    lr = 2e-4  # 降低学习率以提高训练稳定性
    timesteps = 400
    max_grad_norm = 1.0  # 梯度裁剪

    data_root = "./data"
    sample_dir = f"./samples_diffusion_d={latent_dim}"
    ckpt_dir = f"./checkpoints_diffusion_d={latent_dim}"
    vae_ckpt = f"./checkpoints_d={latent_dim}/vae_cifar10_ldim{latent_dim}_final.pth"

    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ===== 加载训练好的 VAE =====
    vae = load_trained_vae(vae_ckpt, device, latent_dim=latent_dim)
    print("Loaded VAE from", vae_ckpt)

    # ===== CIFAR-10 数据 =====
    transform = transforms.Compose([
        transforms.ToTensor(),  # [0,1]
    ])
    train_dataset = datasets.CIFAR10(
        root=data_root, train=True, download=False, transform=transform
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )

    # ===== 构建 Diffusion 模型 =====
    unet = SimpleUNet(in_channels=3 + 3, out_channels=3)  # x_t + cond
    diffusion = Diffusion(
        model=unet,
        image_size=image_size,
        device=device,
        timesteps=timesteps,
    ).to(device)

    optimizer = torch.optim.Adam(diffusion.parameters(), lr=lr, betas=(0.9, 0.999))
    # 学习率调度器：在训练后期降低学习率
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    # ===== 训练循环 =====
    global_step = 0
    for epoch in range(1, num_epochs + 1):
        diffusion.train()
        running_loss = 0.0

        for batch_idx, (x, _) in enumerate(train_loader):
            x = x.to(device)  # 真实图像 x0

            # 用训练好的 VAE 得到模糊图 x_vae（作为条件）
            with torch.no_grad():
                x_vae, _, _ = vae(x)   # [B, 3, 32, 32]

            # 随机时间步 t
            t = torch.randint(
                0, timesteps, (x.size(0),), device=device, dtype=torch.long
            )

            loss = diffusion.p_losses(x_start=x, cond=x_vae, t=t)

            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪以防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), max_grad_norm)
            optimizer.step()

            running_loss += loss.item()
            global_step += 1

            if batch_idx % 100 == 0:
                print(
                    f"Epoch [{epoch}/{num_epochs}] "
                    f"Step [{batch_idx}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = running_loss / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]
        print(f"==> Epoch {epoch} done. Avg diffusion loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
        scheduler.step()

        # ===== 每个 epoch 采样几张图看看效果 =====
        diffusion.eval()
        with torch.no_grad():
            x_vis, _ = next(iter(train_loader))
            x_vis = x_vis.to(device)[:8]
            x_vae_vis, _, _ = vae(x_vis)
            # 采样时使用更多步数以获得更好的质量
            # 早期epoch可以用较少步数加快速度，后期用更多步数
            # 如果输出还是噪声，尝试使用全部步数
            sample_steps = timesteps if epoch > 50 else (200 if epoch > 20 else 100)
            x_refine = diffusion.sample(cond=x_vae_vis, steps=sample_steps)

            # 拼图：第一行真图，第二行 VAE 粗糙图，第三行 Diffusion 精修图
            grid = utils.make_grid(
                torch.cat(
                    [x_vis.cpu(), x_vae_vis.cpu(), x_refine.cpu()],
                    dim=0
                ),
                nrow=8,
                padding=2,
            )
            utils.save_image(
                grid,
                os.path.join(
                    sample_dir,
                    f"diffusion_epoch_{epoch:03d}.png"
                )
            )

        # ===== 保存 Diffusion checkpoint =====
        ckpt_path = os.path.join(
            ckpt_dir,
            f"diffusion_unet.pth"
        )
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": diffusion.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "timesteps": timesteps,
            },
            ckpt_path,
        )
        print("Saved diffusion checkpoint to", ckpt_path)


if __name__ == "__main__":
    main()
