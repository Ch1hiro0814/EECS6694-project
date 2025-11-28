# train_vae.py
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from models.vae import VAE, vae_loss

def main():
    # ====== 超参数 ======
    latent_dim = 128
    batch_size = 128
    num_epochs = 150
    lr = 1e-3
    data_root = "./data"
    save_dir = f"./checkpoints_d={latent_dim}"
    sample_dir = f"./samples_vae_d={latent_dim}"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ====== 数据集（CIFAR-10） ======
    transform = transforms.Compose([
        transforms.ToTensor(),  # 输出范围 [0,1]
        # 这里不做 Normalize，让 VAE 直接拟合 [0,1]
    ])

    train_dataset = datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=transform
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )

    # ====== 模型 & 优化器 ======
    vae = VAE(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=lr)

    # ====== 训练循环 ======
    global_step = 0
    for epoch in range(1, num_epochs + 1):
        vae.train()
        running_loss = 0.0
        running_recon = 0.0
        running_kl = 0.0

        for batch_idx, (x, _) in enumerate(train_loader):
            x = x.to(device)

            optimizer.zero_grad()
            x_recon, mu, logvar = vae(x)
            loss, recon_loss, kl_loss = vae_loss(x_recon, x, mu, logvar)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_recon += recon_loss.item()
            running_kl += kl_loss.item()
            global_step += 1

            if batch_idx % 100 == 0:
                print(
                    f"Epoch [{epoch}/{num_epochs}] "
                    f"Step [{batch_idx}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f} "
                    f"Recon: {recon_loss.item():.4f} "
                    f"KL: {kl_loss.item():.4f}"
                )

        # 每个 epoch 打印平均 loss
        avg_loss = running_loss / len(train_loader)
        avg_recon = running_recon / len(train_loader)
        avg_kl = running_kl / len(train_loader)
        print(
            f"==> Epoch {epoch} done. "
            f"Avg Loss: {avg_loss:.4f}, Recon: {avg_recon:.4f}, KL: {avg_kl:.4f}"
        )

        # 保存重建效果图（看起来就知道训得咋样）
        vae.eval()
        with torch.no_grad():
            x, _ = next(iter(train_loader))
            x = x.to(device)[:64]
            x_recon, _, _ = vae(x)
            # 拼成一个 8x8 的 grid，前面是真图，后面是重建
            grid = utils.make_grid(torch.cat([x, x_recon], dim=0), nrow=8)
            utils.save_image(grid, os.path.join(sample_dir, f"recon_epoch_{epoch:03d}.png"))

        # 保存 checkpoint
        ckpt_path = os.path.join(save_dir, f"vae_cifar10_ldim{latent_dim}_final.pth")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": vae.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "latent_dim": latent_dim,
            },
            ckpt_path,
        )
        print("Saved checkpoint to", ckpt_path)


if __name__ == "__main__":
    main()
