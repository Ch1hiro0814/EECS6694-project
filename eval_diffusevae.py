# eval_diffusevae.py
import os
import math
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from models.vae import VAE
from models.diffusion import SimpleUNet, Diffusion

import copy
import lpips  # 已经在 eval_lpips_fid.py 用过了


# =========================
# 全局配置
# =========================
IMAGE_SIZE = 32
LATENT_DIM = 32
TIMESTEPS = 400

VAE_CKPT = f"./d={LATENT_DIM}/checkpoints_d={LATENT_DIM}/vae_cifar10_ldim{LATENT_DIM}_final.pth"
DIFF_CKPT = f"./d={LATENT_DIM}/checkpoints_diffusion_d={LATENT_DIM}/diffusion_unet.pth"

DATA_ROOT = "./data"
OUT_DIR = f"./eval_results_d={LATENT_DIM}/"
os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# 模型 & 数据加载
# =========================
def load_vae(ckpt_path: str, device, latent_dim: int = LATENT_DIM) -> VAE:
    """VAE 直接放到传入的 device 上（GPU 或 CPU）"""
    vae = VAE(latent_dim=latent_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    vae.load_state_dict(ckpt["model_state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    print(f"[VAE] Loaded from {ckpt_path} on {device}")
    return vae



def load_diffusion(ckpt_path: str, timesteps: int = TIMESTEPS, device=None) -> Diffusion:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet = SimpleUNet(in_channels=6, out_channels=3)
    diffusion = Diffusion(
        model=unet,
        image_size=IMAGE_SIZE,
        device=device,
        timesteps=timesteps
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    diffusion.load_state_dict(state["model_state_dict"])
    diffusion.eval()
    print(f"[Diffusion] Loaded from {ckpt_path} on {device}")
    return diffusion


def get_cifar10_loader(split: str = "test", batch_size: int = 128) -> DataLoader:
    """CIFAR-10 数据加载，和训练时一样只做 ToTensor()，得到 [0,1]。"""
    transform = transforms.ToTensor()
    is_train = (split == "train")

    dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=is_train,
        download=not os.path.exists(os.path.join(DATA_ROOT, "cifar-10-batches-py")),
        transform=transform
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    print(f"[Data] CIFAR-10 {split} set, {len(dataset)} images.")
    return loader


# =========================
# 重建质量评估（VAE vs DiffuseVAE）
# =========================
def psnr_from_mse(mse: float, max_val: float = 1.0) -> float:
    if mse <= 1e-10:
        return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse)


@torch.no_grad()
def evaluate_reconstruction(
    vae: VAE,
    diffusion: Diffusion,
    loader: DataLoader,
    device=None,
    num_batches: int = 80,
    sample_steps: int = TIMESTEPS,  # 建议直接用 400
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 两个模型都放同一个 device
    vae.to(device)
    diffusion.to(device)
    diffusion.eval()
    vae.eval()

    total_vae_mse = 0.0
    total_diff_mse = 0.0
    num_imgs = 0
    saved_grid = False

    for batch_idx, (x_01, _) in enumerate(loader):
        if batch_idx >= num_batches:
            break

        # x_01: [0,1] on device
        x_01 = x_01.to(device)

        # ----- VAE 重建（在 GPU 上） -----
        x_vae_01, _, _ = vae(x_01)   # [B,3,32,32], [0,1]

        # ----- DiffuseVAE 精修（与训练保持一致：[0,1]） -----
        cond = x_vae_01
        x_refine = diffusion.sample(cond=cond, steps=sample_steps)  # [0,1]
        x_refine_01 = torch.clamp(x_refine, 0.0, 1.0)

        # ----- 计算像素 MSE -----
        vae_mse  = torch.mean((x_vae_01    - x_01) ** 2, dim=[1, 2, 3])
        diff_mse = torch.mean((x_refine_01 - x_01) ** 2, dim=[1, 2, 3])

        total_vae_mse  += vae_mse.sum().item()
        total_diff_mse += diff_mse.sum().item()
        num_imgs += x_01.size(0)

        # 保存一张可视化
        if (not saved_grid) and batch_idx == 0:
            n_vis = min(8, x_01.size(0))
            grid = utils.make_grid(
                torch.cat([
                    x_01[:n_vis].cpu(),         # 第一行：原图
                    x_vae_01[:n_vis].cpu(),     # 第二行：VAE
                    x_refine_01[:n_vis].cpu(),  # 第三行：DiffuseVAE
                ], dim=0),
                nrow=n_vis,
                padding=2,
            )
            out_path = os.path.join(OUT_DIR, "reconstruction_grid.png")
            utils.save_image(grid, out_path)
            print(f"[Eval] Saved reconstruction grid to {out_path}")
            saved_grid = True


        if (batch_idx + 1) % 10 == 0:
            print(f"[Eval-Recon] Batch {batch_idx+1}/{num_batches} done.")

    mean_vae_mse = total_vae_mse / num_imgs
    mean_diff_mse = total_diff_mse / num_imgs

    vae_psnr = psnr_from_mse(mean_vae_mse)
    diff_psnr = psnr_from_mse(mean_diff_mse)

    print("========== Reconstruction Eval ==========")
    print(f"VAE        MSE: {mean_vae_mse:.6f}, PSNR: {vae_psnr:.2f} dB")
    print(f"DiffuseVAE MSE: {mean_diff_mse:.6f}, PSNR: {diff_psnr:.2f} dB")
    print("=========================================")


# =========================
# 漂移（drift）评估：同一模型，不同采样种子
# =========================
@torch.no_grad()
def evaluate_drift_same_model(
    vae: VAE,
    diffusion: Diffusion,
    loader: DataLoader,
    device=None,
    num_batches: int = 20,
    sample_steps: int = TIMESTEPS,
    seed1: int = 0,
    seed2: int = 1,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae.to(device)
    diffusion.to(device)
    vae.eval()
    diffusion.eval()

    total_drift_mse = 0.0
    num_imgs = 0
    saved_grid = False

    for batch_idx, (x_01, _) in enumerate(loader):
        if batch_idx >= num_batches:
            break

        x_01 = x_01.to(device)

        # VAE 条件（直接在 GPU 上）
        x_vae_01, _, _ = vae(x_01)   # [0,1]
        cond = x_vae_01

        # 采样 1
        torch.manual_seed(seed1)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed1)
        y1 = diffusion.sample(cond=cond, steps=sample_steps)  # [0,1]
        y1 = torch.clamp(y1, 0.0, 1.0)

        # 采样 2
        torch.manual_seed(seed2)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed2)
        y2 = diffusion.sample(cond=cond, steps=sample_steps)  # [0,1]
        y2 = torch.clamp(y2, 0.0, 1.0)

        drift_mse = torch.mean((y1 - y2) ** 2, dim=[1, 2, 3])
        total_drift_mse += drift_mse.sum().item()
        num_imgs += x_01.size(0)

        # 第一批可视化
        if (not saved_grid) and batch_idx == 0:
            n_vis = min(8, x_01.size(0))
            grid = utils.make_grid(
                torch.cat([
                    x_vae_01[:n_vis].cpu(),  # 条件图
                    y1[:n_vis].cpu(),        # 采样 1
                    y2[:n_vis].cpu(),        # 采样 2
                ], dim=0),
                nrow=n_vis,
                padding=2,
            )
            out_path = os.path.join(OUT_DIR, "drift_grid.png")
            utils.save_image(grid, out_path)
            print(f"[Eval] Saved drift grid to {out_path}")
            saved_grid = True


        if (batch_idx + 1) % 5 == 0:
            print(f"[Eval-Drift] Batch {batch_idx+1}/{num_batches} done.")

    mean_drift_mse = total_drift_mse / num_imgs
    print("========== Drift Eval (same model, two seeds) ==========")
    print(f"Mean pixel-level drift MSE: {mean_drift_mse:.6f}")
    print("========================================================")

@torch.no_grad()
def evaluate_drift_perturbed_model(
    vae: VAE,
    diffusion: Diffusion,
    loader: DataLoader,
    device=None,
    num_batches: int = 20,
    sample_steps: int = 400,
    weight_noise_std: float = 0.01,
):
    """
    漂移定义（模型被轻微扰动）：
      - 原模型:      G
      - 扰动后模型:  G_tilde = G + N(0, sigma^2)
      - 对同一批输入 x_01, 条件 x_vae:
          y      = G(x_vae, seed=0)
          y_tild = G_tilde(x_vae, seed=0)
      - drift_pixel = E[ || y - y_tild ||^2 ]
      - drift_lpips = E[ LPIPS(y, y_tild) ]

    这里我们用相同的采样随机种子，把“随机噪声的影响”压到最小，
    聚焦在“模型权重微小变化”带来的 drift。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae.to(device)
    diffusion.to(device)
    diffusion.eval()

    # 1) 拷贝一份 diffusion，加入小噪声得到 G_tilde
    diff_pert = copy.deepcopy(diffusion).to(device)
    for p in diff_pert.parameters():
        if p.requires_grad:
            noise = torch.randn_like(p) * weight_noise_std
            p.add_(noise)
    diff_pert.eval()

    # 2) LPIPS 模型（感知距离）
    lpips_fn = lpips.LPIPS(net='vgg').to(device)
    lpips_fn.eval()

    total_pixel_mse = 0.0
    total_lpips = 0.0
    num_imgs = 0
    saved_grid = False

    for batch_idx, (x_01, _) in enumerate(loader):
        if batch_idx >= num_batches:
            break

        x_01 = x_01.to(device)          # [B,3,32,32], in [0,1]

        # 条件图 x_vae
        x_vae_01, _, _ = vae(x_01)      # [0,1]
        cond = x_vae_01                 # 训练就是这样喂的

        # 把输入缩放到 [-1,1] 以适配 LPIPS（LPIPS 期望 [-1,1]）
        # 注意：diffusion.sample 仍然在 [0,1] 里工作
        # 所以下面仅在算 LPIPS 时做缩放。
        # 采样时，为了公平，两个模型都用同一个 seed
        B = x_01.size(0)

        # 采样 1：原模型 G
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)
        y = diffusion.sample(cond=cond, steps=sample_steps)   # 约定输出 [0,1]
        y = torch.clamp(y, 0.0, 1.0)

        # 采样 2：扰动后模型 G_tilde
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)
        y_tilde = diff_pert.sample(cond=cond, steps=sample_steps)
        y_tilde = torch.clamp(y_tilde, 0.0, 1.0)

        # 像素级 MSE
        pixel_mse = torch.mean((y - y_tilde) ** 2, dim=[1, 2, 3])  # [B]
        total_pixel_mse += pixel_mse.sum().item()

        # LPIPS（输入要在 [-1,1]）
        y_lp = y * 2.0 - 1.0
        y_tilde_lp = y_tilde * 2.0 - 1.0
        lp = lpips_fn(y_lp, y_tilde_lp).view(-1)               # [B]
        total_lpips += lp.sum().item()

        num_imgs += B

        # 可视化一批
        if (not saved_grid) and batch_idx == 0:
            n_vis = min(8, B)
            grid = utils.make_grid(
                torch.cat([
                    x_vae_01[:n_vis].cpu(),  # 条件图
                    y[:n_vis].cpu(),         # 原模型输出
                    y_tilde[:n_vis].cpu(),   # 扰动后模型输出
                ], dim=0),
                nrow=n_vis,
                padding=2,
            )
            out_path = os.path.join(OUT_DIR, f"perturb_drift_grid_sigma{weight_noise_std:.3f}.png")
            utils.save_image(grid, out_path)
            print(f"[Eval-Perturb] Saved grid to {out_path}")
            saved_grid = True

        if (batch_idx + 1) % 5 == 0:
            print(f"[Eval-Perturb] Batch {batch_idx+1}/{num_batches} done.")

    mean_pixel_mse = total_pixel_mse / num_imgs
    mean_lpips = total_lpips / num_imgs

    print("========== Drift Eval (perturbed model) ==========")
    print(f"weight_noise_std = {weight_noise_std}")
    print(f"Mean pixel-level drift MSE: {mean_pixel_mse:.6f}")
    print(f"Mean perceptual drift LPIPS: {mean_lpips:.6f}")
    print("==================================================")

    return mean_pixel_mse, mean_lpips


# =========================
# main
# =========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Eval using device:", device)

    vae = load_vae(VAE_CKPT, device=device, latent_dim=LATENT_DIM)
    diffusion = load_diffusion(DIFF_CKPT, timesteps=TIMESTEPS, device=device)
    test_loader = get_cifar10_loader(split="test", batch_size=128)

    evaluate_reconstruction(
        vae=vae,
        diffusion=diffusion,
        loader=test_loader,
        device=device,
        num_batches=80,
        sample_steps=TIMESTEPS,
    )

    evaluate_drift_same_model(
        vae=vae,
        diffusion=diffusion,
        loader=test_loader,
        device=device,
        num_batches=20,
        sample_steps=TIMESTEPS,
        seed1=0,
        seed2=1,
    )

    # 3) 模型权重轻微扰动下的 drift（robustness）
    sigma_list = [0.001, 0.01, 0.05]
    for sigma in sigma_list:
        evaluate_drift_perturbed_model(
            vae=vae,
            diffusion=diffusion,
            loader=test_loader,
            device=device,
            num_batches=20,      # 可以根据显存和时间调
            sample_steps=400,    # 用你基线的 steps
            weight_noise_std=sigma,
        )




if __name__ == "__main__":
    main()
