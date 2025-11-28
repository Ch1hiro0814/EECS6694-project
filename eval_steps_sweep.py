# eval_steps_sweep.py
import os
import math
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.vae import VAE
from models.diffusion import SimpleUNet, Diffusion

import lpips
from torchmetrics.image.fid import FrechetInceptionDistance


# =========================
# 全局配置
# =========================
IMAGE_SIZE = 64
LATENT_DIM = 32
TIMESTEPS = 400

VAE_CKPT = f"./checkpoints_d={LATENT_DIM}/vae_cifar10_ldim{LATENT_DIM}_final.pth"
DIFF_CKPT = f"./checkpoints_diffusion_d={LATENT_DIM}/diffusion_unet.pth"

DATA_ROOT = "./data"


# ---------- 通用加载 ----------
def load_vae(ckpt_path: str, device, latent_dim: int = LATENT_DIM) -> VAE:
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
    transform = transforms.ToTensor()   # [0,1]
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
        num_workers=4,
        pin_memory=True
    )
    print(f"[Data] CIFAR-10 {split} set, {len(dataset)} images.")
    return loader


def psnr_from_mse(mse: float, max_val: float = 1.0) -> float:
    if mse <= 1e-10:
        return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse)


# =========================
# 1) 重建指标（只关心 DiffuseVAE）
# =========================
@torch.no_grad()
def eval_reconstruction_for_steps(
    vae: VAE,
    diffusion: Diffusion,
    loader: DataLoader,
    device,
    sample_steps: int,
    max_batches: int = 80,
):
    vae.eval().to(device)
    diffusion.eval().to(device)

    total_diff_mse = 0.0
    num_imgs = 0

    for batch_idx, (x_01, _) in enumerate(loader):
        if batch_idx >= max_batches:
            break

        x_01 = x_01.to(device)      # [0,1]
        x_vae_01, _, _ = vae(x_01)  # 条件，也在 [0,1]

        # DiffuseVAE 精修
        x_refine = diffusion.sample(cond=x_vae_01, steps=sample_steps)  # [0,1]
        x_refine_01 = torch.clamp(x_refine, 0.0, 1.0)

        diff_mse = torch.mean((x_refine_01 - x_01) ** 2, dim=[1, 2, 3])
        total_diff_mse += diff_mse.sum().item()
        num_imgs += x_01.size(0)

    mean_diff_mse = total_diff_mse / num_imgs
    diff_psnr = psnr_from_mse(mean_diff_mse)
    return mean_diff_mse, diff_psnr


# =========================
# 2) LPIPS + FID（只看 DiffuseVAE vs GT）
# =========================
@torch.no_grad()
def eval_lpips_fid_for_steps(
    vae: VAE,
    diffusion: Diffusion,
    loader: DataLoader,
    device,
    sample_steps: int,
    max_batches: int = 80,
):
    vae.eval().to(device)
    diffusion.eval().to(device)

    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    fid_diff = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    total_lpips_diff = 0.0
    total_imgs = 0

    for batch_idx, (x_01, _) in enumerate(loader):
        if batch_idx >= max_batches:
            break

        x_01 = x_01.to(device)      # [0,1]
        x_vae_01, _, _ = vae(x_01)  # [0,1]

        # DiffuseVAE
        x_refine = diffusion.sample(cond=x_vae_01, steps=sample_steps)
        x_refine_01 = torch.clamp(x_refine, 0.0, 1.0)

        B = x_01.size(0)
        total_imgs += B

        # LPIPS: [-1,1] float
        x_lp    = x_01        * 2.0 - 1.0
        x_ref_lp = x_refine_01 * 2.0 - 1.0
        lpips_diff_batch = lpips_fn(x_lp, x_ref_lp).mean().item()
        total_lpips_diff += lpips_diff_batch * B

        # FID: uint8 [0,255]
        x_real_uint8 = (x_01        * 255.0).clamp(0, 255).to(torch.uint8)
        x_ref_uint8  = (x_refine_01 * 255.0).clamp(0, 255).to(torch.uint8)

        fid_diff.update(x_real_uint8, real=True)
        fid_diff.update(x_ref_uint8,  real=False)

    mean_lpips_diff = total_lpips_diff / total_imgs
    fid_diff_score = fid_diff.compute().item()

    return mean_lpips_diff, fid_diff_score


# =========================
# 3) Drift：同一模型、不同采样种子
# =========================
@torch.no_grad()
def eval_drift_for_steps(
    vae: VAE,
    diffusion: Diffusion,
    loader: DataLoader,
    device,
    sample_steps: int,
    max_batches: int = 20,
    seed1: int = 0,
    seed2: int = 1,
):
    vae.eval().to(device)
    diffusion.eval().to(device)

    total_drift_mse = 0.0
    num_imgs = 0

    for batch_idx, (x_01, _) in enumerate(loader):
        if batch_idx >= max_batches:
            break

        x_01 = x_01.to(device)
        x_vae_01, _, _ = vae(x_01)   # 条件 [0,1]

        # 采样 1
        torch.manual_seed(seed1)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed1)
        y1 = diffusion.sample(cond=x_vae_01, steps=sample_steps)
        y1 = torch.clamp(y1, 0.0, 1.0)

        # 采样 2
        torch.manual_seed(seed2)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed2)
        y2 = diffusion.sample(cond=x_vae_01, steps=sample_steps)
        y2 = torch.clamp(y2, 0.0, 1.0)

        drift_mse = torch.mean((y1 - y2) ** 2, dim=[1, 2, 3])
        total_drift_mse += drift_mse.sum().item()
        num_imgs += x_01.size(0)

    mean_drift_mse = total_drift_mse / num_imgs
    return mean_drift_mse


# =========================
# main：多步数 sweep
# =========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Eval using device:", device)

    vae = load_vae(VAE_CKPT, device=device, latent_dim=LATENT_DIM)
    diffusion = load_diffusion(DIFF_CKPT, timesteps=TIMESTEPS, device=device)
    test_loader = get_cifar10_loader(split="test", batch_size=128)

    steps_list = [25, 50, 100, 200, 400]

    print("steps\tMSE\t\tPSNR\tLPIPS\tFID\tDriftMSE")
    for steps in steps_list:
        print(f"---- steps = {steps} ----")
        diff_mse, diff_psnr = eval_reconstruction_for_steps(
            vae, diffusion, test_loader, device,
            sample_steps=steps, max_batches=80
        )
        lpips_diff, fid_diff = eval_lpips_fid_for_steps(
            vae, diffusion, test_loader, device,
            sample_steps=steps, max_batches=80
        )
        drift_mse = eval_drift_for_steps(
            vae, diffusion, test_loader, device,
            sample_steps=steps, max_batches=20,
            seed1=0, seed2=1
        )

        print(f"{steps}\t{diff_mse:.6f}\t{diff_psnr:.2f}\t"
              f"{lpips_diff:.4f}\t{fid_diff:.2f}\t{drift_mse:.6f}")


if __name__ == "__main__":
    main()
