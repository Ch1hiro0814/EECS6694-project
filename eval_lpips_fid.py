# eval_lpips_fid.py
import os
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
IMAGE_SIZE = 32
LATENT_DIM = 128
TIMESTEPS = 400

VAE_CKPT = f"./checkpoints_d={LATENT_DIM}/vae_cifar10_ldim{LATENT_DIM}_final.pth"
DIFF_CKPT = f"./checkpoints_diffusion_d={LATENT_DIM}/diffusion_unet.pth"

DATA_ROOT = "./data"


# =========================
# 模型 & 数据加载
# =========================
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


# =========================
# LPIPS + FID 评估
# =========================
@torch.no_grad()
def evaluate_lpips_fid(
    vae: VAE,
    diffusion: Diffusion,
    loader: DataLoader,
    device=None,
    max_batches: int = 80,
    sample_steps: int = TIMESTEPS,
):
    """
    计算：
      - VAE vs 原图 的 LPIPS / FID
      - DiffuseVAE vs 原图 的 LPIPS / FID
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae.to(device).eval()
    diffusion.to(device).eval()

    # LPIPS: 需要输入 float, [-1,1]
    lpips_fn = lpips.LPIPS(net='alex').to(device)
    lpips_fn.eval()

    # FID: 当前 torchmetrics + torch_fidelity 要求 uint8 输入
    fid_vae = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    fid_diff = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    total_lpips_vae = 0.0
    total_lpips_diff = 0.0
    total_imgs = 0

    for batch_idx, (x_01, _) in enumerate(loader):
        if batch_idx >= max_batches:
            break

        x_01 = x_01.to(device)  # [B,3,32,32], float in [0,1]

        # ===== 1) VAE 重建 =====
        x_vae_01, _, _ = vae(x_01)  # [0,1]

        # ===== 2) DiffuseVAE 精修 =====
        cond = x_vae_01
        x_refine = diffusion.sample(cond=cond, steps=sample_steps)  # [0,1]（按你现在的实现）
        x_refine_01 = torch.clamp(x_refine, 0.0, 1.0)

        B = x_01.size(0)
        total_imgs += B

        # ===== LPIPS (float, [-1,1]) =====
        x_lp     = x_01        * 2.0 - 1.0
        x_vae_lp = x_vae_01    * 2.0 - 1.0
        x_ref_lp = x_refine_01 * 2.0 - 1.0

        lpips_vae_batch  = lpips_fn(x_lp, x_vae_lp).mean().item()
        lpips_diff_batch = lpips_fn(x_lp, x_ref_lp).mean().item()

        total_lpips_vae  += lpips_vae_batch  * B
        total_lpips_diff += lpips_diff_batch * B

        # ===== FID (uint8, [0,255]) =====
        x_real_uint8 = (x_01        * 255.0).clamp(0, 255).to(torch.uint8)
        x_vae_uint8  = (x_vae_01    * 255.0).clamp(0, 255).to(torch.uint8)
        x_ref_uint8  = (x_refine_01 * 255.0).clamp(0, 255).to(torch.uint8)

        fid_vae.update(x_real_uint8, real=True)
        fid_vae.update(x_vae_uint8,  real=False)

        fid_diff.update(x_real_uint8, real=True)
        fid_diff.update(x_ref_uint8,  real=False)

        if (batch_idx + 1) % 10 == 0:
            print(f"[Eval-LPIPS/FID] Batch {batch_idx+1}/{max_batches} done.")

    if total_imgs == 0:
        print("[Warn] No images processed, check max_batches / dataloader.")
        return

    mean_lpips_vae  = total_lpips_vae  / total_imgs
    mean_lpips_diff = total_lpips_diff / total_imgs

    fid_vae_score  = fid_vae.compute().item()
    fid_diff_score = fid_diff.compute().item()

    print("========== LPIPS & FID Eval ==========")
    print(f"VAE        LPIPS: {mean_lpips_vae:.4f},  FID: {fid_vae_score:.2f}")
    print(f"DiffuseVAE LPIPS: {mean_lpips_diff:.4f},  FID: {fid_diff_score:.2f}")
    print("======================================")

    return {
        "lpips_vae": mean_lpips_vae,
        "lpips_diff": mean_lpips_diff,
        "fid_vae": fid_vae_score,
        "fid_diff": fid_diff_score,
    }


# =========================
# main
# =========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Eval using device:", device)

    vae = load_vae(VAE_CKPT, device=device, latent_dim=LATENT_DIM)
    diffusion = load_diffusion(DIFF_CKPT, timesteps=TIMESTEPS, device=device)
    test_loader = get_cifar10_loader(split="test", batch_size=128)

    _ = evaluate_lpips_fid(
        vae=vae,
        diffusion=diffusion,
        loader=test_loader,
        device=device,
        max_batches=80,      # 可以调小加速，比如 40
        sample_steps=TIMESTEPS,
    )


if __name__ == "__main__":
    main()
