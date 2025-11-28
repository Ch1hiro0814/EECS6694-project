# models/diffusion.py
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------- 时间步嵌入（sinusoidal + MLP） ---------
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        timesteps: [B] 的 long 张量
        return: [B, dim]
        """
        device = timesteps.device
        half_dim = self.dim // 2
        emb_factor = math.log(10000) / (half_dim - 1)
        # [half_dim]
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_factor)
        # [B, half_dim]
        emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb


# --------- 残差卷积块（带时间条件） ---------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 time_emb_dim: int, groups: int = 8):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.norm2 = nn.GroupNorm(groups, out_channels)

        self.activation = nn.SiLU()

        # 如果通道数变了，用 1x1 conv 对齐做残差
        self.res_conv = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        t_emb: [B, time_emb_dim]
        """
        h = self.conv1(x)
        # time embedding 加到 feature map 上
        h = h + self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.activation(self.norm1(h))

        h = self.conv2(h)
        h = self.activation(self.norm2(h))

        return h + self.res_conv(x)


# --------- 增强版 U-Net，用于 32x32 图像 ---------
class SimpleUNet(nn.Module):
    def __init__(
            self,
            in_channels: int,  # 输入通道数（= noisy x_t 的 3 + cond 的 3 = 6）
            time_emb_dim: int = 128,
            base_channels: int = 128,  # 增加基础通道数
            out_channels: int = 3,  # 预测噪声：3 通道
    ):
        super().__init__()

        # 时间嵌入 MLP（增强版）
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        # 初始卷积层
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # 下采样部分：32x32 -> 16x16 -> 8x8 -> 4x4
        # Level 1: 32x32
        self.down1 = ResidualBlock(base_channels, base_channels, time_emb_dim)
        self.down1_2 = ResidualBlock(base_channels, base_channels, time_emb_dim)

        # Level 2: 16x16
        self.down2_pool = nn.MaxPool2d(2)  # 32 -> 16
        self.down2 = ResidualBlock(base_channels, base_channels * 2, time_emb_dim)
        self.down2_2 = ResidualBlock(base_channels * 2, base_channels * 2, time_emb_dim)

        # Level 3: 8x8
        self.down3_pool = nn.MaxPool2d(2)  # 16 -> 8
        self.down3 = ResidualBlock(base_channels * 2, base_channels * 4, time_emb_dim)
        self.down3_2 = ResidualBlock(base_channels * 4, base_channels * 4, time_emb_dim)

        # Level 4: 4x4 (bottleneck)
        self.down4_pool = nn.MaxPool2d(2)  # 8 -> 4
        self.down4 = ResidualBlock(base_channels * 4, base_channels * 8, time_emb_dim)
        self.down4_2 = ResidualBlock(base_channels * 8, base_channels * 8, time_emb_dim)

        # 上采样部分：4x4 -> 8x8 -> 16x16 -> 32x32
        # Level 4 -> 3: 4x4 -> 8x8
        self.up4_trans = nn.ConvTranspose2d(
            base_channels * 8, base_channels * 4, 4, 2, 1
        )
        self.up4 = ResidualBlock(base_channels * 8, base_channels * 4, time_emb_dim)  # concat后
        self.up4_2 = ResidualBlock(base_channels * 4, base_channels * 4, time_emb_dim)

        # Level 3 -> 2: 8x8 -> 16x16
        self.up3_trans = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, 4, 2, 1
        )
        self.up3 = ResidualBlock(base_channels * 4, base_channels * 2, time_emb_dim)  # concat后
        self.up3_2 = ResidualBlock(base_channels * 2, base_channels * 2, time_emb_dim)

        # Level 2 -> 1: 16x16 -> 32x32
        self.up2_trans = nn.ConvTranspose2d(
            base_channels * 2, base_channels, 4, 2, 1
        )
        self.up2 = ResidualBlock(base_channels * 2, base_channels, time_emb_dim)  # concat后
        self.up2_2 = ResidualBlock(base_channels, base_channels, time_emb_dim)

        # 输出层
        self.out_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x: [B, in_channels, 32, 32]
        t: [B] long, 时间步
        """
        t_emb = self.time_mlp(t)

        # 初始卷积
        x = self.init_conv(x)

        # 下采样路径
        # Level 1: 32x32
        h1 = self.down1(x, t_emb)
        h1 = self.down1_2(h1, t_emb)

        # Level 2: 16x16
        h2 = self.down2_pool(h1)
        h2 = self.down2(h2, t_emb)
        h2 = self.down2_2(h2, t_emb)

        # Level 3: 8x8
        h3 = self.down3_pool(h2)
        h3 = self.down3(h3, t_emb)
        h3 = self.down3_2(h3, t_emb)

        # Level 4: 4x4 (bottleneck)
        h4 = self.down4_pool(h3)
        h4 = self.down4(h4, t_emb)
        h4 = self.down4_2(h4, t_emb)

        # 上采样路径
        # Level 4 -> 3: 4x4 -> 8x8
        h = self.up4_trans(h4)
        h = torch.cat([h, h3], dim=1)  # skip connection
        h = self.up4(h, t_emb)
        h = self.up4_2(h, t_emb)

        # Level 3 -> 2: 8x8 -> 16x16
        h = self.up3_trans(h)
        h = torch.cat([h, h2], dim=1)  # skip connection
        h = self.up3(h, t_emb)
        h = self.up3_2(h, t_emb)

        # Level 2 -> 1: 16x16 -> 32x32
        h = self.up2_trans(h)
        h = torch.cat([h, h1], dim=1)  # skip connection
        h = self.up2(h, t_emb)
        h = self.up2_2(h, t_emb)

        return self.out_conv(h)  # 预测噪声 ε_theta(x_t, t, cond)


# --------- 高斯 Diffusion 包装 ---------
class Diffusion(nn.Module):
    def __init__(
            self,
            model: nn.Module,
            image_size: int = 32,
            device: str = "cpu",
            timesteps: int = 1000,
            beta_start: float = 1e-4,
            beta_end: float = 0.02,
    ):
        super().__init__()
        self.model = model
        self.image_size = image_size
        self.device = device
        self.timesteps = timesteps

        # 线性 beta schedule
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], dtype=torch.float32), alphas_cumprod[:-1]], dim=0
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        self.register_buffer(
            "sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_recip_alphas", torch.sqrt(1.0 / alphas)
        )
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )

    # 从 x_0 前向加噪得到 x_t
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self._extract(
            self.sqrt_alphas_cumprod, t, x_start.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        return sqrt_alphas_cumprod_t * x_start + \
            sqrt_one_minus_alphas_cumprod_t * noise

    def _extract(self, a: torch.Tensor, t: torch.Tensor,
                 x_shape: torch.Size) -> torch.Tensor:
        """
        从长度为 T 的向量 a 中按 t（[B]）取出对应位置，并 reshape 成 [B,1,1,1]
        """
        # a: [T], t: [B] -> 需要正确索引
        batch_size = t.shape[0]
        out = a.gather(0, t)  # 从维度0索引，得到 [B]
        return out.reshape(batch_size, 1, 1, 1).to(self.device)

    # 训练时的损失：预测噪声 ε
    def p_losses(self, x_start: torch.Tensor, cond: torch.Tensor,
                 t: torch.Tensor) -> torch.Tensor:
        """
        x_start: 真实图像 x0
        cond:    VAE 输出的模糊图 x_vae（条件）
        t:       时间步 [B]
        """
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        # 模型输入：拼接 noisy 图像和条件图像
        model_input = torch.cat([x_noisy, cond], dim=1)  # [B, 6, H, W]
        pred_noise = self.model(model_input, t)
        return F.mse_loss(pred_noise, noise)

    # 反向一步 p(x_{t-1} | x_t)
    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, cond: torch.Tensor,
                 t: torch.Tensor) -> torch.Tensor:
        betas_t = self._extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x.shape)

        # 预测噪声并计算均值
        model_input = torch.cat([x, cond], dim=1)
        pred_noise = self.model(model_input, t)
        # DDPM 采样公式：x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * epsilon)
        model_mean = sqrt_recip_alphas_t * (
                x - betas_t / sqrt_one_minus_alphas_cumprod_t * pred_noise
        )

        # t=0 时不再加噪声（逐样本处理）
        posterior_variance_t = self._extract(
            self.posterior_variance, t, x.shape
        )
        noise = torch.randn_like(x)
        # 对于t=0的样本，方差设为0（不加噪声）
        nonzero_mask = (t != 0).float().reshape(-1, 1, 1, 1)
        return model_mean + nonzero_mask * torch.sqrt(posterior_variance_t) * noise

    # 给定条件图 cond，从纯噪声采样一张精修后的图
    @torch.no_grad()
    def sample(self, cond: torch.Tensor,
               steps: Optional[int] = None) -> torch.Tensor:
        """
        cond: [B, 3, 32, 32]，来自 VAE 的模糊图 x_vae
        steps: 反向步数；None 或等于 timesteps 时用全步骤，
               否则使用均匀子采样（但确保包含t=0）
        """
        batch_size = cond.size(0)
        cond = cond.to(self.device)

        if steps is None or steps == self.timesteps:
            step_indices = list(range(self.timesteps - 1, -1, -1))
        else:
            # 均匀子采样，确保包含最后一个时间步（t=0）
            step_indices = torch.linspace(
                self.timesteps - 1, 0, steps,
                dtype=torch.long, device=self.device
            )
            # 确保最后一个值是0
            step_indices[-1] = 0
            step_indices = step_indices.tolist()

        # 从高斯噪声开始（对应 t=T 时的分布）
        # 注意：由于训练时 x0 在 [0,1]，加噪后的 x_t 可能超出这个范围
        # 但这是正常的，因为扩散过程会将图像逐渐变成标准正态分布
        x = torch.randn(
            batch_size, 3, self.image_size, self.image_size,
            device=self.device
        )

        for i, step in enumerate(step_indices):
            t = torch.full(
                (batch_size,), step, device=self.device, dtype=torch.long
            )
            x = self.p_sample(x, cond, t)
            # 在每一步都进行轻微的裁剪，防止数值爆炸
            # 但不要过度裁剪，否则会影响去噪过程
            if step > 0:
                x = torch.clamp(x, -2.0, 2.0)  # 允许一定的范围
            else:
                # 最后一步（t=0）时，将输出限制在[0,1]范围内
                x = torch.clamp(x, 0.0, 1.0)

        return x
