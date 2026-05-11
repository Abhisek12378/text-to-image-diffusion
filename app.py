import torch
import torch.nn as nn
import math
import json
import spaces
import gradio as gr
from transformers import CLIPTokenizer, CLIPTextModel

# ============================================================
# Model Architecture
# ============================================================

class TimestepEmbedding(nn.Module):
    def __init__(self, d_model, time_emb_dim):
        super().__init__()
        self.linear1 = nn.Linear(d_model, time_emb_dim)
        self.linear2 = nn.Linear(time_emb_dim, time_emb_dim)
        self.silu = nn.SiLU()

    def forward(self, t):
        half_dim = self.linear1.in_features // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        emb = self.linear1(emb)
        emb = self.silu(emb)
        emb = self.linear2(emb)
        return emb

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
        self.silu = nn.SiLU()

    def forward(self, x, t_emb):
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.silu(x)
        t = self.time_proj(t_emb)
        t = self.silu(t)
        t = t[:, :, None, None]
        x = x + t
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.silu(x)
        x = x + self.residual_conv(residual)
        return x

class CrossAttention(nn.Module):
    def __init__(self, channels, context_dim, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = channels // n_heads
        self.W_q = nn.Linear(channels, channels)
        self.W_k = nn.Linear(context_dim, channels)
        self.W_v = nn.Linear(context_dim, channels)
        self.W_o = nn.Linear(channels, channels)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x, context):
        batch, channels, H, W = x.shape
        residual = x
        x = self.norm(x)
        x = x.view(batch, channels, H * W)
        x = x.permute(0, 2, 1)
        Q = self.W_q(x)
        K = self.W_k(context)
        V = self.W_v(context)
        Q = Q.view(batch, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch, -1, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(batch, -1, channels)
        out = self.W_o(out)
        out = out.permute(0, 2, 1)
        out = out.view(batch, channels, H, W)
        return out + residual

class UNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, context_dim=512, time_emb_dim=512):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.time_embedding = TimestepEmbedding(d_model=c3, time_emb_dim=time_emb_dim)
        self.init_conv = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)

        self.enc_res1 = ResidualBlock(c1, c1, time_emb_dim)
        self.enc_attn1 = CrossAttention(c1, context_dim)
        self.down1 = nn.Conv2d(c1, c1, kernel_size=4, stride=2, padding=1)

        self.enc_res2 = ResidualBlock(c1, c2, time_emb_dim)
        self.enc_attn2 = CrossAttention(c2, context_dim)
        self.down2 = nn.Conv2d(c2, c2, kernel_size=4, stride=2, padding=1)

        self.enc_res3 = ResidualBlock(c2, c3, time_emb_dim)
        self.enc_attn3 = CrossAttention(c3, context_dim)
        self.down3 = nn.Conv2d(c3, c3, kernel_size=4, stride=2, padding=1)

        self.bot_res1 = ResidualBlock(c3, c3, time_emb_dim)
        self.bot_attn = CrossAttention(c3, context_dim)
        self.bot_res2 = ResidualBlock(c3, c3, time_emb_dim)

        self.up3 = nn.ConvTranspose2d(c3, c3, kernel_size=4, stride=2, padding=1)
        self.dec_res3 = ResidualBlock(c3 + c3, c2, time_emb_dim)
        self.dec_attn3 = CrossAttention(c2, context_dim)

        self.up2 = nn.ConvTranspose2d(c2, c2, kernel_size=4, stride=2, padding=1)
        self.dec_res2 = ResidualBlock(c2 + c2, c1, time_emb_dim)
        self.dec_attn2 = CrossAttention(c1, context_dim)

        self.up1 = nn.ConvTranspose2d(c1, c1, kernel_size=4, stride=2, padding=1)
        self.dec_res1 = ResidualBlock(c1 + c1, c1, time_emb_dim)
        self.dec_attn1 = CrossAttention(c1, context_dim)

        self.final_conv = nn.Conv2d(c1, in_channels, kernel_size=1)

    def forward(self, x, t, context):
        t_emb = self.time_embedding(t)
        x = self.init_conv(x)

        x = self.enc_res1(x, t_emb)
        x = self.enc_attn1(x, context)
        skip1 = x
        x = self.down1(x)

        x = self.enc_res2(x, t_emb)
        x = self.enc_attn2(x, context)
        skip2 = x
        x = self.down2(x)

        x = self.enc_res3(x, t_emb)
        x = self.enc_attn3(x, context)
        skip3 = x
        x = self.down3(x)

        x = self.bot_res1(x, t_emb)
        x = self.bot_attn(x, context)
        x = self.bot_res2(x, t_emb)

        x = self.up3(x)
        x = torch.cat([x, skip3], dim=1)
        x = self.dec_res3(x, t_emb)
        x = self.dec_attn3(x, context)

        x = self.up2(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.dec_res2(x, t_emb)
        x = self.dec_attn2(x, context)

        x = self.up1(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.dec_res1(x, t_emb)
        x = self.dec_attn1(x, context)

        x = self.final_conv(x)
        return x

# ============================================================
# Noise Scheduler
# ============================================================

class NoiseScheduler:
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02, device='cpu'):
        self.num_timesteps = num_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

# ============================================================
# Load Model on CPU (ZeroGPU gives GPU only during function call)
# ============================================================

device = torch.device('cpu')

with open("config.json", "r") as f:
    config = json.load(f)

clip_model_name = config["clip_model"]
clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
clip_text_model = CLIPTextModel.from_pretrained(clip_model_name).to(device)
clip_text_model.eval()
for param in clip_text_model.parameters():
    param.requires_grad = False

model = UNet(
    in_channels=config["in_channels"],
    base_channels=config["base_channels"],
    context_dim=config["context_dim"],
    time_emb_dim=config["time_emb_dim"]
).to(device)

model.load_state_dict(torch.load("unet_final.pt", map_location=device))
model.eval()

# ============================================================
# Generation Function
# ============================================================

@spaces.GPU
@torch.no_grad()
def generate(prompt, num_steps=200, guidance_scale=1.5):
    if not prompt.strip():
        return None

    gpu_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.to(gpu_device)
    clip_text_model.to(gpu_device)

    scheduler = NoiseScheduler(
        num_timesteps=config["num_timesteps"],
        beta_start=config["beta_start"],
        beta_end=config["beta_end"],
        device=gpu_device
    )

    tokens = clip_tokenizer(prompt, padding="max_length", max_length=77,
                            truncation=True, return_tensors="pt").to(gpu_device)
    text_emb = clip_text_model(**tokens).last_hidden_state

    uncond_tokens = clip_tokenizer("", padding="max_length", max_length=77,
                                   truncation=True, return_tensors="pt").to(gpu_device)
    uncond_emb = clip_text_model(**uncond_tokens).last_hidden_state

    img_size = config["img_size"]
    image = torch.randn(1, 3, img_size, img_size, device=gpu_device)
    timesteps = torch.linspace(999, 0, int(num_steps), dtype=torch.long, device=gpu_device)

    for i, t in enumerate(timesteps):
        t_batch = t.unsqueeze(0)
        noise_pred_text = model(image, t_batch, text_emb)
        noise_pred_uncond = model(image, t_batch, uncond_emb)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        alpha_bar_t = scheduler.alpha_bars[t.long()]
        beta_t = scheduler.betas[t.long()]

        if i + 1 < len(timesteps):
            alpha_bar_prev = scheduler.alpha_bars[timesteps[i + 1].long()]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=gpu_device)

        pred_x0 = (image - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
        pred_x0 = pred_x0.clamp(-1, 1)
        dir_xt = torch.sqrt(1 - alpha_bar_prev) * noise_pred
        image = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt

        if t > 0:
            noise = torch.randn_like(image) * 0.3
            sigma = torch.sqrt(beta_t)
            image = image + sigma * noise
    image = (image.squeeze(0).cpu() * 0.5 + 0.5).clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()
    
    # Upscale from 64×64 to 512×512 for better display
    from PIL import Image
    image = (image * 255).astype("uint8")
    image = Image.fromarray(image)
    image = image.resize((512, 512), Image.LANCZOS)
    return image

# ============================================================
# Gradio Interface
# ============================================================

examples = [
    ["a pizza on a table", 200, 1.5],
    ["a red car on the road", 200, 1.5],
    ["a bird flying in the blue sky", 200, 1.5],
    ["a dog running in the grass", 200, 1.5],
    ["a red bus on a street", 200, 1.5],
    ["a boat on the water", 200, 1.5],
]

demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", placeholder="Describe an image..."),
        gr.Slider(minimum=50, maximum=300, value=200, step=10, label="Denoising Steps"),
        gr.Slider(minimum=0.5, maximum=3.0, value=1.5, step=0.1, label="Guidance Scale"),
    ],
    outputs=gr.Image(label="Generated Image", type="numpy"),
    title="Text-to-Image Diffusion Model",
    description="U-Net diffusion model built entirely from scratch using PyTorch. Trained on COCO Captions (118K images). Architecture: U-Net with cross-attention for text conditioning via CLIP. 35M parameters, 64×64 resolution. Every component — noise scheduler, U-Net, cross-attention, DDIM sampling — was implemented from scratch.",
    examples=examples,
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch()