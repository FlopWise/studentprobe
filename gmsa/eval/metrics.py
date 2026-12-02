"""Shared evaluation code (the same code scores every method).

Fidelity to a reference output of the same prompt/seed: PSNR (over the whole clip), SSIM (Gaussian 11x11, per
frame), LPIPS (AlexNet, per frame). Reference-free: CLIP-T (ViT-L/14, mean over 8 frames), CLIP temporal
consistency (mean cosine of consecutive frames), LAION aesthetic score (the linear head VBench uses, on the same
CLIP ViT-L/14 image embedding, mean over 8 frames, 0-10 scale), DINOv2 subject consistency (VBench-style: mean of
cos(frame_i, frame_0) and cos(frame_i, frame_i-1) over every 2nd frame; VBench uses DINO-v1 ViT-B/16), RAFT motion
magnitude (optional), DINOv2 clip embedding (stored for Fréchet distance and seed diversity).
"""
import numpy as np
import torch
import torch.nn.functional as F

import os

CLIP_REPO = os.environ.get("GMSA_CLIP_PATH", "openai/clip-vit-large-patch14")   # repo id or local directory
DINO_REPO = "facebook/dinov2-base"
AES_REPO = "shunk031/aesthetics-predictor-v1-vit-large-patch14"   # LAION sa_0_4_vit_l_14_linear repack


def read_media(path):
    """uint8 array (F, H, W, 3) for videos, (1, H, W, 3) for images."""
    if path.endswith(".png"):
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))[None]
    import imageio
    r = imageio.get_reader(path, format="ffmpeg")
    fr = np.stack([f for f in r])
    r.close()
    return fr


def _gauss(ws=11, sigma=1.5, device="cuda"):
    g = torch.exp(-((torch.arange(ws, device=device) - ws // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)


def ssim(x, y, win):
    """x, y: (N, 3, H, W) in [0, 1]; returns per-image SSIM."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.conv2d(x, win, groups=3)
    mu_y = F.conv2d(y, win, groups=3)
    sxx = F.conv2d(x * x, win, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, win, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, win, groups=3) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(1)


def _proj(out):
    """transformers >= 5 returns the projected CLIP embedding in `pooler_output` of an output object."""
    return out if torch.is_tensor(out) else out.pooler_output


class Metrics:
    def __init__(self, device="cuda", motion=False):
        import lpips
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
        from gmsa.models.base import find_snapshot
        self.dev = torch.device(device)
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(self.dev).eval()
        cp = find_snapshot(CLIP_REPO)
        self.clip = CLIPModel.from_pretrained(cp, torch_dtype=torch.float16).to(self.dev).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(cp)
        dp = find_snapshot(DINO_REPO)
        self.dino = AutoModel.from_pretrained(dp, torch_dtype=torch.float16).to(self.dev).eval()
        self.dino_proc = AutoImageProcessor.from_pretrained(dp)
        self.win = _gauss(device=self.dev)
        from safetensors.torch import load_file
        sd = load_file(os.path.join(find_snapshot(AES_REPO), "model.safetensors"))
        w = [k for k in sd if k.startswith("predictor.")]
        self.aes = torch.nn.Linear(sd["predictor.weight"].shape[1], 1).to(self.dev)
        self.aes.load_state_dict({k[len("predictor."):]: sd[k].float() for k in w})
        # the head expects the OpenAI CLIP ViT-L/14 projection: check the repack carries the same weights as ours
        vp = sd.get("visual_projection.weight")
        assert vp is None or torch.allclose(vp.float(), self.clip.visual_projection.weight.float().cpu(), atol=1e-2)
        self.raft = None
        if motion:
            from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
            self.raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(self.dev).eval()

    def _t(self, arr):
        return torch.from_numpy(arr).to(self.dev).permute(0, 3, 1, 2).float() / 255.0

    @torch.no_grad()
    def fidelity(self, a, b, bs=16):
        x, y = self._t(a), self._t(b)
        mse = ((x - y) ** 2).mean().item()
        out = {"psnr": 10 * np.log10(1.0 / max(mse, 1e-12))}
        ss, lp = [], []
        for i in range(0, len(x), bs):
            ss.append(ssim(x[i:i + bs], y[i:i + bs], self.win))
            lp.append(self.lpips(x[i:i + bs] * 2 - 1, y[i:i + bs] * 2 - 1).flatten())
        out["ssim"] = torch.cat(ss).mean().item()
        out["lpips"] = torch.cat(lp).mean().item()
        return out

    def _sample(self, arr, k=8):
        idx = np.linspace(0, len(arr) - 1, min(k, len(arr))).round().astype(int)
        return arr[idx]

    @torch.no_grad()
    def clip_img(self, frames):
        inp = self.clip_proc(images=list(frames), return_tensors="pt").to(self.dev)
        e = _proj(self.clip.get_image_features(pixel_values=inp["pixel_values"].half()))
        return F.normalize(e.float(), dim=-1)

    @torch.no_grad()
    def reference_free(self, arr, text):
        out = {}
        fr = self._sample(arr, 8)
        ie = self.clip_img(fr)
        tin = self.clip_proc(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.dev)
        te = F.normalize(_proj(self.clip.get_text_features(**tin)).float(), dim=-1)
        out["clip_t"] = 100 * (ie @ te.T).mean().item()
        out["aesthetic"] = self.aes(ie).mean().item()
        if len(arr) > 1:
            allf = arr[::2]
            e = torch.cat([self.clip_img(allf[i:i + 32]) for i in range(0, len(allf), 32)])
            out["clip_temporal"] = (e[1:] * e[:-1]).sum(-1).mean().item()
            if self.raft is not None:
                out["motion"] = self.motion(arr)
        dinp = self.dino_proc(images=list(fr), return_tensors="pt").to(self.dev)
        h = self.dino(pixel_values=dinp["pixel_values"].half()).last_hidden_state[:, 0].float()
        out["dino"] = h.mean(0).cpu().numpy().round(5).tolist()
        if len(arr) > 1:
            allf = arr[::2]
            e = []
            for i in range(0, len(allf), 32):
                di = self.dino_proc(images=list(allf[i:i + 32]), return_tensors="pt").to(self.dev)
                e.append(F.normalize(self.dino(pixel_values=di["pixel_values"].half()).last_hidden_state[:, 0].float(), dim=-1))
            e = torch.cat(e)
            out["dino_consistency"] = (0.5 * ((e[1:] * e[:1]).sum(-1) + (e[1:] * e[:-1]).sum(-1))).mean().item()
        return out

    @torch.no_grad()
    def motion(self, arr, step=4, size=(256, 448)):
        x = self._t(arr[::step])
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False) * 2 - 1
        flows = []
        for i in range(0, len(x) - 1, 8):
            a, b = x[i:i + 8], x[i + 1:i + 9]
            n = min(len(a), len(b))
            f = self.raft(a[:n], b[:n])[-1]
            flows.append(f.norm(dim=1).mean((1, 2)))
        return torch.cat(flows).mean().item()
