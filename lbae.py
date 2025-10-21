# train_lbae_on_simp.py
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import trange

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# -------------------------
# Config
# -------------------------
NPZ_FILE = "diverse_simp_dataset.npz"   # your file
MODEL_OUT = "lbae_simp.pth"
RECON_DIR = "recon_examples"
os.makedirs(RECON_DIR, exist_ok=True)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# Training hyperparams (adjustable)
ZDIM = 128
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 80
TAU0 = 1.0           # initial Gumbel-Softmax temperature
TAU_MIN = 0.3
BIN_REG_WEIGHT = 1e-2
PRINT_EVERY = 1

# -------------------------
# Utility: reshape logic (your exact mapping)
# -------------------------
def reshape_density_to_30x50(raw_vec):
    """Your mapping: if 3000 → repeat to 6000 then reshape (1500,4) -> mean -> (30,50)"""
    raw = np.asarray(raw_vec)
    if raw.size == 3000:
        raw6000 = np.repeat(raw, 2)  # duplicate to 6000
    else:
        raw6000 = raw.copy()
    # safety check
    if raw6000.size != 6000:
        raise ValueError(f"Unexpected vector length after duplication: {raw6000.size}")
    arr1500x4 = raw6000.reshape((1500, 4))
    arr1500 = arr1500x4.mean(axis=1)
    img30x50 = arr1500.reshape((30, 50))
    return img30x50.astype(np.float32)

# -------------------------
# Dataset wrapper
# -------------------------
class SIMPDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path, allow_pickle=True)
        densities = data["densities"]
        metadata = data.get("metadata", None)
        imgs = []
        for i, d in enumerate(densities):
            try:
                img = reshape_density_to_30x50(d)
            except Exception as e:
                # skip problematic entries but print for debugging
                print(f"Skipping index {i} due to reshape error: {e}")
                continue
            # normalize per image to [0,1]
            mn, mx = img.min(), img.max()
            if mx - mn > 1e-8:
                img = (img - mn) / (mx - mn)
            imgs.append(img)
        if len(imgs) == 0:
            raise RuntimeError("No images loaded from dataset — check npz contents and reshape logic.")
        self.images = np.stack(imgs, axis=0)  # shape (N, 30, 50)
    def __len__(self): return self.images.shape[0]
    def __getitem__(self, idx):
        x = self.images[idx]
        x = torch.from_numpy(x[None, :, :]).float()  # (1,30,50)
        return x

# -------------------------
# Model: Encoder / Decoder / LBAE
# -------------------------
class Encoder(nn.Module):
    def __init__(self, zdim=128):
        super().__init__()
        # input: (B,1,30,50)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # -> (32,15,25)
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),                            # -> (64,8,13)
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc = nn.Linear(64 * 8 * 13, zdim)
    def forward(self, x):
        h = self.conv(x)
        logits = self.fc(h)      # logits for Bernoulli p
        return logits

class Decoder(nn.Module):
    def __init__(self, zdim=64):
        super().__init__()
        self.fc = nn.Linear(zdim, 64 * 8 * 13)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=(1, 0)),  # -> (~15,25)
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, 2, 1, output_padding=(0, 1))    # -> (~31,50)
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 64, 8, 13)
        logits = self.deconv(h)
        # --- FIX: crop or resize to exactly (30,50) ---
        logits = logits[:, :, :30, :50]  # crop extra row
        return logits


def sample_relaxed_bernoulli(logits, tau=1.0, eps=1e-8):
    # logits shape (B, zdim)
    U = torch.rand_like(logits)
    g = -torch.log(-torch.log(U + eps) + eps)
    y = torch.sigmoid((logits + g) / tau)
    return y

def hard_threshold(x, thresh=0.5):
    return (x > thresh).float()

class LBAE(nn.Module):
    def __init__(self, zdim=64):
        super().__init__()
        self.encoder = Encoder(zdim)
        self.decoder = Decoder(zdim)
    def forward(self, x, tau=1.0, hard=False):
        logits = self.encoder(x)                # (B, zdim)
        z_relaxed = sample_relaxed_bernoulli(logits, tau=tau)  # (B, zdim)
        recon_logits = self.decoder(z_relaxed)  # (B,1,30,50)
        if hard:
            z_hard = hard_threshold(z_relaxed)
            recon_logits_hard = self.decoder(z_hard)
            return recon_logits, z_relaxed, z_hard, recon_logits_hard, logits
        return recon_logits, z_relaxed, logits

# -------------------------
# Training routine
# -------------------------
def train(npz_path):
    # load data
    ds = SIMPDataset(npz_path)
    print("Dataset size:", len(ds))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)

    model = LBAE(zdim=ZDIM).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss(reduction='sum')

    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        tau = max(TAU_MIN, TAU0 * (0.98 ** (epoch - 1)))  # anneal
        for xb in loader:
            xb = xb.to(DEVICE)              # (B,1,30,50)
            opt.zero_grad()
            recon_logits, z_relaxed, logits = model(xb, tau=tau)
            recon_loss = criterion(recon_logits, xb)   # sum over pixels & batch
            p = torch.sigmoid(logits)
            bin_reg = (p * (1.0 - p)).sum()            # small when p near 0 or 1
            loss = recon_loss + BIN_REG_WEIGHT * bin_reg #* xb.shape[0]
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(ds)
        history.append(avg_loss)
        if epoch % PRINT_EVERY == 0:
            print(f"Epoch {epoch}/{EPOCHS}  avg_loss_per_sample={avg_loss:.4f}  tau={tau:.3f}")
        # save a reconstruction every few epochs
        if epoch % 5 == 0 or epoch == EPOCHS:
            save_recon_examples(model, ds, epoch, tau)
    # final save
    torch.save(model.state_dict(), MODEL_OUT)
    print("Model saved to", MODEL_OUT)
    # plot loss
    plt.figure(); plt.plot(history, marker='o'); plt.xlabel("epoch"); plt.ylabel("avg loss per sample"); plt.show()
    return model

# -------------------------
# Save reconstruction examples
# -------------------------
def save_recon_examples(model, dataset, epoch, tau):
    model.eval()
    with torch.no_grad():
        # pick first 8 examples (or random)
        nshow = min(8, len(dataset))
        xb = torch.stack([dataset[i] for i in range(nshow)]).to(DEVICE)
        recon_logits, z_relaxed, logits = model(xb, tau=tau, hard=False)
        recon_rel = torch.sigmoid(recon_logits).cpu().numpy()
        z_hard = hard_threshold(z_relaxed)
        recon_hard = torch.sigmoid(model.decoder(z_hard)).cpu().numpy()
        orig = xb.cpu().numpy()
    # create figure and save
    fig, axes = plt.subplots(3, nshow, figsize=(nshow*2.0, 3.0))
    for i in range(nshow):
        axes[0, i].imshow(orig[i, 0], cmap="gray_r", origin="lower")
        axes[0, i].axis('off')
        axes[1, i].imshow(recon_rel[i, 0], cmap="gray_r", origin="lower")
        axes[1, i].axis('off')
        axes[2, i].imshow(recon_hard[i, 0], cmap="gray_r", origin="lower")
        axes[2, i].axis('off')
    axes[0,0].set_ylabel("orig")
    axes[1,0].set_ylabel("relaxed")
    axes[2,0].set_ylabel("hard")
    plt.suptitle(f"Epoch {epoch} reconstructions (tau={tau:.3f})")
    fname = os.path.join(RECON_DIR, f"recon_epoch_{epoch}.png")
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved reconstructions to", fname)

# -------------------------
# Run training
# -------------------------
if __name__ == "__main__":
    model = train(NPZ_FILE)
