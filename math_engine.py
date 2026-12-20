"""Core math: every operation is plain NumPy so the arithmetic can be inspected."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

SAMPLE_DIR = Path(__file__).parent / "samples"

# ---------- image <-> matrix ----------
def to_grayscale_matrix(img):
    """PIL image (RGB/RGBA/L/P) -> (float64 in [0,1], float64 in 0-255). Alpha is composited on white."""
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img))
    if img.mode in ("RGBA", "LA", "P", "PA"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    g = np.asarray(img.convert("L"), dtype=np.float64)
    return g / 255.0, g

def pad_image(m, pad_h, pad_w, mode="reflect"):
    mode = {"zero": "constant", "replicate": "edge"}.get(mode, mode)
    if mode == "reflect" and (pad_h >= m.shape[0] or pad_w >= m.shape[1]):
        mode = "edge"
    return np.pad(m, ((pad_h, pad_h), (pad_w, pad_w)), mode=mode)

def sanitize_kernel(k, limit=1e6):
    """Guard against NaN/inf/huge user-edited values; force odd x odd shape."""
    k = np.clip(np.nan_to_num(np.asarray(k, dtype=np.float64), nan=0.0, posinf=limit, neginf=-limit), -limit, limit)
    h, w = k.shape
    return k[: h - (h % 2 == 0), : w - (w % 2 == 0)]

# ---------- convolution ----------
def conv2d_manual(m, kernel, padding="reflect", stride=1, correlate=True):
    """'Same' 2-D convolution/correlation. For each kernel tap (i,j) we add k[i,j] * (shifted image):
    out[r,c] = sum_ij K[i,j] * P[r*s+i, c*s+j]  -- exactly the sliding-window dot product.
    correlate=False flips the kernel 180 deg (true convolution)."""
    k = sanitize_kernel(kernel)
    k = k if correlate else k[::-1, ::-1]
    kh, kw = k.shape
    P = pad_image(m, kh // 2, kw // 2, padding)
    H, W = m.shape
    oh, ow = (H - 1) // stride + 1, (W - 1) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * P[i:i + (oh - 1) * stride + 1:stride, j:j + (ow - 1) * stride + 1:stride]
    return out

def patch_math(m, kernel, r, c, padding="reflect", correlate=True):
    """Exact term-by-term math at pixel (r,c): returns patch, effective kernel, products, sum."""
    k = sanitize_kernel(kernel)
    keff = k if correlate else k[::-1, ::-1]
    kh, kw = keff.shape
    P = pad_image(m, kh // 2, kw // 2, padding)
    patch = P[r:r + kh, c:c + kw]          # centred on original (r,c)
    prod = patch * keff
    return patch, keff, prod, float(prod.sum())

# ---------- kernels ----------
def _t(a): return np.array(a, dtype=np.float64)
_SX = _t([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
KERNELS = {
    "Identity": _t([[0, 0, 0], [0, 1, 0], [0, 0, 0]]),
    "Box Blur": np.ones((3, 3)) / 9,
    "Gaussian 3x3": _t([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16,
    "Sharpen": _t([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
    "Sobel X": _SX, "Sobel Y": _SX.T,
    "Laplacian": _t([[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
}
# Divide by these so gx, gy approximate the true derivative dI/dx (pixel spacing h=1).
_NORM = 8.0

def compute_gradients(m, operator="sobel", padding="reflect"):
    """Returns gx, gy, magnitude, angle (rad). Row index grows downward, so gy = dI/d(row).
    For 'laplacian', gx/gy are d2I/dx2, d2I/dy2 and magnitude = |laplacian|."""
    op = operator.lower()
    if op == "laplacian":
        gx = conv2d_manual(m, _t([[0, 0, 0], [1, -2, 1], [0, 0, 0]]), padding)
        gy = conv2d_manual(m, _t([[0, 1, 0], [0, -2, 0], [0, 1, 0]]), padding)
        return gx, gy, np.abs(gx + gy), np.zeros_like(m)
    if op != "sobel":
        raise ValueError("operator must be 'sobel' or 'laplacian'")
    kx = _SX / _NORM
    gx = conv2d_manual(m, kx, padding)
    gy = conv2d_manual(m, kx.T, padding)
    return gx, gy, np.hypot(gx, gy), np.arctan2(gy, gx)

def zero_crossings(lap, min_jump):
    """Mark pixels where the signed Laplacian changes sign between neighbours (right / down)
    and the jump |a-b| exceeds min_jump (suppresses noise-level crossings in flat areas)."""
    H, W = lap.shape
    zc = np.zeros((H, W), bool)
    for dr, dc in ((0, 1), (1, 0)):
        a, b = lap[:H - dr, :W - dc], lap[dr:, dc:]
        cross = (a * b < 0) & (np.abs(a - b) > min_jump)
        pick_a = np.abs(a) <= np.abs(b)          # keep the pixel closest to zero
        zc[:H - dr, :W - dc] |= cross & pick_a
        zc[dr:, dc:] |= cross & ~pick_a
    return zc

# ---------- heat equation ----------
def laplacian_5pt(u, boundary="reflect"):
    p = pad_image(u, 1, 1, boundary)
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * u

def heat_equation_diffuse(m, alpha=0.15, dt=0.1, steps=10, boundary="reflect", n_snap=4):
    """Explicit Euler / FTCS: u^{n+1} = u^n + alpha*dt*Lap(u^n), grid spacing h=1.
    2-D stability requires alpha*dt/h^2 <= 1/4. Returns (final, [(step, array)...], stable, ratio)."""
    ratio = alpha * dt
    stable = ratio <= 0.25
    u = m.astype(np.float64).copy()
    snaps_at = set(np.unique(np.linspace(0, steps, n_snap).round().astype(int)))
    snaps = [(0, u.copy())] if 0 in snaps_at else []
    with np.errstate(all="ignore"):
        for n in range(1, steps + 1):
            u = np.clip(np.nan_to_num(u + ratio * laplacian_5pt(u, boundary)), -1e6, 1e6)
            if n in snaps_at: snaps.append((n, u.copy()))
    return u, snaps, stable, ratio

# ---------- synthetic samples ----------
def generate_samples(size=256):
    SAMPLE_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    if not (SAMPLE_DIR / "shapes.png").exists():
        im = Image.new("L", (size, size), 30); d = ImageDraw.Draw(im)
        d.ellipse([30, 30, 120, 120], fill=220); d.rectangle([140, 40, 220, 110], fill=150)
        d.polygon([(40, 220), (110, 140), (180, 220)], fill=255); d.line([(190, 150), (240, 240)], fill=200, width=4)
        im.save(SAMPLE_DIR / "shapes.png")
    if not (SAMPLE_DIR / "checkerboard.png").exists():
        y, x = np.indices((size, size)); cb = (((x // 32) + (y // 32)) % 2) * 200 + 28
        cb[:, :16] = 255; Image.fromarray(cb.astype(np.uint8)).save(SAMPLE_DIR / "checkerboard.png")
    if not (SAMPLE_DIR / "noisy_text.png").exists():
        im = Image.new("L", (size, size), 235); d = ImageDraw.Draw(im)
        d.text((20, 40), "EDGE  DETECTION", fill=20); d.text((20, 80), "dI/dx  Laplacian", fill=20)
        d.rectangle([20, 130, 230, 220], outline=20, width=3); d.line([(20, 130), (230, 220)], fill=20, width=2)
        a = np.asarray(im, float) + rng.normal(0, 25, (size, size))
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(SAMPLE_DIR / "noisy_text.png")
