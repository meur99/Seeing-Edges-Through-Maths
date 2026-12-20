"""Matplotlib figure builders. Each returns (fig, ax)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap

def prep_display(a, mode):
    """Safe normalization (no divide-by-zero). Returns (array, cmap, vmin, vmax)."""
    a = np.nan_to_num(np.asarray(a, dtype=float))
    if mode == "signed diverging":
        m = max(np.abs(a).max(), 1e-12); return a, "RdBu_r", -m, m
    if mode == "min-max":
        lo, hi = a.min(), a.max(); hi = hi if hi - lo > 1e-12 else lo + 1e-12
        return (a - lo) / (hi - lo), "gray", 0, 1
    return np.clip(np.abs(a), 0, 1), "gray", 0, 1

def to_uint8(a, mode):
    img, _, vmin, vmax = prep_display(a, mode)
    return (np.clip((img - vmin) / (vmax - vmin), 0, 1) * 255).astype(np.uint8)

def _show(ax, a, title, mode="abs + clip", box=None):
    img, cmap, vmin, vmax = prep_display(a, mode)
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=10); ax.axis("off")
    if box:
        r, c, kh, kw = box
        ax.add_patch(Rectangle((c - kw / 2 + .5 - .5 + .0, r - kh / 2 + .0), kw, kh, fill=False, ec="red", lw=1.5))

def side_by_side(orig, proc, titles=("Original  I", "Processed"), mode="abs + clip", box=None):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    _show(ax[0], orig, titles[0], "abs + clip", box); _show(ax[1], proc, titles[1], mode, box)
    fig.tight_layout(); return fig, ax

def grid(panels, ncols=2):
    """panels: list of (array, title, mode)."""
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), squeeze=False)
    for ax in axes.ravel(): ax.axis("off")
    for ax, (a, t, mo) in zip(axes.ravel(), panels): _show(ax, a, t, mo)
    fig.tight_layout(); return fig, axes

def _heat(ax, M, title, cmap="viridis", fmt="{:.2f}"):
    ax.imshow(M, cmap=cmap); ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    lo, hi = M.min(), M.max()
    for (i, j), v in np.ndenumerate(M):
        dark = (v - lo) / (hi - lo + 1e-12) < 0.5 if cmap == "viridis" else False
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="w" if dark else "k")

def patch_diagram(patch, keff, prod, total, out_patch, r, c):
    """Patch ⊙ Kernel -> term-by-term products -> Sum = Output[r,c]."""
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    _heat(ax[0], patch, f"Input patch around ({r},{c})")
    _heat(ax[1], keff, "Kernel K (as applied)", "coolwarm", "{:.3g}")
    _heat(ax[2], prod, "Products  P ⊙ K", "coolwarm", "{:.3f}")
    _heat(ax[3], out_patch, f"Output neighbourhood\nOutput[{r},{c}] = {total:.4f}")
    ax[3].add_patch(Rectangle((out_patch.shape[1] // 2 - .5, out_patch.shape[0] // 2 - .5), 1, 1, fill=False, ec="red", lw=2))
    fig.tight_layout(); return fig, ax

def quiver_plot(gray, gx, gy, r0, r1, c0, c1, step=3):
    crop = gray[r0:r1, c0:c1]; ux, uy = gx[r0:r1, c0:c1], gy[r0:r1, c0:c1]
    ys, xs = np.mgrid[0:crop.shape[0]:step, 0:crop.shape[1]:step]
    u, v = ux[::step, ::step], uy[::step, ::step]
    mx = max(np.hypot(u, v).max(), 1e-12)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(crop, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.quiver(xs, ys, u, v, color="red", angles="xy", scale_units="xy", scale=mx / step, width=0.004)
    ax.set_title("Gradient field: arrows point toward brighter", fontsize=9); return fig, ax

def zero_cross_plot(lap, zc, r0, r1, c0, c1):
    """Signed Laplacian (red +, blue -) on a crop, with zero-crossings overlaid in black."""
    L = lap[r0:r1, c0:c1]; m = max(np.abs(L).max(), 1e-12)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(L, cmap="RdBu_r", vmin=-m, vmax=m, interpolation="nearest")
    z = zc[r0:r1, c0:c1]
    ax.imshow(np.ma.masked_where(~z, np.ones(z.shape)), cmap=ListedColormap(["black"]), vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("Signed ∇²I (red +, blue −), zero-crossings in black", fontsize=9); ax.axis("off")
    return fig, ax

def profile_plot(line, label, second=False):
    """I(x) and dI/dx (central diff); with second=True also d2I/dx2 = I[x+1]-2I[x]+I[x-1]."""
    d = np.gradient(line)
    rows = [(line, "k", "I"), (d, "r", "dI/dx")]
    if second:
        d2 = np.zeros_like(line, dtype=float); d2[1:-1] = line[2:] - 2 * line[1:-1] + line[:-2]
        rows.append((d2, "b", "d²I/dx²"))
    fig, ax = plt.subplots(len(rows), 1, figsize=(5, 4.5), sharex=True)
    for a, (y, col, name) in zip(ax, rows):
        a.plot(y, col); a.set_ylabel(name)
        if name != "I": a.axhline(0, c="gray", lw=.5)
    ax[0].set_title(f"Scanline: {label}"); ax[-1].set_xlabel("position (px)")
    fig.tight_layout(); return fig, ax

def heat_strip(snaps, dt, ncols=4):
    nrows = -(-len(snaps) // ncols)
    fig, ax = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), squeeze=False)
    for a in ax.ravel(): a.axis("off")
    for a, (n, u) in zip(ax.ravel(), snaps):
        a.imshow(np.clip(u, 0, 1), cmap="gray", vmin=0, vmax=1); a.set_title(f"step {n}  (t={n * dt:.2f})", fontsize=10)
    fig.tight_layout(); return fig, ax
