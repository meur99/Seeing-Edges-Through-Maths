import io
import numpy as np, pandas as pd, streamlit as st
from PIL import Image
import math_engine as me, visualizers as vz

st.set_page_config(page_title="Convolution & Edge Lab", layout="wide")
me.generate_samples()
SAMPLES = sorted(p.name for p in me.SAMPLE_DIR.glob("*.png"))
boundary = "reflect"   # fixed: mirrors pixels at the border, so no false edges appear there

@st.cache_data
def load_gray(data, name, maxdim):
    img = Image.open(io.BytesIO(data)) if data else Image.open(me.SAMPLE_DIR / name)
    img.load(); img.thumbnail((maxdim, maxdim), Image.LANCZOS)
    return me.to_grayscale_matrix(img)[0]

@st.cache_data
def cached_conv(g, k, boundary, correlate): return me.conv2d_manual(g, k, boundary, 1, correlate)

@st.cache_data
def cached_heat(g, alpha, dt, steps, boundary): return me.heat_equation_diffuse(g, alpha, dt, steps, boundary)

def png_button(arr, mode, label, key):
    buf = io.BytesIO(); Image.fromarray(vz.to_uint8(arr, mode)).save(buf, "PNG")
    st.download_button(label, buf.getvalue(), "processed.png", "image/png", key=key)

def show(fig, center=False):
    """Single figure at the same width as one Tab-1 panel (half the page); optionally centred."""
    if center: st.columns([1, 2, 1])[1].pyplot(fig)
    else: st.columns(2)[0].pyplot(fig)

# ---------- sidebar ----------
with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Upload image", ["png", "jpg", "jpeg", "webp"])
    sample = st.selectbox("…or sample image", SAMPLES)
    maxdim = st.slider("Max working dimension (px)", 128, 512, 256, 32)
try:
    gray = load_gray(up.getvalue() if up else None, sample, maxdim)
except Exception as e:
    st.error(f"Could not read image: {e}"); st.stop()
H, W = gray.shape
st.title("Convolution & Edge Detection Lab")
st.caption(f"Image as a {H}×{W} matrix of floats in [0,1] • boundary = {boundary}")

if "kernel" not in st.session_state: st.session_state.update(kernel=me.KERNELS["Sobel X"].copy(), kv=0)
def set_kernel(k): st.session_state.kernel = np.array(k, float); st.session_state.kv += 1

def resize_kernel(k, nr, nc):
    """New nr x nc kernel; existing values stay centred, new cells are 0."""
    out = np.zeros((nr, nc)); r, c = min(k.shape[0], nr), min(k.shape[1], nc)
    o0, o1, k0, k1 = (nr - r) // 2, (nc - c) // 2, (k.shape[0] - r) // 2, (k.shape[1] - c) // 2
    out[o0:o0 + r, o1:o1 + c] = k[k0:k0 + r, k1:k1 + c]
    return out

t1, t2, t3, t4 = st.tabs(["1 · Convolution inspector", "2 · Edges & gradients", "3 · Heat equation (PDE)", "4 · How it works"])

# ---------- Tab 1 ----------
with t1:
    st.markdown("**Choose a preset or edit the kernel** (odd-sized, NaN/∞ are sanitized).")
    left, _ = st.columns([2, 3])                    # keeps the whole kernel area compact
    with left:
        labels = list(me.KERNELS) + ["Reset kernel"]
        for i in range(0, len(labels), 4):          # max 4 buttons per row
            for cx, lb in zip(st.columns(4), labels[i:i + 4]):
                if cx.button(lb, key=f"p_{lb}"):
                    set_kernel(me.KERNELS["Sobel X" if lb == "Reset kernel" else lb]); st.rerun()
        opts, cur = [1, 3, 5, 7], st.session_state.kernel.shape
        z1, z2 = st.columns(2)
        nr = z1.selectbox("Kernel rows", opts, index=opts.index(cur[0]))
        nc = z2.selectbox("Kernel cols", opts, index=opts.index(cur[1]))
        if (nr, nc) != cur: set_kernel(resize_kernel(st.session_state.kernel, nr, nc)); st.rerun()
        kdf = pd.DataFrame(st.session_state.kernel, columns=[str(j + 1) for j in range(nc)])
        ed = st.data_editor(kdf, key=f"ke{st.session_state.kv}", hide_index=True, num_rows="fixed",
                            column_config={c: st.column_config.NumberColumn(width="small", format="%g") for c in kdf.columns})
    K = me.sanitize_kernel(ed.values); kh, kw = K.shape
    mode = "signed diverging" if abs(K.sum()) < 1e-9 else "abs + clip"   # auto: zero-sum kernels give +/- values
    if abs(K.sum()) > 1e-9: st.caption(f"Kernel sum = {K.sum():.3g} (≠0 ⇒ passes the DC / average brightness)")
    else: st.caption("Kernel sum = 0 ⇒ flat regions map to 0 (derivative-type kernel)")
    correlate = st.checkbox("Cross-correlation (no kernel flip)", True,
                            help="Unchecked = true convolution (kernel rotated 180°). Affects this tab only.")
    out = cached_conv(gray, K, boundary, correlate)
    a, b = st.columns(2)
    r = a.slider("row r", 0, H - 1, H // 2); c = b.slider("col c", 0, W - 1, W // 2)
    fig, _ = vz.side_by_side(gray, out, ("Original I", "Output (K ⋆ I)"), mode, box=(r, c, kh, kw)); st.pyplot(fig)
    patch, keff, prod, total = me.patch_math(gray, K, r, c, boundary, correlate)
    op = me.pad_image(out, kh // 2, kw // 2, boundary)[r:r + kh, c:c + kw]
    st.latex(r"\text{Out}[r,c]=\sum_{i,j} P_{ij}\,K_{ij}=\langle P,K\rangle_F = " + f"{total:.4f}")
    fig, _ = vz.patch_diagram(patch, keff, prod, total, op, r, c); st.pyplot(fig)
    png_button(out, mode, "Download Processed Image", "dl1")

# ---------- Tab 2 ----------
with t2:
    fig, _ = vz.grid([(gray, "Original image I", "abs + clip")], ncols=1); show(fig)
    cA, cB, _ = st.columns(3)
    opname = cA.selectbox("Operator", ["Sobel", "Laplacian"])
    thr = cB.slider("Edge threshold (fraction of max)", 0.0, 1.0, 0.25, 0.01)
    gx, gy, mag, ang = me.compute_gradients(gray, opname, boundary)
    mx = max(mag.max(), 1e-12)
    is_lap = opname == "Laplacian"
    lap = gx + gy                                  # signed Laplacian (Laplacian operator only)
    if is_lap:
        edges = me.zero_crossings(lap, thr * mx)
        lab = ("∂²I/∂x²", "∂²I/∂y²", "|∇²I|", "Zero-crossings of ∇²I")
    else:
        edges = mag >= thr * mx
        lab = ("Gx = ∂I/∂x", "Gy = ∂I/∂y", "‖∇I‖", "Binary edge map (‖∇I‖ ≥ threshold)")
    fig, _ = vz.grid([(gx, lab[0], "signed diverging"), (gy, lab[1], "signed diverging"),
                      (mag, lab[2], "min-max"), (edges.astype(float), lab[3], "abs + clip")]); st.pyplot(fig)
    png_button(edges.astype(float), "abs + clip", "Download Processed Image", "dl2")
    if is_lap:
        st.info("Red/blue lobes sit on either side of an edge. The edge itself is the zero-crossing between them.")
    with st.expander("Gradient vector field (quiver)" if not is_lap else "Laplacian sign map & zero-crossings"):
        big = max(H, W)
        q1, q2, q3 = st.columns(3)
        cr = q1.slider("crop centre row", 0, H - 1, H // 2); cc = q2.slider("crop centre col", 0, W - 1, W // 2)
        half = q3.slider("half-size (px)", 8, big // 2, max(big // 4, 8))
        r0, r1, c0, c1 = max(cr - half, 0), min(cr + half, H), max(cc - half, 0), min(cc + half, W)
        if is_lap:
            fig, _ = vz.zero_cross_plot(lap, edges, r0, r1, c0, c1); show(fig, True)
            st.caption("Sign change of ∇²I marks where the slope is steepest (peak of |dI/dx|).")
        else:
            step = max(1, max(r1 - r0, c1 - c0) // 30)     # ~30 arrows across the crop
            fig, _ = vz.quiver_plot(gray, gx, gy, r0, r1, c0, c1, step); show(fig, True)
            st.caption("θ = atan2(Gy, Gx); arrows point toward brighter pixels, perpendicular to edges. "
                       "Max half-size shows the whole image.")
    with st.expander("1-D intensity profile"):
        p1, p2 = st.columns(2)
        orient = p1.radio("Scanline", ["horizontal (row)", "vertical (column)"], horizontal=True)
        if orient.startswith("h"):
            idx = p2.slider("row", 0, H - 1, H // 2); line, lbl = gray[idx, :], f"row {idx}"
        else:
            idx = p2.slider("column", 0, W - 1, W // 2); line, lbl = gray[:, idx], f"column {idx}"
        fig, _ = vz.profile_plot(line, lbl, second=is_lap); show(fig, True)

# ---------- Tab 3 ----------
with t3:
    s1, s2, s3, s4 = st.columns(4)
    alpha = s1.slider("diffusivity α", 0.01, 2.0, 0.5, 0.01)
    dt = s2.slider("step Δt", 0.01, 1.0, 0.2, 0.01)
    N = s3.slider("iterations N", 1, 100, 10)
    sigma = s4.slider("added noise σ", 0.0, 0.3, 0.08, 0.01)
    noisy = np.clip(gray + np.random.default_rng(1).normal(0, sigma, gray.shape), 0, 1) if sigma > 0 else gray
    final, snaps, stable, ratio = cached_heat(noisy, alpha, dt, N, boundary)
    (st.success if stable else st.error)(
        f"α·Δt = {ratio:.3f}  " + ("≤ 0.25 → explicit scheme is stable." if stable else
        "> 0.25 → UNSTABLE (CFL/von Neumann violated): reduce α or Δt."))
    st.latex(r"\frac{\partial I}{\partial t}=\alpha\nabla^2 I\;\Rightarrow\; I^{n+1}=I^n+\alpha\Delta t\,\nabla_h^2 I^n,\quad \alpha\Delta t\le \tfrac14")
    fig, _ = vz.heat_strip(snaps, dt); st.pyplot(fig)
    raw_m = me.compute_gradients(noisy, "sobel", boundary)[2]
    dif_m = me.compute_gradients(final, "sobel", boundary)[2]
    sc = max(raw_m.max(), dif_m.max(), 1e-12)              # one shared scale for an honest comparison
    fig, _ = vz.grid([(raw_m / sc, "Sobel ‖∇I‖: noisy, no diffusion", "abs + clip"),
                      (dif_m / sc, f"Sobel ‖∇I‖: after {N} heat steps", "abs + clip")]); st.pyplot(fig)
    st.caption("Both panels share one brightness scale. Diffusion for time t ≈ Gaussian blur with σ = √(2αt).")
    png_button(dif_m / sc, "abs + clip", "Download Processed Image", "dl3")

# ---------- Tab 4 ----------
with t4:
    st.subheader("1 · Convolution and kernels")
    st.markdown(r"""
An image is a grid of numbers (0 = black, 1 = white). A **kernel** is a small grid of weights, here 3×3. To get one output pixel:

1. Lay the kernel over the 3×3 **patch** of pixels around it.
2. Multiply each pixel by the weight above it (9 products).
3. Add the 9 products. That sum is the new pixel.

Doing this at every pixel is **convolution** (strictly *cross-correlation* here, because the kernel is not flipped).
""")
    st.latex(r"\text{Out}[r,c]=\sum_{i}\sum_{j}P_{ij}\,K_{ij}")
    st.markdown(r"""
This is a **dot product**: write the patch and the kernel as two lists of 9 numbers, multiply matching entries, add them up. The four heatmaps in Tab 1 show exactly this: *patch → kernel → products → sum*.

**Tiny example** (Sobel X on a patch where every row goes dark, dark, bright):
""")
    st.latex(r"(-1)(.1)+0(.1)+(1)(.9)\;+\;(-2)(.1)+0(.1)+(2)(.9)\;+\;(-1)(.1)+0(.1)+(1)(.9)=3.2")
    st.markdown(r"""
A big number means a strong dark→bright jump from left to right. A flat patch would give 0.

**What the weights add up to matters.** A flat patch of brightness $c$ gives the output $c\times(\text{sum of weights})$.

| Kernel type | Weights sum to | Flat areas become | Effect | Examples |
|---|---|---|---|---|
| Non-zero sum | 1 | unchanged | blur or sharpen, overall brightness is kept | Box, Gaussian, Sharpen, Identity |
| Zero sum | 0 | 0 | reacts only to *change* | Sobel, Laplacian |
| Any other sum | e.g. 2 | scaled by that number | image gets brighter or darker | custom kernels |

That is why zero-sum kernels are used to find edges, and why Tab 1 switches to red/blue colours (positive/negative) for them. At the image border the app mirrors the pixels (reflect padding) so the kernel always has neighbours.
""")

    st.subheader("2 · Sobel, Laplacian and edges")
    st.markdown(r"""
**Sobel** measures the *slope* of brightness (first derivative). It uses two kernels: $G_x$ (change left→right) and $G_y$ (change top→bottom). Each one smooths across the edge and takes a difference along it:
""")
    st.latex(r"G_x:\ \begin{bmatrix}1\\2\\1\end{bmatrix}\begin{bmatrix}-1&0&1\end{bmatrix}")
    st.markdown(r"""
- **Gradient vector** $(G_x, G_y)$: points toward the brighter side, at right angles to the edge. Its length $\|\nabla I\|=\sqrt{G_x^2+G_y^2}$ is the **edge strength** and its angle $\theta=\text{atan2}(G_y,G_x)$ is the direction. The quiver plot draws these arrows.

**Laplacian** measures how the slope itself *changes* (second derivative): "average of the 4 neighbours minus the centre". Across an edge it gives a positive lobe on one side and a negative lobe on the other.
- **Zero-crossing:** the edge sits exactly where the value flips sign. The app marks pixels where the sign flips by more than your threshold.

| | Sobel | Laplacian |
|---|---|---|
| Derivative | 1st (slope) | 2nd (change of slope) |
| Kernels | 2 ($G_x$, $G_y$) | 1 |
| Output | vector: strength + direction | one signed number, no direction |
| Edge appears as | a **peak** in $\|\nabla I\|$ | a **zero-crossing** between + and − |
| Noise | fairly tolerant | very sensitive |
| Edge lines | thicker bands | thin lines |
| Best for | edge strength and orientation | exact edge position |
""")

    st.subheader("3 · The heat equation (PDE)")
    st.latex(r"\frac{\partial I}{\partial t}=\alpha\,\nabla^2 I")
    st.markdown(r"""
Treat brightness like temperature. The equation says: *each pixel changes at a rate proportional to how different it is from its neighbours.* A pixel brighter than its neighbours cools down, a darker one warms up. $\alpha$ is how fast heat spreads.

On the computer we step through time in small jumps $\Delta t$, reusing the Laplacian from section 2:
""")
    st.latex(r"I^{\text{new}}=I+\alpha\,\Delta t\,\nabla^2 I")
    st.markdown(r"""
**What it does to the image**
- Smooths and blurs it a little more with every step.
- Noise (tiny, fast-changing speckles) disappears first, while large edges fade slowly.
- After a very long time the picture becomes flat at its average brightness.
- It matches a Gaussian blur with $\sigma=\sqrt{2\alpha t}$, the same smoothing as Tab 1's Gaussian kernel.

**Stability:** the steps are only trustworthy if $\alpha\,\Delta t\le 0.25$. Above that, errors grow each step and the image turns to garbage (Tab 3 warns you).

**Why use it before edge detection:** derivatives exaggerate noise. Diffusing first calms the noise, so Tab 3's edge map is cleaner.
""")
