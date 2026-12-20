# Seeing Edges Through Maths

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-From%20Scratch-013243?logo=numpy&logoColor=white)

An interactive **Streamlit** web app that implements 2D convolution, edge detection, and heat-equation diffusion from first principles in **NumPy**—no black-box edge detectors (`cv2.Canny` not used). Built as a Semester 3 **Linear Algebra & Differential Equations** project at Salim Habib University.

> **Live Demo:** *[Seeing Edges Through Maths](https://seeing-edges-through-maths.streamlit.app/)*

---

## Key Features

- **Manual 2D Convolution Lab:** Edit $3 \times 3$ kernels live (`Identity`, `Box Blur`, `Gaussian`, `Sharpen`, `Sobel`, `Laplacian`) and inspect the exact patch-by-patch Frobenius inner product $\langle P, K \rangle_F$ at any pixel.
- **Gradient & Edge Detection:** Visualize horizontal/vertical derivatives ($G_x, G_y$), gradient magnitude $\|\nabla I\|$, direction field (quiver overlay), and binary thresholded edge maps.
- **1D Scanline Inspector:** Plot raw intensity $I(x)$ alongside its first ($\frac{dI}{dx}$) and second ($\frac{d^2I}{dx^2}$) derivatives to see peaks and zero-crossings directly.
- **PDE Smoothing (2D Heat Equation):** Evolve an image under $\frac{\partial I}{\partial t} = \alpha \nabla^2 I$ with an interactive stability warning ($\alpha\,\Delta t \le \frac{1}{4}$) and compare noisy vs. diffused edge maps.
- **Built-in Test Samples:** Run everything immediately using included geometric test images or upload your own PNG/JPG.

---

## Quick Start

```bash
git clone https://github.com/meur99/Seeing-Edges-Through-Maths.git
cd Seeing-Edges-Through-Maths

# Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies & run
pip install -r requirements.txt
streamlit run app.py
```

*(Update `app.py` above if your entry script uses a different filename.)*

---

## The Math at a Glance

| Concept | Course Tie-in | Implementation |
| :--- | :--- | :--- |
| **Image Matrix** | Linear Algebra | Grayscale array $I \in [0, 1]^{m \times n}$ with reflect padding |
| **Convolution** | Linear Algebra | $\text{Out}[r,c] = \sum \sum (P \odot K)$ via shifted NumPy arrays |
| **Sobel / Prewitt** | Calculus / DE | Central finite-difference approximations for $G_x, G_y$ |
| **Gradient Norm** | Vector Calculus | $\|\nabla I\| = \sqrt{G_x^2 + G_y^2}, \quad \theta = \operatorname{atan2}(G_y, G_x)$ |
| **5-Point Laplacian** | PDEs | $\nabla^2 I \approx I_{r,c+1} + I_{r,c-1} + I_{r+1,c} + I_{r-1,c} - 4I_{r,c}$ |
| **Heat Equation** | PDEs | $I^{\text{new}} = I + \alpha\,\Delta t\,\nabla^2 I$ (stable when $\alpha\,\Delta t \le 0.25$) |

---

## Repository Structure

```text
Seeing-Edges-Through-Maths/
├── app.py               # Streamlit UI, sidebar controls & tabs
├── math_engine.py       # Pure NumPy convolution, gradients & heat equation
├── visualizers.py       # Matplotlib plots (heatmaps, quiver, scanlines)
├── samples/             # Built-in test images
├── requirements.txt     # Python dependencies
└── README.md
```

*(Feel free to adjust filenames to match your repo layout.)*

---

## Team & Course Info

- **Authors:** Anusha Arif, Salma Siddiq, Muhammad Ebad ur Rehman
- **Instructor:** Mrs. Madiha Imdad
- **Institution:** Salim Habib University — Department of Emerging Science and Technologies
- **Course:** Linear Algebra & Differential Equations (Semester 3)