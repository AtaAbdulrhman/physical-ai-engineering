# Setup

You have three options. Pick one; you can switch later.

| Option | Install time | Good for | GPU |
|---|---|---|---|
| **A. Google Colab** | 0 min | trying it out, any laptop, training in weeks 3-5 | free T4 |
| **B. Your computer with `uv`** | ~5 min | the full course, offline work | optional |
| **C. Your computer with plain `pip`** | ~5 min | if you already manage Python your own way | optional |

Week 1 runs fine on any laptop without a GPU. From week 3 we train neural networks; Colab's free GPU is enough.
Week 7 uses an NVIDIA Jetson, but it's optional: everything there also runs on a normal Linux PC.

---

## A. Google Colab (nothing to install)

1. Open any notebook on GitHub and click the **Open in Colab** badge at the top.
2. Run the first code cell. It downloads the course and installs what it needs (about 30 seconds).
3. Go! For notebooks with videos, **Runtime ▸ Change runtime type ▸ T4 GPU** makes rendering much faster.

## B. Your computer, with `uv` (recommended)

[`uv`](https://docs.astral.sh/uv/) is a fast Python installer. It creates a private environment for this course so nothing clashes with your other projects.

```bash
# 1. install uv (macOS / Linux). On Windows see https://docs.astral.sh/uv/getting-started/installation/
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. get the course
git clone https://github.com/AtaAbdulrhman/physical-ai-engineering.git
cd physical-ai-engineering

# 3. create the environment and install everything (Python 3.12 is downloaded if needed)
uv sync                      # week 1
uv sync --extra learning     # week 2 onwards: adds LeRobot + PyTorch (a bigger download)

# 4. check that everything works
uv run python setup/diagnostics.py

# 5. start Jupyter
uv run jupyter lab
```

In Jupyter, open `week1/day1.ipynb`. In VS Code or Cursor, open the folder and select the `.venv` Python as the notebook kernel.

## C. Your computer, with `pip`

```bash
git clone https://github.com/AtaAbdulrhman/physical-ai-engineering.git
cd physical-ai-engineering
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .               # week 1
pip install -e ".[learning]"  # week 2 onwards: adds LeRobot + PyTorch
python setup/diagnostics.py
jupyter lab
```

---

## Did it work?

`setup/diagnostics.py` checks Python, MuJoCo, off-screen rendering and your GPU, and tells you what to fix.
If something fails, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
