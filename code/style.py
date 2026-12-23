"""One look for every figure on the site (colours of assets/style.css)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, GOLD, GREY, LIGHT = "#0b0b0b", "#d99a00", "#8a8a84", "#d8d8d2"
DPI = 200


def use():
    """Apply the shared style; call once before plotting."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": LIGHT, "grid.linewidth": 0.7,
        "xtick.color": INK, "ytick.color": INK, "lines.linewidth": 2, "lines.markersize": 5.5,
        "legend.frameon": False, "legend.fontsize": 9, "figure.facecolor": "white",
        "savefig.dpi": DPI,
    })
    return plt


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
