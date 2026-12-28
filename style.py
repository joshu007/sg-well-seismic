"""Estilo común de figuras (paleta categórica validada, tipografía sobria)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "figure.dpi": 110, "savefig.dpi": 220,
    "savefig.bbox": "tight", "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})

def panel(ax, letter):
    t = ax.get_title(loc="left")
    ax.set_title(f"({letter}) {t}" if t else f"({letter})", loc="left")
