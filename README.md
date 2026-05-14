# Iris PCA in a Lancet-Inspired Style

This small reproducible project runs principal component analysis on the classic
Iris dataset and produces six publication-style panels plus one combined
six-panel figure.

![Combined Iris PCA figure](results/iris_pca_lancet_style_combined.png)

## Outputs

The script writes:

- `results/panel_A_explained_variance.png`
- `results/panel_B_scores_pc1_pc2.png`
- `results/panel_C_biplot.png`
- `results/panel_D_pc1_distribution.png`
- `results/panel_E_pc2_distribution.png`
- `results/panel_F_loadings_heatmap.png`
- `results/iris_pca_lancet_style_combined.png`
- `results/iris_pca_lancet_style_combined.pdf`

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/iris_pca_lancet.py
```

## Figure Design

The visual style is intentionally restrained: white background, strong black
axis lines, muted teal/red/ochre grouping colors, compact panel labels, and
minimal chart ink. It is "Lancet-inspired" rather than a copy of any journal
template or branding.
