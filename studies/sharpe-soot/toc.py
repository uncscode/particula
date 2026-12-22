"""Draw only the gallery square through scripts.render_literature_tocs."""

from importlib import import_module

if __name__ == "__main__":
    plots = import_module(f"{__package__}.figures")
    plots.IMAGES.mkdir(parents=True, exist_ok=True)
    plots.gallery(plots.IMAGES)
