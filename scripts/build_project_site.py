"""Build the static project guide without shipping a fake hosted analyzer or private inputs."""

from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]


def build_site(destination: Path | None = None) -> Path:
    """Copy only approved HTML, shared brand artwork and attributed screenshots into the Pages artifact."""
    target = (destination or ROOT / '_site').resolve()
    if target != (ROOT / '_site').resolve():
        raise ValueError('The project-site build destination must be the repository _site directory.')
    target.mkdir(exist_ok=True)
    for name in ('index.html', 'getting-started.html', 'research.html', 'style.css'):
        shutil.copyfile(ROOT / 'site' / name, target / name)
    brand = target / 'assets' / 'brand'
    screenshots = target / 'assets' / 'screenshots'
    brand.mkdir(parents=True, exist_ok=True)
    screenshots.mkdir(parents=True, exist_ok=True)
    kit = ROOT / 'dashboard' / 'public' / 'assets' / 'brand'
    for original, name in (
        ('logos/ForkSight-AI-Horizontal-On-Dark.svg', 'logo-dark.svg'),
        ('web/favicon.svg', 'favicon.svg'),
    ):
        shutil.copyfile(kit / original, brand / name)
    for name in ('cctv-analysis.png', 'settings-light.png', 'settings-dark.png'):
        shutil.copyfile(ROOT / 'docs' / 'assets' / 'screenshots' / name, screenshots / name)
    fonts = target / 'assets' / 'fonts'
    fonts.mkdir(parents=True, exist_ok=True)
    for name in ('inter-latin-400-normal.woff2', 'inter-latin-600-normal.woff2', 'LICENSE'):
        shutil.copyfile(ROOT / 'site' / 'assets' / 'fonts' / name, fonts / name)
    (target / '.nojekyll').write_text('', encoding='utf-8')
    return target


if __name__ == '__main__':
    print(build_site())
