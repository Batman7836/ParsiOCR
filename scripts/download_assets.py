"""Download local offline KaTeX bundle and fallback Vazirmatn font into assets/."""

from __future__ import annotations

import io
import sys
import tarfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KATEX_DIR = PROJECT_ROOT / "assets" / "katex"
FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

KATEX_VERSION = "0.16.11"
KATEX_TARBALL_URL = (
    f"https://github.com/KaTeX/KaTeX/releases/download/v{KATEX_VERSION}/katex.tar.gz"
)
VAZIRMATN_URLS = {
    "Vazirmatn-Regular.ttf": (
        "https://github.com/rastikerdar/vazirmatn/raw/master/fonts/ttf/Vazirmatn-Regular.ttf"
    ),
    "Vazirmatn-Bold.ttf": (
        "https://github.com/rastikerdar/vazirmatn/raw/master/fonts/ttf/Vazirmatn-Bold.ttf"
    ),
}


def download_katex() -> None:
    KATEX_DIR.mkdir(parents=True, exist_ok=True)
    if (KATEX_DIR / "katex.min.js").exists() and (KATEX_DIR / "katex.min.css").exists():
        print(f"KaTeX already present in {KATEX_DIR}")
        return

    print(f"Downloading KaTeX v{KATEX_VERSION} from {KATEX_TARBALL_URL} ...")
    with urllib.request.urlopen(KATEX_TARBALL_URL, timeout=60) as resp:
        data = resp.read()

    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            # Strip leading 'katex/' directory from tarball paths
            rel = Path(member.name)
            if rel.parts and rel.parts[0] == "katex":
                rel = Path(*rel.parts[1:])
            if not rel.parts:
                continue
            # Keep minified JS/CSS and woff2/woff/ttf font files
            if rel.as_posix() in ("katex.min.css", "katex.min.js") or (
                rel.parts[0] == "fonts" and rel.suffix in (".woff2", ".woff", ".ttf")
            ):
                target = KATEX_DIR / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                if extracted is not None:
                    target.write_bytes(extracted.read())

    print(f"Installed local KaTeX bundle into {KATEX_DIR}")


def download_vazirmatn() -> None:
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in VAZIRMATN_URLS.items():
        target = FONTS_DIR / filename
        if target.exists() and target.stat().st_size > 0:
            print(f"Font already present: {target.name}")
            continue
        print(f"Downloading {filename} ...")
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                target.write_bytes(resp.read())
            print(f"Saved {target}")
        except Exception as exc:
            print(f"Warning: could not download {filename}: {exc}", file=sys.stderr)


def main() -> None:
    download_katex()
    download_vazirmatn()
    print(
        "\nNote: Place 'BNazanin.ttf' (and optionally 'BNazaninBold.ttf') into "
        f"{FONTS_DIR} to use B Nazanin as the primary Persian typeface."
    )


if __name__ == "__main__":
    main()
