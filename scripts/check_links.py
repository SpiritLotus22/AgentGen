"""Check inline links and simple heading anchors in the active project guides."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


def anchors(path):
    headings = re.findall(r"^#+ (.*)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}


def main():
    files = sorted(Path(".").glob("*.md")) + sorted(Path("docs").glob("*.md"))
    metadata = Path("data/source_metadata")
    files.extend([metadata / "README.md", *sorted(metadata.glob("*/SOURCE.md"))])
    checked = 0
    broken = []
    for path in files:
        for raw in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            link = urlsplit(raw)
            if link.scheme or link.netloc:
                continue
            target = path.parent / unquote(link.path) if link.path else path
            checked += 1
            if not target.exists() or (
                link.fragment
                and (not target.is_file() or unquote(link.fragment) not in anchors(target))
            ):
                broken.append(f"{path} -> {raw}")
    if broken:
        raise SystemExit("\n".join(broken))
    print(f"Checked {checked} local references in {len(files)} Markdown files")


if __name__ == "__main__":
    main()
