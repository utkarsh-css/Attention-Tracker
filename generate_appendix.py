"""Generate Appendix.md with full project source listing."""
import os
from pathlib import Path

EXTENSIONS = {".py", ".txt", ".md", ".spec"}
SKIP_DIRS = {"__pycache__", ".venv", ".venv311", "build", "dist", "data", "logs", "screenshots"}

TARGETS = [
    "src",
    "main.py",
    "demo.py",
    "gui.py",
    "setup.py",
    "setup_all.py",
    "requirements.txt",
    "requirements-optional.txt",
    "RealTimeAttentionTracker.spec",
]


def collect_files(base_dir: Path) -> list[Path]:
    files: list[Path] = []
    for target in TARGETS:
        target_path = base_dir / target
        if target_path.is_file():
            files.append(target_path)
        elif target_path.is_dir():
            for root, dirs, names in os.walk(target_path):
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                for name in names:
                    path = Path(root) / name
                    if path.suffix in EXTENSIONS and not name.endswith(".pyc"):
                        files.append(path)
    return sorted(files, key=lambda p: str(p.relative_to(base_dir)).lower())


def lang_for(path: Path) -> str:
    return {
        ".py": "python",
        ".md": "markdown",
        ".txt": "text",
        ".spec": "text",
    }.get(path.suffix, "text")


def write_file_to_markdown(file_path: Path, base_dir: Path, out_file) -> None:
    relative_path = file_path.relative_to(base_dir)
    out_file.write(f"## `{relative_path.as_posix()}`\n\n")
    out_file.write(f"```{lang_for(file_path)}\n")
    content = file_path.read_text(encoding="utf-8")
    out_file.write(content)
    if not content.endswith("\n"):
        out_file.write("\n")
    out_file.write("```\n\n")


def generate_appendix() -> Path:
    base_dir = Path(__file__).resolve().parent
    output_file = base_dir / "Appendix.md"
    files = collect_files(base_dir)

    with open(output_file, "w", encoding="utf-8") as out:
        out.write("# Appendix: Source Code Listing\n\n")
        out.write(
            "This appendix lists the complete source code for the "
            "**Real-time User Attentiveness Detection System** "
            "(video-based attention tracker).\n\n"
        )
        out.write("## Table of Contents\n\n")
        for path in files:
            out.write(f"- `{path.relative_to(base_dir).as_posix()}`\n")
        out.write("\n---\n\n")

        for path in files:
            write_file_to_markdown(path, base_dir, out)

    return output_file


if __name__ == "__main__":
    out_path = generate_appendix()
    print(f"Appendix generated: {out_path}")
