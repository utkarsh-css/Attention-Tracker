"""
Generate Appendix in required '''CODE: format and a 10–15 page PDF.
"""
from __future__ import annotations

from pathlib import Path
from fpdf import FPDF
from fpdf.enums import XPos, YPos

BASE_DIR = Path(__file__).resolve().parent
PROJECT_TITLE = "Real-time User Attentiveness Detection System"
TARGET_MIN_PAGES = 10
TARGET_MAX_PAGES = 15
FONT_FAMILY = "Times"  # Times New Roman (core PDF font)
FONT_SIZE = 12
LINE_HEIGHT_MM = 6.0
TOP_MARGIN = 15
BOTTOM_MARGIN = 24  # room for title + page number
WRAP_CHARS = 70


def module_header(title: str, subtitle: str, description: str) -> str:
    bar = "-" * len(subtitle)
    return f"/**\n* {title}\n* {bar}\n* {description}\n*/"


# (header_title, header_subtitle, header_desc, file, start_line, end_line)  — 1-based inclusive
SECTIONS: list[tuple[str, str, str, str, int, int]] = [
    (
        "Main Entry Point",
        "main.py",
        "CLI launcher: argument parsing, component init, and frame pipeline.",
        "main.py",
        7,
        114,
    ),
    (
        "Main Processing Pipeline",
        "main.py",
        "Initializes detectors, camera capture, and per-frame attentiveness scoring.",
        "main.py",
        116,
        207,
    ),
    (
        "Demo Application",
        "demo.py",
        "Real-time demo wiring face, gaze, pose, fusion, and scoring modules.",
        "demo.py",
        1,
        88,
    ),
    (
        "GUI Launcher",
        "gui.py",
        "Starts the PySide6 desktop interface for live monitoring.",
        "gui.py",
        1,
        24,
    ),
    (
        "GUI Processing Thread",
        "main_window.py",
        "Background thread: camera capture and multimodal attentiveness pipeline.",
        "src/gui/main_window.py",
        31,
        105,
    ),
    (
        "Face Detection Module",
        "face_detection.py",
        "Multi-backend face detection (MediaPipe, OpenCV, optional DeepFace/dlib).",
        "src/core/face_detection.py",
        1,
        95,
    ),
    (
        "Gaze Estimation Module",
        "gaze_estimation.py",
        "Estimates eye-gaze direction from facial landmarks via MediaPipe face mesh.",
        "src/core/gaze_estimation.py",
        1,
        78,
    ),
    (
        "Head Pose Estimation Module",
        "pose_estimation.py",
        "Estimates pitch, yaw, and roll for head-orientation attentiveness cues.",
        "src/core/pose_estimation.py",
        1,
        72,
    ),
    (
        "Behavioral Cues Module",
        "behavioral_cues.py",
        "Detects blinks, yawns, and movement patterns linked to fatigue/attention.",
        "src/core/behavioral_cues.py",
        1,
        78,
    ),
    (
        "Multimodal Fusion Module",
        "multimodal_fusion.py",
        "Fuses gaze, pose, and behavioral features into one attention score.",
        "src/core/multimodal_fusion.py",
        1,
        88,
    ),
    (
        "Attentiveness Scoring Module",
        "attentiveness_scoring.py",
        "Weighted attention score, temporal smoothing, and session metrics.",
        "src/core/attentiveness_scoring.py",
        20,
        115,
    ),
    (
        "Robust Attentiveness Calculator",
        "robust_attentiveness.py",
        "Production scoring with calibration, hysteresis, and signal-quality trust.",
        "src/core/robust_attentiveness.py",
        97,
        215,
    ),
    (
        "Configuration Module",
        "config.py",
        "Camera, GPU, model, privacy, and performance settings dataclasses.",
        "src/utils/config.py",
        11,
        68,
    ),
]


def read_lines(path: Path, start: int, end: int) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = max(1, start)
    end = min(end, len(lines))
    return lines[start - 1 : end]


def build_code_body(max_lines: int) -> list[str]:
    body: list[str] = []
    for title, subtitle, desc, rel, start, end in SECTIONS:
        path = BASE_DIR / rel
        if not path.exists():
            continue
        chunk = read_lines(path, start, end)
        block: list[str] = [
            module_header(title, subtitle, desc),
            *chunk,
            "",
        ]
        if len(body) + len(block) > max_lines:
            remaining = max_lines - len(body)
            if remaining > 8:
                body.extend(block[:remaining])
            break
        body.extend(block)
    return body


def wrap_code_document(code_lines: list[str]) -> str:
    inner = "\n".join(code_lines)
    return f"'''CODE:\n{inner}\n'''"


class AppendixPDF(FPDF):
    def __init__(self, project_title: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.project_title = project_title
        self._code_mode = False

    def footer(self) -> None:
        self.set_y(-18)
        self.set_font(FONT_FAMILY, "", FONT_SIZE)
        self.set_text_color(0, 0, 0)
        self.cell(0, 6, f'"{self.project_title}"', align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 6, str(self.page_no()), align="C")

    def lines_per_page(self) -> int:
        usable = self.h - TOP_MARGIN - BOTTOM_MARGIN
        return max(1, int(usable / LINE_HEIGHT_MM))

    def _wrap_line(self, line: str, max_chars: int = WRAP_CHARS) -> list[str]:
        if len(line) <= max_chars:
            return [line]
        parts: list[str] = []
        while line:
            parts.append(line[:max_chars])
            line = line[max_chars:]
        return parts

    def write_code_document(self, document: str) -> None:
        self.set_auto_page_break(auto=True, margin=BOTTOM_MARGIN)
        self.set_margins(14, TOP_MARGIN, 14)
        self.add_page()
        self.set_font(FONT_FAMILY, "", FONT_SIZE)
        col_w = self.w - self.l_margin - self.r_margin

        for raw_line in document.splitlines():
            line = raw_line.replace("\t", "    ")
            safe = line.encode("latin-1", errors="replace").decode("latin-1")
            if safe == "":
                safe = " "
            for piece in self._wrap_line(safe):
                if self.get_y() > self.h - BOTTOM_MARGIN:
                    self.add_page()
                    self.set_font(FONT_FAMILY, "", FONT_SIZE)
                self.set_x(self.l_margin)
                self.cell(col_w, LINE_HEIGHT_MM, piece, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def count_display_lines(document: str) -> int:
    pdf = AppendixPDF(PROJECT_TITLE)
    total = 0
    for raw_line in document.splitlines():
        line = raw_line.replace("\t", "    ")
        safe = line.encode("latin-1", errors="replace").decode("latin-1")
        if safe == "":
            safe = " "
        total += len(pdf._wrap_line(safe))
    return total


def estimate_pages(document: str) -> int:
    pdf = AppendixPDF(PROJECT_TITLE)
    display_lines = count_display_lines(document)
    return max(1, (display_lines + pdf.lines_per_page() - 1) // pdf.lines_per_page())


def tune_line_budget() -> int:
    """Pick max code lines so PDF stays within 10–15 pages."""
    lo, hi = 120, 550
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        doc = wrap_code_document(build_code_body(mid))
        pages = estimate_pages(doc)
        if pages < TARGET_MIN_PAGES:
            lo = mid + 1
            best = mid
        elif pages > TARGET_MAX_PAGES:
            hi = mid - 1
        else:
            return mid
        best = mid
    return best


def main() -> None:
    max_lines = tune_line_budget()
    code_lines = build_code_body(max_lines)
    document = wrap_code_document(code_lines)
    pages = estimate_pages(document)

    txt_path = BASE_DIR / "Appendix_Formatted.txt"
    txt_path.write_text(document, encoding="utf-8")

    pdf_path = BASE_DIR / "Appendix.pdf"
    pdf = AppendixPDF(PROJECT_TITLE)
    pdf.write_code_document(document)
    pdf.output(str(pdf_path))

    print(f"Wrote {txt_path} ({len(code_lines)} code lines)")
    print(f"Wrote {pdf_path} (~{pages} pages, target {TARGET_MIN_PAGES}-{TARGET_MAX_PAGES})")


if __name__ == "__main__":
    main()
