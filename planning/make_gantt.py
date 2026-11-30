"""Generate gantt-option-a.drawio. Edit ROWS and rerun: python3 planning/make_gantt.py"""
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, TypeAlias
from xml.sax.saxutils import escape

START: date = date(2026, 11, 25)
END: date = date(2027, 1, 24)
DAYS: int = (END - START).days + 1
LBL_W: int = 360
DAY_W: int = 18
ROW_H: int = 26
HDR_H: int = 22
X0: int = 20
Y0: int = 60
OUT: Path = Path(__file__).with_name("gantt-option-a.drawio")

PHASE_COLOURS: dict[str, tuple[str, str]] = {
    "0": ("#dae8fc", "#6c8ebf"),
    "1": ("#d5e8d4", "#82b366"),
    "2": ("#ffe6cc", "#d79b00"),
    "3": ("#e1d5e7", "#9673a6"),
}
REF_COLOURS: tuple[str, str] = ("#f8cecc", "#b85450")

Row: TypeAlias = tuple[str, str, Optional[date], Optional[date], Optional[str]]


def day(month: int, dom: int) -> date:
    """Date inside the plan window: January is 2027, the rest 2026."""
    return date(2027 if month == 1 else 2026, month, dom)


# (kind, label, start, end, phase). kind: phase | task | gpu | ms | ref
ROWS: list[Row] = [
    ("phase", "0  Foundations", None, None, "0"),
    ("task", "Get updated code from Zihan", day(11, 25), day(12, 2), "0"),
    ("task", "Implement Eq. 11 (spread over 5 layers)", day(11, 25), day(12, 6), "0"),
    ("gpu", "GPU: DOME baseline rerun, NQ", day(12, 2), day(12, 8), "0"),
    ("ms", "Test bed fixed (T5-base or T5-large)", day(12, 8), None, "0"),
    ("phase", "1  RQ1: golden layers in GR", None, None, "1"),
    ("task", "Implement LGA for T5 decoder", day(12, 2), day(12, 13), "1"),
    ("task", "Fix 10% proxy / 90% held-out split", day(12, 7), day(12, 9), "1"),
    ("gpu", "GPU: per-layer sweep (RQ1a, RQ1d, RQ1e)", day(12, 9), day(12, 20), "1"),
    ("task", "LGA vs patching vs random (RQ1b, RQ1c)", day(12, 14), day(12, 23), "1"),
    ("ms", "RQ1 results frozen", day(12, 23), None, "1"),
    ("phase", "2  RQ2 Option A: cycling top-k layers", None, None, "2"),
    ("task", "Sequential-round harness (fixed vs cycling)", day(12, 16), day(12, 27), "2"),
    ("gpu", "GPU: incremental fine-tuning baseline", day(12, 21), day(1, 3), "2"),
    ("gpu", "GPU: N rounds, fixed vs cycling (RQ2a-c)", day(12, 28), day(1, 6), "2"),
    ("gpu", "GPU: k sweep (RQ2d)", day(1, 4), day(1, 10), "2"),
    ("ms", "All experiments frozen", day(1, 10), None, "2"),
    ("phase", "3  Writing and submission", None, None, "3"),
    ("task", "Related work + method draft", day(12, 21), day(1, 3), "3"),
    ("task", "Results, figures, significance tests", day(1, 7), day(1, 14), "3"),
    ("ms", "SIGIR 2027 abstract", day(1, 14), None, "3"),
    ("task", "Full draft and revision", day(1, 11), day(1, 21), "3"),
    ("ms", "SIGIR 2027 paper", day(1, 21), None, "3"),
    ("task", "arXiv posting", day(1, 22), day(1, 24), "3"),
    ("phase", "Reference dates", None, None, None),
    ("ref", "WWW 2027 workshops (not targeted)", day(1, 4), None, None),
    ("ref", "Christmas / New Year", day(12, 25), day(1, 1), None),
]


class Canvas:
    """Collects drawio vertex cells."""

    def __init__(self) -> None:
        self.cells: list[str] = []

    def add(self, value: str, style: str, x: int, y: int, w: int, h: int) -> None:
        cell_id: str = f"c{len(self.cells) + 2}"
        text: str = escape(value, {'"': "&quot;"})
        self.cells.append(
            f'<mxCell id="{cell_id}" value="{text}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )


def dx(d: date) -> int:
    """Left x of the column for day d."""
    return X0 + LBL_W + (d - START).days * DAY_W


def span(s: date, e: date) -> int:
    """Width of an inclusive date range."""
    return ((e - s).days + 1) * DAY_W


def draw_header(cv: Canvas, body_y: int, body_h: int) -> None:
    """Title, month row, day row, weekend shading and Monday gridlines."""
    cv.add("DOME to golden layers: plan Option A, 25 Nov 2026 to 24 Jan 2027 (research 3 days/week)",
           "text;fontSize=16;fontStyle=1;align=left;verticalAlign=middle;", X0, 15, LBL_W + DAYS * DAY_W, 30)
    cv.add("Task", "rounded=0;fillColor=#f5f5f5;strokeColor=#666666;fontStyle=1;align=left;spacingLeft=6;",
           X0, Y0, LBL_W, 2 * HDR_H)
    d: date = START
    while d <= END:
        nxt: date = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        last: date = min(nxt - timedelta(1), END)
        cv.add(d.strftime("%B %Y"), "rounded=0;fillColor=#f5f5f5;strokeColor=#666666;fontStyle=1;",
               dx(d), Y0, span(d, last), HDR_H)
        d = nxt
    i: int
    for i in range(DAYS):
        d = START + timedelta(i)
        weekend: bool = d.weekday() >= 5
        cv.add(str(d.day), f"rounded=0;fontSize=8;strokeColor=#999999;fillColor={'#e6e6e6' if weekend else '#ffffff'};",
               dx(d), Y0 + HDR_H, DAY_W, HDR_H)
        if weekend:
            cv.add("", "rounded=0;fillColor=#f2f2f2;strokeColor=none;", dx(d), body_y, DAY_W, body_h)
        if d.weekday() == 0:
            cv.add("", "rounded=0;fillColor=#cccccc;strokeColor=none;", dx(d), body_y, 1, body_h)


def draw_row(cv: Canvas, r: int, row: Row, body_y: int) -> None:
    """One label plus its bar, milestone or reference mark."""
    kind: str
    label: str
    s: Optional[date]
    e: Optional[date]
    ph: Optional[str]
    kind, label, s, e, ph = row
    y: int = body_y + r * ROW_H
    fill: str
    stroke: str
    fill, stroke = PHASE_COLOURS.get(ph or "", REF_COLOURS)
    if kind == "phase":
        band: str = fill if ph else "#eeeeee"
        cv.add(label, f"rounded=0;fillColor={band};strokeColor=none;fontStyle=1;align=left;spacingLeft=6;opacity=70;",
               X0, y, LBL_W + DAYS * DAY_W, ROW_H)
        return
    assert s is not None
    cv.add(label, "text;align=left;spacingLeft=18;verticalAlign=middle;fontSize=11;", X0, y, LBL_W, ROW_H)
    diamond: str = "rhombus;labelPosition=right;verticalLabelPosition=middle;align=left;spacingLeft=2;fontSize=9;"
    if kind in ("task", "gpu") and e is not None:
        look: str = "dashed=1;dashPattern=4 2;fillColor=#ffffff;" if kind == "gpu" else f"fillColor={fill};"
        cv.add("", f"rounded=1;{look}strokeColor={stroke};strokeWidth=2;", dx(s), y + 5, span(s, e), ROW_H - 10)
    elif kind == "ms":
        cv.add(s.strftime("%d %b"), f"{diamond}fillColor={stroke};strokeColor={stroke};", dx(s) + 2, y + 6, 14, 14)
    elif kind == "ref" and e is not None:
        cv.add("", f"rounded=0;fillColor={fill};strokeColor={stroke};opacity=60;", dx(s), y + 5, span(s, e), ROW_H - 10)
    elif kind == "ref":
        cv.add(s.strftime("%d %b"), f"{diamond}fillColor=#ffffff;strokeColor={stroke};dashed=1;", dx(s) + 2, y + 6, 14, 14)


def draw_legend(cv: Canvas, ly: int) -> None:
    """Legend under the chart."""
    cv.add("", "rounded=1;fillColor=#d5e8d4;strokeColor=#82b366;strokeWidth=2;", X0, ly, 40, 14)
    cv.add("Hands-on work (research days)", "text;align=left;fontSize=10;", X0 + 45, ly - 3, 200, 20)
    cv.add("", "rounded=1;dashed=1;dashPattern=4 2;fillColor=#ffffff;strokeColor=#82b366;strokeWidth=2;",
           X0 + 250, ly, 40, 14)
    cv.add("GPU run, runs unattended on non-research days too", "text;align=left;fontSize=10;",
           X0 + 295, ly - 3, 300, 20)
    cv.add("", "rhombus;fillColor=#82b366;strokeColor=#82b366;", X0 + 600, ly, 14, 14)
    cv.add("Milestone / deadline. Red line: today", "text;align=left;fontSize=10;", X0 + 620, ly - 3, 250, 20)
    cv.add("Grey columns: weekends. 3 research days/week, about 26 days in total.",
           "text;align=left;fontSize=10;fontColor=#666666;", X0, ly + 20, 600, 20)


def main() -> None:
    cv: Canvas = Canvas()
    body_y: int = Y0 + 2 * HDR_H
    body_h: int = len(ROWS) * ROW_H
    draw_header(cv, body_y, body_h)
    r: int
    row: Row
    for r, row in enumerate(ROWS):
        draw_row(cv, r, row, body_y)
    cv.add("", "rounded=0;fillColor=#ff0000;strokeColor=none;", dx(START) + DAY_W // 2, body_y, 2, body_h)
    ly: int = body_y + body_h + 15
    draw_legend(cv, ly)
    page_w: int = X0 * 2 + LBL_W + DAYS * DAY_W
    xml: str = (
        '<mxfile host="app.diagrams.net"><diagram id="gantt" name="Gantt Option A">'
        f'<mxGraphModel dx="1400" dy="900" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
        f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{page_w}" pageHeight="{ly + 80}" math="0" shadow="0">'
        '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cv.cells)
        + "</root></mxGraphModel></diagram></mxfile>\n"
    )
    OUT.write_text(xml)
    print(f"wrote {OUT} ({len(cv.cells)} cells)")


if __name__ == "__main__":
    main()
