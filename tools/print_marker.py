"""Regenerate the vector placement sheet with Python, OpenCV and ReportLab."""

from pathlib import Path
import cv2
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm

out = Path(__file__).resolve().parents[1] / "output/pdf/PAUL-table-marker.pdf"
out.parent.mkdir(exist_ok=True, parents=True)
c = Canvas(str(out), pagesize=letter, invariant=True)
c.setTitle("PAUL | SO-101 table calibration")
c.setAuthor("Damascus")
INK = "#231d2c"
ACCENT = "#693b83"
FAINT = "#b5a8bf"
MUTED = "#554b60"


def text(x, y, value, pt=10, bold=False, color=INK, center=False):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", pt)
    (c.drawCentredString if center else c.drawString)(x * mm, y * mm, value)


def line(x, y, a, b, color=FAINT, width=0.65):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x * mm, y * mm, a * mm, b * mm)


def arrow(x, y, a, b):
    line(x, y, a, b, ACCENT, 1.5)
    line(a - 2.5, b + 1.5, a, b, ACCENT, 1.5)
    line(a - 2.5, b - 1.5, a, b, ACCENT, 1.5)


# The base footprint is an approximate top view from the SO-101 URDF, in mm.
# The pan axis sits at x = 38.8353 mm. Only its crosshair is a datum.
x = 144
y = 211
my = y - 150
text(14, 260, "DAMASCUS   /   PAUL STUDIO", 9, True, ACCENT)
text(14, 245, "Table marker", 24, True)
text(14, 236, "SO-101    /    LeSlider    /    Gemini 2", 10, False, MUTED)
line(14, 229, 76, 229)
sections = [
    (
        216,
        "01   Print at actual size",
        [
            "Use US Letter, 100% scale.",
            "Turn off Fit to page. Check",
            "both edges of the black",
            "square. Each must be 80 mm.",
        ],
    ),
    (
        177,
        "02   Mark rail home",
        [
            "Pick a repeatable parking spot.",
            "Line up two marks on the fixed",
            "rail and the carriage. Use pen",
            "or the tabs above, clear of",
            "the moving parts. This is 0 mm.",
        ],
    ),
    (
        134,
        "03   Fix the marker to the table",
        [
            "Cut along the dashed outline.",
            "Tape the white border flat on",
            "the block and tray surface.",
            "Point +X straight ahead. Keep",
            "all four corners in view.",
        ],
    ),
    (
        92,
        "04   Measure at home",
        [
            "Measure from the shoulder",
            "axis to the marker center.",
            "Enter Forward, Right and",
            "Base drop in PAUL Studio.",
            "Check the pivot in Mask.",
        ],
    ),
    (
        51,
        "05   After a sideways move",
        [
            "Enter From home in mm.",
            "Use + for right and - for left.",
            "Recheck Mask. Keep the",
            "carriage still during each take.",
        ],
    ),
]
for height, title, lines in sections:
    text(14, height, title, 11, True, ACCENT)
    for i, s in enumerate(lines):
        text(14, height - 8 - i * 5.6, s, 10)

line(14, 15, 64, 15, INK, 1)
for i in range(11):
    line(14 + 5 * i, 15, 14 + 5 * i, 15 + (3 if i % 5 == 0 else 1.5), INK, 1)
text(39, 9.8, "50 mm scale check", 8, True, MUTED, True)

p = c.beginPath()
for i, (a, b) in enumerate(
    [
        (-60, -43),
        (-24, -55),
        (-15, -55),
        (26, -32),
        (26, 32),
        (-15, 55),
        (-24, 55),
        (-60, 43),
    ]
):
    (p.moveTo if i == 0 else p.lineTo)((x + a) * mm, (y + b) * mm)
p.close()
c.setStrokeColor(HexColor(FAINT))
c.setFillColor(HexColor("#f7f5f9"))
c.drawPath(p, stroke=1, fill=1)
text(124, 244, "SO-101 BASE", 10, True, MUTED, True)
text(124, 238, "Home / top view", 9, False, MUTED, True)

# Optional paired index tabs. Only the large square below is a fiducial.
text(188, 266, "HOME TABS", 8, True, ACCENT, True)
for label, bottom in (("CARRIAGE", 253), ("RAIL", 243)):
    c.setDash(3, 2)
    c.setStrokeColor(HexColor(FAINT))
    c.rect(175 * mm, bottom * mm, 26 * mm, 10 * mm, stroke=1, fill=0)
    c.setDash()
    text(188, bottom + (6 if label == "CARRIAGE" else 2), label, 7, True, MUTED, True)
    line(188, 253, 188, 257 if label == "CARRIAGE" else 249, ACCENT, 1.4)
c.setStrokeColor(HexColor(ACCENT))
c.circle(x * mm, y * mm, 7 * mm, fill=0, stroke=1)
line(x - 11, y, x + 11, y, ACCENT, 1.2)
line(x, y - 11, x, y + 11, ACCENT, 1.2)
text(x, y - 17, "Shoulder pivot", 10, True, ACCENT, True)
arrow(x + 14, y, x + 46, y)
text(x + 38, y + 4, "+X   FORWARD", 8, True, ACCENT, True)
c.setDash(3, 3)
line(x, y - 22, x, 154)
line(x, 128, x, my + 53)
c.setDash()
text(x, 146, "150 mm example", 14, True, ACCENT, True)
text(x, 139, "Measure your actual center-to-center offsets", 9, False, MUTED, True)
text(x, 132, "Robot's right (-Y)", 9, True, MUTED, True)
c.setDash(4, 3)
c.setStrokeColor(HexColor(FAINT))
c.rect((x - 53) * mm, (my - 53) * mm, 106 * mm, 106 * mm, stroke=1, fill=0)
c.setDash()
text(91, 118, "ArUco 4x4   /   ID 0", 8, True, MUTED)
text(172, 110, "+X", 8, True, ACCENT, True)
arrow(177, 111, 193, 111)
# Short center ticks stay outside the quiet zone.
for sign in [-1, 1]:
    line(x, my + 50 * sign, x, my + 55 * sign, ACCENT, 1)
    line(x + 50 * sign, my, x + 55 * sign, my, ACCENT, 1)
bits = cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, 6
)
c.setFillColorRGB(0, 0, 0)
c.rect((x - 40) * mm, (my - 40) * mm, 80 * mm, 80 * mm, fill=1, stroke=0)
c.setFillColorRGB(1, 1, 1)
cell = 80 / 6
for row, col in zip(*(bits > 0).nonzero()):
    c.rect(
        (x - 40 + col * cell) * mm,
        (my + 40 - (row + 1) * cell) * mm,
        cell * mm,
        cell * mm,
        stroke=0,
        fill=1,
    )
c.showPage()
c.save()
