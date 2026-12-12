"""Build the fixed phone target and a QR carrying only its static HTML.

The QR uses the documented Itty Bitty LZMA fragment format. It contains
neither a local address nor credentials, scripts or workspace measurements.
"""

from base64 import b64encode
import lzma
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "output/phone"


def generate():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    bits = cv2.aruco.generateImageMarker(dictionary, 0, 6)
    # All cells share one coordinate grid. Reserve a full cell of white
    # on both sides. +X always points toward the right edge of the image.
    cells = "".join(f"M{x} {y}h1v1h-1z" for y, x in zip(*np.where(bits)))
    html = f"""<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>PAUL</title>
<style>html,body{{overflow:hidden!important}}</style>
<center style="position:fixed;inset:0;display:grid;place-content:center;background:white;color:black;font:bold 14px system-ui;color-scheme:only light">PAUL &nbsp; / &nbsp; ID 0
<svg style="display:block;width:min(100vw,76dvh)" viewBox="-1 -1 8 8" shape-rendering="crispEdges">
<path d="M0 0H6V6H0Z"/><path fill="white" d="{cells}"/></svg>
+X &nbsp; FORWARD &#8594;</center>"""
    data = html.encode("ascii")
    compressed = lzma.compress(data, format=lzma.FORMAT_ALONE, preset=6)
    packed = compressed[:5] + len(data).to_bytes(8, "little") + compressed[13:]
    url = "https://itty.bitty.site/#PAUL/" + b64encode(packed).decode()
    return bits, html, url


def build():
    bits, html, url = generate()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "PAUL-phone.html").write_bytes(html.encode("ascii"))
    (OUT / "PAUL-phone.url.txt").write_bytes((url + "\n").encode("ascii"))
    # A downloadable, offline fallback for users who transfer files directly.
    marker = np.pad(bits, 1, constant_values=255)
    marker = cv2.resize(marker, (1440, 1440), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(OUT / "PAUL-marker.png"), marker)
    params = cv2.QRCodeEncoder_Params()
    # Version 20 also decodes with OpenCV at 3 px/module in the compact UI.
    params.version = 20
    params.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    qr = cv2.QRCodeEncoder_create(params).encode(url)
    qr = np.pad(qr, 4, constant_values=255)
    qr = cv2.resize(qr, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(OUT / "PAUL-scan.png"), qr)
    if cv2.QRCodeDetector().detectAndDecode(qr)[0] != url:
        raise ValueError("Phone QR failed to round-trip")
    print(f"Verified {len(url)} byte URL. Marker and QR saved in {OUT}.")


if __name__ == "__main__":
    build()
