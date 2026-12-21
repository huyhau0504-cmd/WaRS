"""Dựng PDF hướng dẫn bằng Typst (pip install typst):  python docs/huong_dan/build.py"""
from pathlib import Path

import typst

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
out = HERE / "Huong_dan_WaRS.pdf"
typst.compile(str(HERE / "main.typ"), output=str(out), root=str(ROOT))
print(out)
