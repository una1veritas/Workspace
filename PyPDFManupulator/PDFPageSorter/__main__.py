'''
Created on 2026/12/17

@author: gemini 作
'''

import pandas as pd
from pypdf import PdfReader, PdfWriter

# 1. 提出・記入状況一覧CSVを読み込む（すでに学生番号順に並んでいる）
base_params = "20261223", "Quiz05"
csv_path = f"/Users/sin/Library/CloudStorage/Dropbox/離散数学Ⅱ/2026q4/回収/{base_params[0]}-{base_params[1]}_提出・記入状況一覧.csv" #"20261215-離散数学Ⅱ-Quiz02_提出・記入状況一覧.csv"
pdf_in = f"/Users/sin/Library/CloudStorage/Dropbox/離散数学Ⅱ/2026q4/回収/{base_params[0]}-{base_params[1]}.pdf" # "20261215-離散数学Ⅱ-Quiz02.pdf"
pdf_out = f"/Users/sin/Library/CloudStorage/Dropbox/離散数学Ⅱ/2026q4/回収/{base_params[0]}-{base_params[1]}-sorted.pdf"

df = pd.read_csv(csv_path)

# 2. 「提出」済みの行から、元のPDFページ番号（0始まりインデックス）を抽出
page_order = [
    int(p) - 1 if not p.startswith('P.') else int(p[2:]) - 1
    for p in df[df["提出状況"] == "提出"]["PDFページ"]
]

# 3. PDFのページを並べ替えて保存
reader = PdfReader(pdf_in)
writer = PdfWriter()

for idx in page_order:
    writer.add_page(reader.pages[idx])

with open(pdf_out, "wb") as f:
    writer.write(f)

print(f"完了: {len(page_order)}ページを学生番号順に並べ替えました -> {pdf_out}")
