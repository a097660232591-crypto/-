"""把 notebook 產生的 outputs/*.csv 與 figures/*.png 彙整成一個 Excel 檔。

先執行 notebook（產生 outputs/ 與 figures/），再執行：python make_excel.py
輸出：outputs/RQ2_results.xlsx
"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image as XLImage
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.formula import ArrayFormula

OUT = Path("outputs")
FIG = Path("figures")
XLSX = OUT / "RQ2_results.xlsx"

FONT = "Microsoft JhengHei"  # 微軟正黑體（Windows 內建繁體中文字型；Mac 上 Excel 會自動替代）
F_BASE = Font(name=FONT, size=10)
F_HEAD = Font(name=FONT, size=10, bold=True, color="FFFFFF")
F_TITLE = Font(name=FONT, size=14, bold=True)
F_BOLD = Font(name=FONT, size=10, bold=True)
F_INPUT = Font(name=FONT, size=10, color="0000FF")  # 手動輸入的數值（藍字）
F_LINK = Font(name=FONT, size=10, color="008000")   # 引用其他工作表的公式（綠字）
FILL_HEAD = PatternFill("solid", start_color="2C4F7C")
FILL_INPUT = PatternFill("solid", start_color="FFFF00")
FILL_SMALL = PatternFill("solid", start_color="EEEEEE")
THIN = Side(style="thin", color="BBBBBB")
BORDER = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)

STATS = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
STAT_ZH = {"HP": "HP", "Attack": "攻擊", "Defense": "防禦", "Sp. Atk": "特攻", "Sp. Def": "特防", "Speed": "速度"}


def read(name):
    return pd.read_csv(OUT / name, keep_default_na=False, encoding="utf-8-sig")


def style_header(ws, row, ncol, start_col=1):
    for c in range(start_col, start_col + ncol):
        cell = ws.cell(row=row, column=c)
        cell.font = F_HEAD
        cell.fill = FILL_HEAD
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER


def autosize(ws, min_w=8, max_w=60):
    widths = {}
    for row in ws.iter_rows():
        for cell in row:
            if cell.value is None:
                continue
            v = str(cell.value)
            if v.startswith("="):
                v = "0.000000"
            # 中文字約佔兩個字元寬
            w = sum(2 if ord(ch) > 0x2E80 else 1 for ch in v)
            widths[cell.column_letter] = max(widths.get(cell.column_letter, 0), w)
    for col, w in widths.items():
        ws.column_dimensions[col].width = max(min_w, min(max_w, w + 2))


def write_df(ws, df, start_row=1, number_formats=None):
    """寫入資料表（值），回傳資料最後一列的列號。"""
    number_formats = number_formats or {}
    cols = list(df.columns)
    for j, c in enumerate(cols, start=1):
        ws.cell(row=start_row, column=j, value=c)
    style_header(ws, start_row, len(cols))
    for i, rec in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, v in enumerate(rec, start=1):
            if isinstance(v, str) and v in ("True", "False"):
                v = v == "True"
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = F_BASE
            cell.border = BORDER
            fmt = number_formats.get(cols[j - 1])
            if fmt:
                cell.number_format = fmt
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    if len(df):
        ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(cols))}{start_row + len(df)}"
    return start_row + len(df)


def note(ws, cell_ref, text):
    ws[cell_ref].comment = Comment(text, "RQ2")


wb = Workbook()

# ---------------------------------------------------------------- 說明
ws = wb.active
ws.title = "說明"
ws["A1"] = "寶可夢資料分析專題 RQ2：屬性與能力特化程度 — 結果彙整"
ws["A1"].font = F_TITLE
rows = [
    ("資料來源", "Kaggle「Pokémon with stats」 https://www.kaggle.com/datasets/abcsds/pokemon（原始檔 Pokemon.csv）"),
    ("分析資料", "Pokemon_clean.csv：800 筆形態列 × 15 欄（一列＝一個形態，不依圖鑑編號去重）"),
    ("產生方式", "由 RQ2_type_specialization.ipynb 產生 outputs/*.csv 與 figures/*.png，再由 make_excel.py 彙整成本檔"),
    ("SI", "能力特化指數＝六項能力的母體標準差（ddof=0）÷ 六項平均；越高代表能力分配越不均。Excel 公式：STDEVP ÷ AVERAGE"),
    ("TAI", "屬性能力優勢指數＝該屬性組某能力平均 ÷ 同一篩選樣本全體該能力平均 × 100；100＝全體基準"),
    ("樣本版本", "基準：Type 1，800 列｜S1：Type 1+2 展開，1214 列（全體基準仍用 800 列）｜S2：排除傳說，735 列｜S3：排除 Mega／原始回歸，750 列"),
    ("小樣本", "n < 10 的組別標記為「樣本少」，不排名、不下結論（基準版本的飛行 n=4）"),
    ("限制", "只描述能力值的分布，不推論設計意圖或因果，也不代表實戰強弱；資料不含實戰勝率、招式、特性或對戰使用率"),
    ("顏色說明", "藍字＝手動輸入的數值（核對基準）｜綠字＝引用其他工作表的公式｜黃底＝可修改的選擇格（TAI矩陣!B1）"),
]
ws["A3"], ws["B3"] = "項目", "內容"
style_header(ws, 3, 2)
for i, (k, v) in enumerate(rows, start=4):
    ws.cell(row=i, column=1, value=k).font = F_BOLD
    c = ws.cell(row=i, column=2, value=v)
    c.font = F_BASE
    c.alignment = Alignment(wrap_text=True, vertical="top")

r0 = 4 + len(rows) + 1
ws.cell(row=r0, column=1, value="工作表").font = F_BOLD
ws.cell(row=r0, column=2, value="內容").font = F_BOLD
style_header(ws, r0, 2)
sheet_desc = [
    ("核對基準", "17 項核對基準；「實際」欄是直接從 SI逐筆 計算的公式"),
    ("SI逐筆", "800 筆形態列的六項能力、能力比例與 SI（比例與 SI 為公式）"),
    ("SI分組摘要", "各版本 × 各屬性的 n、平均、中位數、標準差、Q1、Q3、IQR、最小、最大與排名"),
    ("排名比較", "各版本的平均 SI 排名（1＝最不均衡）"),
    ("TAI矩陣", "屬性 × 能力的 TAI 矩陣；可在 B1 切換版本"),
    ("TAI", "TAI 長表（所有版本）"),
    ("屬性極值", "基準版本各屬性 SI 最高與最低的個體"),
    ("Kruskal", "各版本 Kruskal–Wallis 檢定（只描述分布是否有差異）"),
    ("樣本版本", "各樣本版本的篩選規則與樣本數"),
    ("處理紀錄", "每個處理步驟的處理前／後筆數與原因"),
    ("特殊形態", "is_special_form 名單（Form 含 Mega／Primal，50 筆）"),
    ("編號重複", "圖鑑編號 # 重複的組別（不同形態，未去重）"),
    ("能力相同形態", "同一 # 下六項能力完全相同的形態（只標記，不合併）"),
    ("Total異常", "六項加總 ≠ Total 的列（0 筆）"),
    ("圖表", "箱型圖、雷達圖、TAI 熱力圖"),
]
for i, (k, v) in enumerate(sheet_desc, start=r0 + 1):
    c = ws.cell(row=i, column=1, value=k)
    c.font = Font(name=FONT, size=10, color="0563C1", underline="single")
    c.hyperlink = f"#'{k}'!A1"
    ws.cell(row=i, column=2, value=v).font = F_BASE
ws.column_dimensions["A"].width = 16
ws.column_dimensions["B"].width = 110

# ---------------------------------------------------------------- SI逐筆（公式）
si = read("si_per_form.csv")
base_cols = ["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Legendary", "is_special_form", "same_stats_in_dex"] + STATS
ws_si = wb.create_sheet("SI逐筆")
last = write_df(ws_si, si[base_cols])
n_si = last - 1
first_stat_col = len(base_cols) - len(STATS) + 1           # J
s0, s1 = get_column_letter(first_stat_col), get_column_letter(len(base_cols))  # J, O
ratio_start = len(base_cols) + 1
headers = [f"{s}_ratio" for s in STATS] + ["SI"]
for k, h in enumerate(headers):
    ws_si.cell(row=1, column=ratio_start + k, value=h)
style_header(ws_si, 1, len(headers), start_col=ratio_start)
SI_COL = get_column_letter(ratio_start + len(STATS))       # V
for r in range(2, last + 1):
    for k in range(len(STATS)):
        stat_col = get_column_letter(first_stat_col + k)
        c = ws_si.cell(row=r, column=ratio_start + k, value=f"={stat_col}{r}/SUM(${s0}{r}:${s1}{r})")
        c.number_format = "0.0%"
        c.font = F_BASE
        c.border = BORDER
    c = ws_si.cell(row=r, column=ratio_start + len(STATS), value=f"=STDEVP({s0}{r}:{s1}{r})/AVERAGE({s0}{r}:{s1}{r})")
    c.number_format = "0.000"
    c.font = F_BASE
    c.border = BORDER
ws_si.auto_filter.ref = f"A1:{SI_COL}{last}"
note(ws_si, f"{SI_COL}1", "SI = STDEVP(六項) / AVERAGE(六項)；STDEVP 即母體標準差（ddof=0）")
autosize(ws_si)
ws_si.column_dimensions["D"].width = 22

rng = lambda col: f"'SI逐筆'!${col}$2:${col}${last}"
R_ID, R_DEX, R_NAME, R_T1, R_T2, R_LEG, R_SI = (rng(c) for c in ["A", "B", "C", "E", "F", "G", SI_COL])

# ---------------------------------------------------------------- 核對基準（公式）
ws_b = wb.create_sheet("核對基準", 1)
ws_b["A1"] = "核對基準（基準版本、ddof=0、取到小數第 3 位）"
ws_b["A1"].font = F_TITLE
hdr = ["項目", "核對基準", "實際（公式）", "一致"]
for j, h in enumerate(hdr, start=1):
    ws_b.cell(row=3, column=j, value=h)
style_header(ws_b, 3, 4)


def type_mean(t):
    return f'=ROUND(AVERAGEIF({R_T1},"{t}",{R_SI}),3)'


bench = [
    ("資料筆數", 800, f"=COUNTA({R_ID})", None),
    ("Form_ID 重複數", 0, f"=SUMPRODUCT((COUNTIF({R_ID},{R_ID})>1)*1)", None),
    ("圖鑑編號數", 721, f"=SUMPRODUCT(1/COUNTIF({R_DEX},{R_DEX}))", None),
    ("Legendary 筆數", 65, f"=COUNTIF({R_LEG},TRUE)", None),
    ("Type 2 == 'N/A' 筆數", 386, f'=COUNTIF({R_T2},"N/A")', None),
    ("Total ≠ 六項加總 筆數", 0, "=MAX(COUNTA('Total異常'!$A:$A)-1,0)", None),
    ("岩石 平均 SI", 0.374, type_mean("Rock"), "0.000"),
    ("鋼 平均 SI", 0.367, type_mean("Steel"), "0.000"),
    ("地面 平均 SI", 0.322, type_mean("Ground"), "0.000"),
    ("蟲 平均 SI", 0.315, type_mean("Bug"), "0.000"),
    ("毒 平均 SI", 0.193, type_mean("Poison"), "0.000"),
    ("飛行 平均 SI", 0.190, type_mean("Flying"), "0.000"),
    ("飛行 n", 4, f'=COUNTIF({R_T1},"Flying")', None),
    ("鋼 中位數 SI", 0.372, ("MEDIAN", "Steel"), "0.000"),
    ("岩石 中位數 SI", 0.336, ("MEDIAN", "Rock"), "0.000"),
    ("SI 最高個體", "Shuckle", f"=INDEX({R_NAME},MATCH(MAX({R_SI}),{R_SI},0))", None),
    ("SI 最高值", 1.226, f"=ROUND(MAX({R_SI}),3)", "0.000"),
]
for i, (item, exp, formula, fmt) in enumerate(bench, start=4):
    ws_b.cell(row=i, column=1, value=item).font = F_BASE
    c = ws_b.cell(row=i, column=2, value=exp)
    c.font = F_INPUT
    if fmt:
        c.number_format = fmt
    if isinstance(formula, tuple):
        ref = f"C{i}"
        ws_b[ref] = ArrayFormula(ref, f'=ROUND(MEDIAN(IF({R_T1}="{formula[1]}",{R_SI})),3)')
        c2 = ws_b[ref]
    else:
        c2 = ws_b.cell(row=i, column=3, value=formula)
    c2.font = F_LINK
    if fmt:
        c2.number_format = fmt
    ws_b.cell(row=i, column=4, value=f"=B{i}=C{i}").font = F_BASE
    for j in range(1, 5):
        ws_b.cell(row=i, column=j).border = BORDER
end_b = 3 + len(bench)
ws_b.cell(row=end_b + 1, column=1, value="全部一致").font = F_BOLD
ws_b.cell(row=end_b + 1, column=4, value=f"=COUNTIF(D4:D{end_b},TRUE)={len(bench)}").font = F_BOLD
ws_b.cell(row=end_b + 3, column=1,
          value="說明：「核對基準」欄（藍字）為任務指令第 7 節給定的數字；「實際」欄（綠字）由 SI逐筆 工作表直接計算。中位數使用陣列公式 MEDIAN(IF(...))。").font = F_BASE
note(ws_b, "B3", "來源：使用者任務指令第 7 節「核對基準」")
ws_b.column_dimensions["A"].width = 24
ws_b.column_dimensions["B"].width = 14
ws_b.column_dimensions["C"].width = 16
ws_b.column_dimensions["D"].width = 10

# ---------------------------------------------------------------- SI分組摘要
summ = read("si_group_summary.csv")
summ = summ[["版本", "分組口徑", "屬性", "屬性中文", "n", "平均", "中位數", "標準差(ddof=0)", "Q1", "Q3", "IQR",
             "最小值", "最大值", "樣本少(n<10)", "平均排名", "中位數排名", "兩種排名不同"]]
for c in ["平均排名", "中位數排名"]:
    summ[c] = pd.to_numeric(summ[c], errors="coerce").astype("Int64").astype(object).where(lambda s: s.notna(), "樣本少")
ws_s = wb.create_sheet("SI分組摘要")
fmt3 = {c: "0.000" for c in ["平均", "中位數", "標準差(ddof=0)", "Q1", "Q3", "IQR", "最小值", "最大值"]}
last_s = write_df(ws_s, summ, number_formats=fmt3)
for r in range(2, last_s + 1):
    if ws_s.cell(row=r, column=14).value is True:
        for j in range(1, summ.shape[1] + 1):
            ws_s.cell(row=r, column=j).fill = FILL_SMALL
ws_s.cell(row=last_s + 2, column=1, value="灰底＝n < 10（樣本少），不排名。數值由 notebook（pandas）計算；排名只在 n ≥ 10 的組別中進行。").font = F_BASE
autosize(ws_s)

# ---------------------------------------------------------------- 排名比較
rank = read("si_rank_by_version.csv")
ws_r = wb.create_sheet("排名比較")
ws_r["A1"] = "各版本平均 SI 排名（1＝最不均衡；樣本少＝n<10 不排名）"
ws_r["A1"].font = F_TITLE
write_df(ws_r, rank, start_row=3)
autosize(ws_r)

# ---------------------------------------------------------------- TAI 長表
tai = read("tai.csv")
ws_t = wb.create_sheet("TAI")
last_t = write_df(ws_t, tai, number_formats={"組平均": "0.00", "全體平均": "0.00", "TAI": "0.0"})
autosize(ws_t)

# ---------------------------------------------------------------- TAI矩陣（公式，可切換版本）
ws_m = wb.create_sheet("TAI矩陣", 4)
ws_m["A1"] = "版本"
ws_m["A1"].font = F_BOLD
ws_m["B1"] = "基準"
ws_m["B1"].font = F_INPUT
ws_m["B1"].fill = FILL_INPUT
dv = DataValidation(type="list", formula1='"基準,S1,S2,S3"', allow_blank=False)
ws_m.add_data_validation(dv)
dv.add("B1")
ws_m["C1"] = "← 從下拉選單切換版本（基準／S1／S2／S3），下方 TAI 會自動更新。100＝全體平均；紅＞100、藍＜100。"
ws_m["C1"].font = F_BASE
order = summ[summ["版本"] == "基準"].sort_values("中位數", ascending=False)[["屬性", "屬性中文"]]
hdr = ["屬性", "屬性中文", "n"] + STATS
for j, h in enumerate(hdr, start=1):
    ws_m.cell(row=3, column=j, value=h)
style_header(ws_m, 3, len(hdr))
for j, s in enumerate(STATS, start=4):
    c = ws_m.cell(row=4, column=j, value=STAT_ZH[s])
    c.font = F_BOLD
    c.alignment = Alignment(horizontal="center")
T = lambda col: f"'TAI'!${col}$2:${col}${last_t}"
for i, rec in enumerate(order.itertuples(index=False), start=5):
    ws_m.cell(row=i, column=1, value=rec.屬性).font = F_BASE
    ws_m.cell(row=i, column=2, value=rec.屬性中文).font = F_BASE
    c = ws_m.cell(row=i, column=3, value=f'=SUMIFS({T("I")},{T("A")},$B$1,{T("C")},$A{i},{T("E")},"HP")')
    c.font = F_LINK
    for j in range(4, 4 + len(STATS)):
        col = get_column_letter(j)
        c = ws_m.cell(row=i, column=j, value=f"=SUMIFS({T('H')},{T('A')},$B$1,{T('C')},$A{i},{T('E')},{col}$3)")
        c.font = F_BASE  # 色階底色較深，用黑字才看得清楚
        c.number_format = "0"
        c.alignment = Alignment(horizontal="center")
    for j in range(1, 4 + len(STATS)):
        ws_m.cell(row=i, column=j).border = BORDER
end_m = 4 + len(order)
ws_m.conditional_formatting.add(
    f"D5:{get_column_letter(3 + len(STATS))}{end_m}",
    ColorScaleRule(start_type="num", start_value=40, start_color="2166AC",
                   mid_type="num", mid_value=100, mid_color="FFFFFF",
                   end_type="num", end_value=160, end_color="B2182B"))
ws_m.cell(row=end_m + 2, column=1, value="列順序依基準版本 SI 中位數由高到低；n 為該版本該屬性的樣本數，n < 10 時不下結論。").font = F_BASE
ws_m.column_dimensions["A"].width = 12
ws_m.column_dimensions["B"].width = 10
ws_m.column_dimensions["C"].width = 8
for j in range(4, 4 + len(STATS)):
    ws_m.column_dimensions[get_column_letter(j)].width = 10

# ---------------------------------------------------------------- 其他表（值）
simple = [
    ("屬性極值", "si_extremes_by_type.csv", {"最高 SI": "0.000", "最低 SI": "0.000"}),
    ("Kruskal", "kruskal.csv", {"H": "0.00", "p 值": "0.00E+00"}),
    ("樣本版本", "sample_versions.csv", {}),
    ("處理紀錄", "processing_log.csv", {}),
    ("特殊形態", "special_form_list.csv", {}),
    ("編號重複", "dex_duplicate_groups.csv", {}),
    ("能力相同形態", "identical_stat_forms.csv", {}),
    ("Total異常", "anomaly_total.csv", {}),
]
for name, fn, fmts in simple:
    d = read(fn)
    if name == "處理紀錄":
        d = d.rename(columns={d.columns[0]: "序號"})
    w = wb.create_sheet(name)
    write_df(w, d, number_formats=fmts)
    if len(d) == 0:
        w.cell(row=2, column=2, value="（0 筆）").font = F_BASE
    autosize(w)

# ---------------------------------------------------------------- 圖表
ws_f = wb.create_sheet("圖表")
row = 1
for fn, title in [("si_boxplot_type1.png", "基準版本各屬性 SI 箱型圖（依中位數排序；淡色斜線＝n<10）"),
                  ("radar_high_low_si.png", "高 SI 與低 SI 個體雷達圖（同一刻度）"),
                  ("tai_heatmap_type1.png", "基準版本 TAI 熱力圖")]:
    ws_f.cell(row=row, column=1, value=title).font = F_TITLE
    img = XLImage(str(FIG / fn))
    scale = 900 / img.width
    img.width, img.height = img.width * scale, img.height * scale
    ws_f.add_image(img, f"A{row + 1}")
    row += int(img.height / 20) + 4

for w in wb.worksheets:
    w.sheet_view.showGridLines = w.title in ("SI逐筆", "TAI")
wb.save(XLSX)
print("wrote", XLSX)
