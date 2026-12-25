"""產生 RQ2_type_specialization.ipynb 的腳本（notebook 內容由此檔維護）。

執行：python build_notebook.py
之後：jupyter nbconvert --to notebook --execute --inplace RQ2_type_specialization.ipynb
"""
import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =====================================================================
md(r"""
# 寶可夢資料分析專題 RQ2：屬性與能力特化程度

**研究問題**：不同屬性的寶可夢，六項能力的分配是否在「特化程度」（能力分配是否均勻）上呈現不同的分布？各屬性在哪些能力上高於或低於全體基準？

## 資料來源紀錄

| 項目 | 內容 |
|---|---|
| 原始資料來源 | Kaggle「Pokémon with stats」（老師指定）：https://www.kaggle.com/datasets/abcsds/pokemon |
| 原始檔名 | `Pokemon.csv` |
| 清理後檔名 | `Pokemon_clean.csv` |
| 清理後筆數／欄位數 | 800 筆／15 欄（下方第 1、2 節以程式再次確認） |

> 清理步驟另見前處理章節。
>
> `Pokemon_clean.csv` 在本 notebook 中**只讀不寫**；所有處理結果另存於 `outputs/`，圖表存於 `figures/`。開頭與結尾會比對檔案的 MD5，證明原檔未被修改。
""")

code(r"""
import hashlib
import math
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from IPython.display import display

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)

DATA_PATH = Path("Pokemon_clean.csv")
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)

STATS = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
EXPECTED_COLS = ["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Total",
                 "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed",
                 "Generation", "Legendary"]
TYPE_ZH = {"Normal": "一般", "Fire": "火", "Water": "水", "Grass": "草", "Electric": "電",
           "Ice": "冰", "Fighting": "格鬥", "Poison": "毒", "Ground": "地面", "Flying": "飛行",
           "Psychic": "超能力", "Bug": "蟲", "Rock": "岩石", "Ghost": "幽靈", "Dragon": "龍",
           "Dark": "惡", "Steel": "鋼", "Fairy": "妖精"}
STAT_ZH = {"HP": "HP", "Attack": "攻擊", "Defense": "防禦", "Sp. Atk": "特攻",
           "Sp. Def": "特防", "Speed": "速度"}
SMALL_N = 10  # n < 10 視為樣本少


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


MD5_BEFORE = md5(DATA_PATH)
print("Pokemon_clean.csv MD5（分析前）:", MD5_BEFORE)

# 處理紀錄表：每一步記錄「處理前筆數 → 處理後筆數」與原因
process_log = []


def log_step(step, n_before, n_after, reason):
    process_log.append({"步驟": step, "處理前筆數": n_before, "處理後筆數": n_after, "原因／說明": reason})
""")

# =====================================================================
md(r"""
## 1. 欄位比對（開工第一步）

逐一比對實際欄名與預期欄名。**若有任何不一致，程式會直接 `raise` 停下來**，不會自動改名後繼續。

補充：原始 CSV 檔開頭帶有 UTF-8 BOM（`\ufeff`）。下方同時檢查 BOM 是否會污染第一個欄名（`Form_ID`）。
""")

code(r"""
df = pd.read_csv(DATA_PATH, keep_default_na=False)

raw_head = DATA_PATH.read_bytes()[:3]
print("檔案開頭是否有 UTF-8 BOM:", raw_head == b"\xef\xbb\xbf")
print("實際欄名:", list(df.columns))
print("實際欄位數:", df.shape[1], "／預期:", len(EXPECTED_COLS))
print()

col_check = pd.DataFrame({
    "位置": range(1, max(len(EXPECTED_COLS), df.shape[1]) + 1),
    "預期欄名": EXPECTED_COLS + [""] * (df.shape[1] - len(EXPECTED_COLS)),
    "實際欄名": [repr(c) for c in df.columns] + [""] * (len(EXPECTED_COLS) - df.shape[1]),
})
col_check["一致"] = [e == a for e, a in zip(EXPECTED_COLS + [None] * 99, list(df.columns) + [None] * 99)][:len(col_check)]
display(col_check)

mismatch = col_check[~col_check["一致"]]
if len(mismatch) > 0:
    raise ValueError(f"欄位與預期不一致，停止執行，請人工確認：\n{mismatch}")
print("✔ 15 個欄位名稱與順序全部一致（pandas 已自動去除 BOM，第一欄讀為 'Form_ID'）")
log_step("讀檔 read_csv(keep_default_na=False)", 800, len(df), "讀入清理後資料；欄位比對 15/15 一致")
""")

# =====================================================================
md(r"""
## 2. 資料品質檢查（前處理章節）

### 2.1 讀檔方式與 "N/A"

`Type 2` 欄以字串 `"N/A"` 表示「沒有第二屬性」。pandas 預設 `keep_default_na=True` 會把 `"N/A"`、`"NA"`、空字串等自動轉成 `NaN`，導致「單屬性」這個資訊變成缺失值，之後的 `groupby`、字串比對都會出錯。因此本 notebook 讀檔**一律**使用：

```python
pd.read_csv("Pokemon_clean.csv", keep_default_na=False)
```

下方印出兩種讀法的對照作為證據。
""")

code(r"""
df_default = pd.read_csv(DATA_PATH)  # 只作對照，不用於分析
na_compare = pd.DataFrame({
    "讀法": ["預設 read_csv()", "read_csv(keep_default_na=False)"],
    "Type 2 為 NaN 筆數": [df_default["Type 2"].isna().sum(), df["Type 2"].isna().sum()],
    "Type 2 == 'N/A' 筆數": [(df_default["Type 2"] == "N/A").sum(), (df["Type 2"] == "N/A").sum()],
})
display(na_compare)
del df_default
""")

md(r"""
### 2.2 型別

六項能力、`Total`、`#`、`Generation` 須為數值；`Legendary` 須為布林。若 `Legendary` 被讀成字串 `"TRUE"/"FALSE"`，就轉型並記錄。
""")

code(r"""
print(df.dtypes)
print()
num_cols = STATS + ["Total", "#", "Generation"]
for c in num_cols:
    assert pd.api.types.is_numeric_dtype(df[c]), f"{c} 不是數值型別"
print("✔ 六項能力、Total、#、Generation 皆為數值型別")

if pd.api.types.is_bool_dtype(df["Legendary"]):
    print("✔ Legendary 已被 pandas 讀為 bool（原始檔內容為 TRUE/FALSE），不需轉型")
    log_step("Legendary 型別檢查", len(df), len(df), "已是 bool，未轉型")
else:
    print("Legendary 讀為", df["Legendary"].dtype, "，原始值：", df["Legendary"].unique())
    mapping = {"TRUE": True, "FALSE": False, "True": True, "False": False}
    assert set(df["Legendary"].unique()) <= set(mapping), "Legendary 有無法辨識的值"
    df["Legendary"] = df["Legendary"].map(mapping).astype(bool)
    log_step("Legendary 型別轉換", len(df), len(df), "字串 TRUE/FALSE → bool")
assert pd.api.types.is_bool_dtype(df["Legendary"])
print("Legendary 值分布：", df["Legendary"].value_counts().to_dict())
""")

md(r"""
### 2.3 空值

逐欄統計空字串與 NaN。`Type 2 == "N/A"` 先視為「單屬性」，計算筆數並抽 5 筆核對；其他欄位若有空值就列出整列。
""")

code(r"""
null_tbl = pd.DataFrame({
    "空字串筆數": [(df[c].astype(str).str.strip() == "").sum() for c in df.columns],
    "NaN 筆數": [df[c].isna().sum() for c in df.columns],
    "'N/A' 字串筆數": [(df[c].astype(str) == "N/A").sum() for c in df.columns],
}, index=df.columns)
display(null_tbl)

n_single = (df["Type 2"] == "N/A").sum()
print(f"Type 2 == 'N/A'（單屬性）筆數：{n_single}；雙屬性筆數：{len(df) - n_single}")
print("抽 5 筆單屬性核對（random_state=1）：")
display(df[df["Type 2"] == "N/A"].sample(5, random_state=1)[["Form_ID", "Name", "Form", "Type 1", "Type 2"]])

other = [c for c in df.columns if c != "Type 2"]
bad_rows = df[(df[other].astype(str).apply(lambda s: s.str.strip() == "")).any(axis=1) | df[other].isna().any(axis=1)
              | (df[other].astype(str) == "N/A").any(axis=1)]
print(f"Type 2 以外的欄位含空值／N/A 的列數：{len(bad_rows)}")
if len(bad_rows):
    display(bad_rows)
log_step("空值檢查", len(df), len(df), f"Type 2=='N/A' {n_single} 筆標記為單屬性；其他欄位空值 {len(bad_rows)} 列；未刪除")
""")

md(r"""
### 2.4 重複

分別檢查：`Form_ID` 重複、整列完全重複、`#`（圖鑑編號）重複。

**分析單位是「形態列」（一列＝一個形態），不依 `#` 去重。** 下方列出所有 `#` 重複的組別（含 `Form` 欄位）供人工確認，並另外標記「同一個 `#` 底下六項能力完全相同」的形態。**組內決定：這些形態不合併**，只標記、不刪除。
""")

code(r"""
n_dup_formid = df["Form_ID"].duplicated().sum()
n_dup_row = df.duplicated().sum()
n_dex = df["#"].nunique()
dup_dex = df[df["#"].duplicated(keep=False)].sort_values(["#", "Form_ID"])
print(f"Form_ID 重複筆數：{n_dup_formid}")
print(f"整列完全重複筆數：{n_dup_row}")
print(f"不重複圖鑑編號 # 數：{n_dex}；# 有重複的組數：{dup_dex['#'].nunique()}，涉及 {len(dup_dex)} 列")
assert n_dup_formid == 0 and n_dup_row == 0

dup_dex[["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Total"]].to_csv(OUT / "dex_duplicate_groups.csv", index=False, encoding="utf-8-sig")
print("（完整清單已存 outputs/dex_duplicate_groups.csv）")
display(dup_dex[["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Total"] + STATS])
log_step("重複檢查", len(df), len(df), f"Form_ID 重複 0、整列重複 0；# 重複 {dup_dex['#'].nunique()} 組為不同形態，不去重")
""")

code(r"""
# 同一個 # 底下六項能力完全相同的形態：只標記，不刪除
df["same_stats_in_dex"] = df.duplicated(subset=["#"] + STATS, keep=False)
identical = df[df["same_stats_in_dex"]].sort_values(["#", "Form_ID"])
print(f"同一 # 下六項能力完全相同的形態：{identical['#'].nunique()} 組、{len(identical)} 列（只標記，不刪除）")
identical[["Form_ID", "#", "Name", "Form", "Type 1", "Type 2"] + STATS].to_csv(OUT / "identical_stat_forms.csv", index=False, encoding="utf-8-sig")
display(identical[["Form_ID", "#", "Name", "Form", "Type 1", "Type 2"] + STATS])
log_step("標記同編號能力相同形態", len(df), len(df), f"{len(identical)} 列加上 same_stats_in_dex 旗標；組內決定不合併")
""")

md(r"""
### 2.5 加總檢查

檢查六項能力加總是否等於 `Total`，不相等的列存成 `outputs/anomaly_total.csv`（0 筆也輸出空檔）。
""")

code(r"""
stat_sum = df[STATS].sum(axis=1)
anomaly = df[stat_sum != df["Total"]].copy()
anomaly["六項加總"] = stat_sum[anomaly.index]
anomaly.to_csv(OUT / "anomaly_total.csv", index=False, encoding="utf-8-sig")
print(f"六項加總 ≠ Total 的筆數：{len(anomaly)}（已輸出 outputs/anomaly_total.csv）")
log_step("Total 加總檢查", len(df), len(df), f"不一致 {len(anomaly)} 筆，另存 anomaly_total.csv")
""")

md(r"""
### 2.6 特殊形態旗標 `is_special_form`（組內決定：採用 Mega／原始回歸）

`is_special_form` 定義為：`Form` 含 `"Mega"` 或 `"Primal"`（Mega 進化與原始回歸）。只標記，不刪除；敏感度版本 S3 會排除這些列。
""")

code(r"""
df["is_special_form"] = df["Form"].str.contains("Mega|Primal", regex=True)
print(f"is_special_form 標記筆數：{df['is_special_form'].sum()}")

flag_cols = ["Form_ID", "#", "Name", "Form", "Type 1", "Legendary", "is_special_form"]
special_list = df[df["is_special_form"]][flag_cols]
special_list.to_csv(OUT / "special_form_list.csv", index=False, encoding="utf-8-sig")
print("特殊形態名單（已存 outputs/special_form_list.csv）：")
display(special_list)
log_step("建立 is_special_form 旗標", len(df), len(df), "Form 含 Mega/Primal；未刪除")
""")

# =====================================================================
md(r"""
## 3. 樣本版本與篩選規則

用一個函式 `make_sample(version)` 依參數產生樣本，回傳：

- `group_df`：用來分組的列（S1 為展開後的列，欄位 `Group_Type`）
- `base_df`：同一篩選樣本的**原始形態列**，用來計算「全體基準」（避免雙屬性重複加權）

| 版本 | 分組口徑 | 規則 |
|---|---|---|
| 基準 | Type 1 | 全部 800 筆形態列 |
| S1 | Type 1+2 展開 | 雙屬性展開，每一筆形態在它所屬的每個屬性各計一次（`Type 2 == "N/A"` 只算一次） |
| S2 | Type 1 | 排除 `Legendary == True` |
| S3 | Type 1 | 排除特殊形態（`is_special_form`：Form 含 Mega/Primal） |
""")

code(r"""
VERSIONS = {
    "基準": dict(口徑="Type 1", 規則="全部形態列"),
    "S1": dict(口徑="Type 1+2 展開", 規則="雙屬性展開，每個屬性各計一次；Type 2=='N/A' 只算一次"),
    "S2": dict(口徑="Type 1", 規則="排除 Legendary == True"),
    "S3": dict(口徑="Type 1", 規則="排除 is_special_form（Form 含 Mega/Primal）"),
}


def make_sample(data, version):
    # 依版本回傳 (group_df, base_df)。base_df 一律為同一篩選樣本的原始形態列。
    if version in ("基準", "S1"):
        base = data.copy()
    elif version == "S2":
        base = data[~data["Legendary"]].copy()
    elif version == "S3":
        base = data[~data["is_special_form"]].copy()
    else:
        raise ValueError(version)

    if version == "S1":
        t1 = base.assign(Group_Type=base["Type 1"], 展開來源="Type 1")
        t2 = base[base["Type 2"] != "N/A"].assign(Group_Type=lambda d: d["Type 2"], 展開來源="Type 2")
        group = pd.concat([t1, t2], ignore_index=True)
    else:
        group = base.assign(Group_Type=base["Type 1"], 展開來源="Type 1")
    return group, base
""")

md(r"""
## 4. 指標

### 4.1 SI（能力特化指數）

$$SI = \frac{\sigma_{\text{六項}}\ (\text{母體標準差},\ ddof=0)}{\bar{x}_{\text{六項}}}$$

SI 越高，能力分配越不均（越「特化」）；六項相同時 SI = 0。先檢查分母（六項平均 > 0）。
""")

code(r"""
stat_mean = df[STATS].mean(axis=1)
n_pos = (stat_mean > 0).sum()
print(f"六項平均 > 0 的筆數：{n_pos} / {len(df)}")
nonpos = df[stat_mean <= 0]
if len(nonpos):
    print("以下列六項平均 ≤ 0，不計算 SI：")
    display(nonpos)
calc_mask = stat_mean > 0

df["SI"] = np.nan
df.loc[calc_mask, "SI"] = df.loc[calc_mask, STATS].std(axis=1, ddof=0) / stat_mean[calc_mask]
log_step("計算 SI", len(df), int(df["SI"].notna().sum()), f"分母 ≤ 0 的 {len(nonpos)} 列不計算")

# 能力比例
stat_total = df[STATS].sum(axis=1)
assert (stat_total > 0).all(), "有六項加總 ≤ 0 的列"
RATIO_COLS = [f"{s}_ratio" for s in STATS]
for s, r in zip(STATS, RATIO_COLS):
    df[r] = df[s] / stat_total
ratio_sum = df[RATIO_COLS].sum(axis=1)
assert np.isclose(ratio_sum, 1).all(), "六項比例合計不等於 1"
print(f"✔ 六項加總皆 > 0；六項比例合計 min={ratio_sum.min():.12f}, max={ratio_sum.max():.12f}，np.isclose(…,1) 全部通過")
df[["Name", "Form"] + STATS + ["SI"]].sort_values("SI", ascending=False).head(5)
""")

md(r"""
#### 手算驗證（純 Python，不用 numpy/pandas）

逐步計算：平均 → 每項離差平方 → 除以 6（ddof=0）→ 開根號 → 除以平均。
""")

code(r"""
def si_by_hand(vals, label):
    n = len(vals)
    total = 0
    for v in vals:
        total += v
    mean = total / n
    sq = [(v - mean) ** 2 for v in vals]
    var = sum(sq) / n          # ddof = 0
    sd = math.sqrt(var)
    si = sd / mean
    print(f"[{label}] 六項={vals}")
    print(f"   平均 = {total}/{n} = {mean:.6f}")
    print(f"   離差平方 = {[round(x, 4) for x in sq]}")
    print(f"   變異數(ddof=0) = {sum(sq):.4f}/{n} = {var:.6f}；標準差 = {sd:.6f}")
    print(f"   SI = {sd:.6f}/{mean:.6f} = {si:.6f}")
    return si


def program_si(name, form="Base"):
    return df.loc[(df["Name"] == name) & (df["Form"] == form), "SI"].iloc[0]


hand_checks = []
# 壺壺 Shuckle
s_hand = si_by_hand([20, 10, 230, 10, 230, 5], "壺壺 Shuckle")
assert df.loc[(df["Name"] == "Shuckle"), STATS].iloc[0].tolist() == [20, 10, 230, 10, 230, 5]
hand_checks.append(("壺壺 Shuckle", s_hand, program_si("Shuckle")))
# 夢幻 Mew
m_hand = si_by_hand([100] * 6, "夢幻 Mew")
assert df.loc[(df["Name"] == "Mew"), STATS].iloc[0].tolist() == [100] * 6
hand_checks.append(("夢幻 Mew", m_hand, program_si("Mew")))
# 隨機一隻
rng = random.Random(2026)
idx = rng.choice(list(df.index))
row = df.loc[idx]
r_hand = si_by_hand([int(row[s]) for s in STATS], f"隨機 {row['Name']} ({row['Form']})")
hand_checks.append((f"隨機：{row['Name']} ({row['Form']})", r_hand, row["SI"]))

hc = pd.DataFrame(hand_checks, columns=["對象", "手算 SI", "程式 SI"])
hc["差異"] = (hc["手算 SI"] - hc["程式 SI"]).abs()
display(hc)
assert np.isclose(hc["手算 SI"], hc["程式 SI"]).all()
assert m_hand == 0
print("✔ 手算與程式結果一致；夢幻 SI = 0")
""")

code(r"""
si_cols = ["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Legendary",
           "is_special_form", "same_stats_in_dex"] + STATS + RATIO_COLS + ["SI"]
df[si_cols].to_csv(OUT / "si_per_form.csv", index=False, encoding="utf-8-sig")
print(f"已輸出 outputs/si_per_form.csv：{len(df)} 列 × {len(si_cols)} 欄")
""")

md(r"""
### 4.2 TAI（屬性能力優勢指數）

$$TAI_{\text{屬性},\text{能力}} = \frac{\text{該屬性組該能力平均}}{\text{同一篩選樣本全體該能力平均}} \times 100$$

100 代表與全體基準相同。全體平均一律用該版本的**原始形態列**（`base_df`）計算。
""")

code(r"""
samples = {}
sample_rows = []
tai_rows = []
for v, meta in VERSIONS.items():
    g, b = make_sample(df, v)
    samples[v] = (g, b)
    sample_rows.append({"版本": v, "分組口徑": meta["口徑"], "篩選規則": meta["規則"],
                        "原始形態列數（全體基準用）": len(b), "分組用列數": len(g),
                        "屬性組數": g["Group_Type"].nunique(),
                        "n<10 組數": int((g["Group_Type"].value_counts() < SMALL_N).sum())})
    overall = b[STATS].mean()
    for t, sub in g.groupby("Group_Type"):
        for s in STATS:
            gm = sub[s].mean()
            tai_rows.append({"版本": v, "分組口徑": meta["口徑"], "屬性": t, "屬性中文": TYPE_ZH[t], "能力欄": s,
                             "組平均": gm, "全體平均": overall[s], "TAI": gm / overall[s] * 100, "樣本數": len(sub)})

sample_tbl = pd.DataFrame(sample_rows)
sample_tbl.to_csv(OUT / "sample_versions.csv", index=False, encoding="utf-8-sig")
display(sample_tbl)

for v in ["S1", "S2", "S3"]:
    g, b = samples[v]
    if v == "S1":
        log_step("S1 雙屬性展開", len(b), len(g), f"雙屬性 {len(g) - len(b)} 筆各多計一次（全體基準仍用 {len(b)} 筆原始列）")
    else:
        log_step(f"{v} 篩選", len(df), len(b), VERSIONS[v]["規則"])

tai = pd.DataFrame(tai_rows)
tai.to_csv(OUT / "tai.csv", index=False, encoding="utf-8-sig")
print(f"已輸出 outputs/tai.csv：{len(tai)} 列")
""")

code(r"""
# TAI 手算核對：基準版本，岩石 × 防禦
rock_def = [int(x) for x in df.loc[df["Type 1"] == "Rock", "Defense"]]
all_def = [int(x) for x in df["Defense"]]
grp_mean = sum(rock_def) / len(rock_def)
all_mean = sum(all_def) / len(all_def)
tai_hand = grp_mean / all_mean * 100
print(f"岩石 Defense：總和 {sum(rock_def)} / {len(rock_def)} = {grp_mean:.4f}")
print(f"全體 Defense：總和 {sum(all_def)} / {len(all_def)} = {all_mean:.4f}")
print(f"手算 TAI = {grp_mean:.4f} / {all_mean:.4f} × 100 = {tai_hand:.4f}")
tai_tbl = tai.query("版本 == '基準' and 屬性 == 'Rock' and 能力欄 == 'Defense'")["TAI"].iloc[0]
print(f"tai.csv 中的值 = {tai_tbl:.4f}")
assert np.isclose(tai_hand, tai_tbl)

# S1 也核對一次：全體平均必須用 800 筆原始列，而不是展開後的列
g1, b1 = samples["S1"]
fly_spd = g1.loc[g1["Group_Type"] == "Flying", "Speed"]
tai_s1_hand = fly_spd.sum() / len(fly_spd) / (df["Speed"].sum() / len(df)) * 100
tai_s1_tbl = tai.query("版本 == 'S1' and 屬性 == 'Flying' and 能力欄 == 'Speed'")["TAI"].iloc[0]
print(f"S1 飛行 Speed：手算 {tai_s1_hand:.4f}，表格 {tai_s1_tbl:.4f}（全體基準 n={len(b1)}，非展開後 {len(g1)}）")
assert np.isclose(tai_s1_hand, tai_s1_tbl)
print("✔ TAI 手算與表格一致")
""")

# =====================================================================
md(r"""
## 5. 分組比較（SI 分布、中心與組內差異）
""")

code(r"""
def summarize(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    return pd.Series({"n": len(x), "平均": x.mean(), "中位數": x.median(), "標準差(ddof=0)": x.std(ddof=0),
                      "Q1": q1, "Q3": q3, "IQR": q3 - q1, "最小值": x.min(), "最大值": x.max()})


summ_list = []
for v, meta in VERSIONS.items():
    g, _ = samples[v]
    s = g.groupby("Group_Type")["SI"].apply(summarize).unstack()
    s["n"] = s["n"].astype(int)
    s.insert(0, "屬性中文", [TYPE_ZH[t] for t in s.index])
    s.insert(0, "分組口徑", meta["口徑"])
    s.insert(0, "版本", v)
    s["樣本少(n<10)"] = s["n"] < SMALL_N
    ok = ~s["樣本少(n<10)"]
    s["平均排名"] = s["平均"].where(ok).rank(ascending=False, method="min")
    s["中位數排名"] = s["中位數"].where(ok).rank(ascending=False, method="min")
    s["兩種排名不同"] = ok & (s["平均排名"] != s["中位數排名"])
    summ_list.append(s.reset_index().rename(columns={"Group_Type": "屬性"}))

si_summary = pd.concat(summ_list, ignore_index=True)
si_summary.to_csv(OUT / "si_group_summary.csv", index=False, encoding="utf-8-sig")
print("已輸出 outputs/si_group_summary.csv（排名只在 n ≥ 10 的組別中進行；n < 10 標為樣本少、不排名）")
base_summary = si_summary[si_summary["版本"] == "基準"].sort_values("平均", ascending=False)
display(base_summary.round(3))
""")

code(r"""
print("各版本中『平均排名 ≠ 中位數排名』的屬性數：")
display(si_summary.groupby("版本")["兩種排名不同"].sum().rename("屬性數").to_frame())
print("基準版本中排名不同的屬性：")
display(base_summary[base_summary["兩種排名不同"]][["屬性", "屬性中文", "n", "平均", "中位數", "平均排名", "中位數排名"]].round(3))
print("基準版本前 5 名（平均 vs 中位數）：")
top = pd.DataFrame({
    "依平均": base_summary.dropna(subset=["平均排名"]).sort_values("平均排名")["屬性中文"].head(5).tolist(),
    "依中位數": base_summary.dropna(subset=["中位數排名"]).sort_values("中位數排名")["屬性中文"].head(5).tolist(),
}, index=range(1, 6))
display(top)
""")

code(r"""
# 各版本平均 SI 排名對照（n<10 不排名，以「樣本少」表示）
rank_wide = si_summary.pivot(index="屬性", columns="版本", values="平均排名")[list(VERSIONS)]
n_wide = si_summary.pivot(index="屬性", columns="版本", values="n")[list(VERSIONS)]
rank_show = rank_wide.copy().astype(object)
for v in VERSIONS:
    rank_show[v] = [("樣本少" if n_wide.loc[t, v] < SMALL_N else int(rank_wide.loc[t, v])) if not pd.isna(n_wide.loc[t, v]) else "-"
                    for t in rank_wide.index]
rank_show.insert(0, "屬性中文", [TYPE_ZH[t] for t in rank_show.index])
rank_show = rank_show.loc[rank_wide["基準"].sort_values(na_position="last").index]
rank_show.to_csv(OUT / "si_rank_by_version.csv", encoding="utf-8-sig")
print("各版本『平均 SI』排名（1 = 最不均衡）：")
display(rank_show)
""")

code(r"""
# 各屬性 SI 最高與最低的個體（基準版本）
idx_max = df.groupby("Type 1")["SI"].idxmax()
idx_min = df.groupby("Type 1")["SI"].idxmin()
ext = pd.DataFrame({
    "屬性中文": [TYPE_ZH[t] for t in idx_max.index],
    "n": df.groupby("Type 1").size(),
    "SI 最高": df.loc[idx_max, "Name"].values + " / " + df.loc[idx_max, "Form"].values,
    "最高 SI": df.loc[idx_max, "SI"].values,
    "SI 最低": df.loc[idx_min, "Name"].values + " / " + df.loc[idx_min, "Form"].values,
    "最低 SI": df.loc[idx_min, "SI"].values,
}, index=idx_max.index)
ext.to_csv(OUT / "si_extremes_by_type.csv", encoding="utf-8-sig")
display(ext.sort_values("最高 SI", ascending=False).round(3))
""")

md(r"""
### 5.1（選做）Kruskal–Wallis 檢定

只用來描述「各屬性的 SI 分布是否有差異」，不推論因果。n < 10 的組別仍納入檢定，但不做排名結論。
注意：S1 中雙屬性個體同時出現在兩組，樣本不獨立，檢定結果僅供參考。
""")

code(r"""
from scipy.stats import kruskal

kw_rows = []
for v in VERSIONS:
    g, _ = samples[v]
    groups = [sub["SI"].dropna().values for _, sub in g.groupby("Group_Type")]
    H, p = kruskal(*groups)
    kw_rows.append({"版本": v, "組數": len(groups), "H": H, "p 值": p,
                    "描述": "各屬性 SI 分布有差異 (p<0.05)" if p < 0.05 else "未觀察到分布差異 (p≥0.05)",
                    "備註": "雙屬性重複計入，組間不獨立" if v == "S1" else ""})
kw = pd.DataFrame(kw_rows)
kw.to_csv(OUT / "kruskal.csv", index=False, encoding="utf-8-sig")
display(kw)
""")

# =====================================================================
md(r"""
## 6. 圖表

### 6.0 中文字型設定

先在系統中尋找 CJK 字型；找不到才嘗試安裝（`fonts-noto-cjk`）。之後畫一張測試圖並攔截 `Glyph … missing` 警告，確認不會出現方框。
""")

code(r"""
import subprocess
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

CJK_CANDIDATES = ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans TC", "Microsoft JhengHei", "PingFang TC",
                  "Heiti TC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "Source Han Sans TC", "SimHei", "Arial Unicode MS"]


def find_cjk_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for c in CJK_CANDIDATES:
        if c in names:
            return c
    return None


cjk = find_cjk_font()
if cjk is None:
    print("找不到 CJK 字型，嘗試安裝 fonts-noto-cjk …")
    subprocess.run("apt-get install -y -q fonts-noto-cjk", shell=True, check=False)
    font_manager.fontManager = font_manager.FontManager()  # 重新掃描
    cjk = find_cjk_font()
assert cjk is not None, "無法取得 CJK 字型"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
print("使用中文字型：", cjk)


def save_fig(fig, name):
    # 存檔並確認沒有缺字（方框）
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    missing = [str(x.message) for x in w if "missing" in str(x.message).lower()]
    assert not missing, f"{name} 有缺字：{missing[:3]}"
    print(f"✔ 已存 figures/{name}（dpi=150，無缺字警告）")


fig, ax = plt.subplots(figsize=(4, 1))
ax.text(0.5, 0.5, "中文測試：一般 火 水 草 電 冰 格鬥 毒 地面 飛行 超能力 蟲 岩石 幽靈 龍 惡 鋼 妖精",
        ha="center", va="center", fontsize=8)
ax.axis("off")
save_fig(fig, "font_test.png")
plt.close(fig)
""")

md(r"""
### 6.1（必做）箱型圖：基準版本各屬性 SI 分布

**回答的問題**：在基準版本（Type 1 分組、800 筆形態列）中，各屬性的 SI 分布中心與離散程度有何不同？
""")

code(r"""
order = df.groupby("Type 1")["SI"].median().sort_values(ascending=False).index.tolist()
counts = df["Type 1"].value_counts()
data_by = [df.loc[df["Type 1"] == t, "SI"].values for t in order]

fig, ax = plt.subplots(figsize=(15, 7))
bp = ax.boxplot(data_by, patch_artist=True, widths=0.6, whis=1.5,
                flierprops=dict(marker="o", markersize=4, markerfacecolor="#555", alpha=0.7),
                medianprops=dict(color="black", linewidth=1.6))
for patch, t in zip(bp["boxes"], order):
    small = counts[t] < SMALL_N
    patch.set_facecolor("#dfe7f2" if small else "#5b8cc6")
    patch.set_alpha(0.45 if small else 0.9)
    patch.set_edgecolor("#999" if small else "#2c4f7c")
    if small:
        patch.set_hatch("//")

# 標出極端值（超出 1.5×IQR）的名稱，每組最多標 3 個最極端的
labelled = []
for i, t in enumerate(order, start=1):
    sub = df[df["Type 1"] == t]
    q1, q3 = sub["SI"].quantile([0.25, 0.75])
    iqr = q3 - q1
    out = sub[(sub["SI"] > q3 + 1.5 * iqr) | (sub["SI"] < q1 - 1.5 * iqr)]
    out = out.reindex((out["SI"] - sub["SI"].median()).abs().sort_values(ascending=False).index).head(3)
    for k, (_, r) in enumerate(out.iterrows()):
        lab = r["Name"] if r["Form"] == "Base" else r["Form"]
        ax.annotate(lab, (i, r["SI"]), xytext=(6, -3 + 9 * (k % 2)), textcoords="offset points", fontsize=7.5, color="#333")
        labelled.append((TYPE_ZH[t], lab, round(r["SI"], 3)))

ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels([f"{TYPE_ZH[t]}\n(n={counts[t]})" for t in order], fontsize=10)
ax.set_ylabel("SI（能力特化指數，ddof=0）")
ax.set_xlabel("屬性（Type 1，依中位數由高到低排序）")
ax.set_title("基準版本：各屬性 SI 分布（淡色斜線 = n < 10，樣本少）")
ax.grid(axis="y", alpha=0.3)
save_fig(fig, "si_boxplot_type1.png")
plt.close(fig)
print("圖上標註的極端值：")
display(pd.DataFrame(labelled, columns=["屬性", "名稱", "SI"]))
""")

md(r"""
![](figures/si_boxplot_type1.png)

**觀察**（只描述數值分布）：
- 依中位數排序，鋼（0.372）與岩石（0.336）的 SI 中位數最高，其次為地面（0.311）、妖精、幽靈、格鬥；毒（0.186）、火、龍的中位數較低（飛行 0.192 但 n=4）。
- 岩石組的平均（0.374）高於鋼（0.367），但中位數低於鋼。岩石組沒有超出 1.5×IQR 的極端值（最高為大岩蛇 Onix 0.696），平均高於中位數是因為上半部分布拉得較開：有多隻 SI 在 0.57–0.70 之間（如大岩蛇、盆才怪、護城龍、朝北鼻、小拳石），屬於輕微右偏。
- 全資料 SI 最高的壺壺（SI ≈ 1.226）主屬性是蟲、副屬性是岩石，在基準版本（Type 1 分組）中計入**蟲**組，圖中標註於蟲的欄位，並未計入岩石組；只有在 S1（Type 1+2 展開）版本才同時計入岩石。
- 多數屬性都有向上的極端值，代表組內存在少數能力分配特別不均的個體；組內差異（IQR）也因屬性而異。
- 飛行（n=4）以淡色斜線呈現，樣本太少，不據此下結論。
""")

md(r"""
### 6.2（選做）雷達圖：高 SI 與低 SI 代表個體

**回答的問題**：SI 高與 SI 低的個體，六項能力形狀差在哪裡？六項能力軸使用同一刻度（0 到資料中單項最大值）。
""")

code(r"""
def radar(ax, rows, title, rmax):
    angles = np.linspace(0, 2 * np.pi, len(STATS), endpoint=False).tolist()
    angles += angles[:1]
    colors = ["#c0392b", "#2c7fb8", "#27ae60", "#8e44ad"]
    for (lab, vals), col in zip(rows, colors):
        v = list(vals) + [vals[0]]
        ax.plot(angles, v, color=col, linewidth=2, label=lab)
        ax.fill(angles, v, color=col, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([STAT_ZH[s] for s in STATS])
    ax.set_ylim(0, rmax)
    ax.set_yticks(np.linspace(0, rmax, 5)[1:])
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title(title, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.12), fontsize=8)


def pick(name, form="Base"):
    r = df[(df["Name"] == name) & (df["Form"] == form)].iloc[0]
    return f"{r['Name']}（SI={r['SI']:.3f}）", r[STATS].astype(float).tolist()


RMAX = int(np.ceil(df[STATS].values.max() / 50) * 50)
rock = df[df["Type 1"] == "Rock"]
rh, rl = rock.loc[rock["SI"].idxmax()], rock.loc[rock["SI"].idxmin()]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), subplot_kw=dict(polar=True))
radar(axes[0], [pick("Shuckle"), pick("Mew")], "全體 SI 最高（壺壺）vs SI = 0（夢幻）", RMAX)
radar(axes[1], [(f"{rh['Form'] if rh['Form'] != 'Base' else rh['Name']}（SI={rh['SI']:.3f}）", rh[STATS].astype(float).tolist()),
                (f"{rl['Form'] if rl['Form'] != 'Base' else rl['Name']}（SI={rl['SI']:.3f}）", rl[STATS].astype(float).tolist())],
      "岩石屬性內 SI 最高 vs 最低", RMAX)
fig.suptitle(f"六項能力雷達圖（所有軸同一刻度 0–{RMAX}）", y=1.02)
fig.tight_layout()
save_fig(fig, "radar_high_low_si.png")
plt.close(fig)
print("岩石 SI 最高：", rh["Name"], rh["Form"], round(rh["SI"], 3), "；最低：", rl["Name"], rl["Form"], round(rl["SI"], 3))
""")

md(r"""
![](figures/radar_high_low_si.png)

**觀察**：壺壺的六項能力集中在防禦與特防（各 230），其餘四項都 ≤ 20，雷達圖呈極端的兩點突出形狀；夢幻六項皆 100，呈正六邊形（SI = 0）。岩石屬性內部也同樣存在形狀差異很大的個體，顯示同屬性內 SI 的差距可能很大，屬性組的平均不能代表每一個個體。
""")

md(r"""
### 6.3（選做）TAI 熱力圖：屬性 × 能力（基準版本）

**回答的問題**：各屬性在哪些能力上高於（>100）或低於（<100）全體基準？色盤以 100 為中心發散。
""")

code(r"""
tai_base = tai[tai["版本"] == "基準"].pivot(index="屬性", columns="能力欄", values="TAI")[STATS]
tai_base = tai_base.loc[order]  # 與箱型圖相同順序（SI 中位數由高到低）
vmax = max(abs(tai_base.values - 100).max(), 1)
fig, ax = plt.subplots(figsize=(8.5, 10))
im = ax.imshow(tai_base.values, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=100, vmin=100 - vmax, vmax=100 + vmax), aspect="auto")
for i in range(tai_base.shape[0]):
    for j in range(tai_base.shape[1]):
        val = tai_base.values[i, j]
        ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(val - 100) > vmax * 0.6 else "black")
ax.set_xticks(range(len(STATS)))
ax.set_xticklabels([STAT_ZH[s] for s in STATS])
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{TYPE_ZH[t]} (n={counts[t]})" + (" ※樣本少" if counts[t] < SMALL_N else "") for t in order])
ax.set_title("基準版本 TAI 熱力圖（100 = 全體平均；紅 > 100，藍 < 100）")
fig.colorbar(im, ax=ax, shrink=0.6, label="TAI")
save_fig(fig, "tai_heatmap_type1.png")
plt.close(fig)
print("基準版本 TAI 極值：")
long = tai[tai["版本"] == "基準"].sort_values("TAI")
display(pd.concat([long.head(5), long.tail(5)])[["屬性中文", "能力欄", "組平均", "全體平均", "TAI", "樣本數"]].round(1))
""")

md(r"""
![](figures/tai_heatmap_type1.png)

**觀察**：SI 中位數較高的鋼、岩石、地面，在防禦（鋼 171、岩石 137、地面 115）與攻擊（約 117–121）上 TAI 高於 100，但在速度（鋼 81、岩石 82）或特攻（地面 78、岩石 87）低於 100——「某幾項特別高、某幾項特別低」正是 SI 高的數值樣貌。相對地，龍屬性六項 TAI 都高於 100（117–142），但 SI 偏低（平均 0.216），可見 TAI 描述的是「相對全體的高低」，SI 描述的是「個體內部是否均勻」，兩者是不同面向。箱型圖每組最多標註 3 個最極端的值，一般屬性等組另有未標名的極端值。飛行（n=4）速度 TAI 很高，但樣本少，不下結論。此圖只描述平均值相對全體的高低，不代表實戰強弱。
""")

# =====================================================================
md(r"""
## 7. 核對基準

依指定條件（基準版本、ddof=0、取到小數第 3 位）逐項比對。若有對不上的項目，會列出差異；**不會為了湊數字而調整算法**。
""")

code(r"""
def r3(x):
    return round(float(x), 3)


bm = base_summary.set_index("屬性")
checks = [
    ("資料筆數", 800, len(df)),
    ("Form_ID 重複數", 0, int(df["Form_ID"].duplicated().sum())),
    ("圖鑑編號數", 721, int(df["#"].nunique())),
    ("Legendary 筆數", 65, int(df["Legendary"].sum())),
    ("Type 2 == 'N/A' 筆數", 386, int((df["Type 2"] == "N/A").sum())),
    ("Total ≠ 六項加總 筆數", 0, len(anomaly)),
    ("岩石 平均 SI", 0.374, r3(bm.loc["Rock", "平均"])),
    ("鋼 平均 SI", 0.367, r3(bm.loc["Steel", "平均"])),
    ("地面 平均 SI", 0.322, r3(bm.loc["Ground", "平均"])),
    ("蟲 平均 SI", 0.315, r3(bm.loc["Bug", "平均"])),
    ("毒 平均 SI", 0.193, r3(bm.loc["Poison", "平均"])),
    ("飛行 平均 SI", 0.190, r3(bm.loc["Flying", "平均"])),
    ("飛行 n", 4, int(bm.loc["Flying", "n"])),
    ("鋼 中位數 SI", 0.372, r3(bm.loc["Steel", "中位數"])),
    ("岩石 中位數 SI", 0.336, r3(bm.loc["Rock", "中位數"])),
    ("SI 最高個體", "Shuckle", df.loc[df["SI"].idxmax(), "Name"]),
    ("SI 最高值", 1.226, r3(df["SI"].max())),
]
bench = pd.DataFrame(checks, columns=["項目", "核對基準", "實際"])
bench["一致"] = [b == a for b, a in zip(bench["核對基準"], bench["實際"])]
bench.to_csv(OUT / "benchmark_check.csv", index=False, encoding="utf-8-sig")
display(bench)
if not bench["一致"].all():
    print("⚠ 以下項目不一致，需回報並找原因：")
    display(bench[~bench["一致"]])
assert bench["一致"].all(), "核對基準有不一致項目"
print("✔ 17 項核對基準全部一致")
""")

# =====================================================================
md(r"""
## 8. 處理紀錄表與驗證紀錄

### 8.1 處理紀錄表
""")

code(r"""
log_df = pd.DataFrame(process_log)
log_df.index = range(1, len(log_df) + 1)
log_df.to_csv(OUT / "processing_log.csv", encoding="utf-8-sig")
display(log_df)
""")

md(r"""
### 8.2 驗證證據（程式輸出）

下面三格程式產生驗證紀錄所需的額外證據：ddof 差異、各版本排名變化、# 重複範例。
""")

code(r"""
# 證據 A：ddof=0 vs ddof=1
si_ddof1 = df[STATS].std(axis=1, ddof=1) / df[STATS].mean(axis=1)
dd = pd.DataFrame({"ddof=0 平均 SI": df.groupby("Type 1")["SI"].mean(),
                   "ddof=1 平均 SI": si_ddof1.groupby(df["Type 1"]).mean()})
dd["比值 ddof1/ddof0"] = dd["ddof=1 平均 SI"] / dd["ddof=0 平均 SI"]
dd = dd.sort_values("ddof=0 平均 SI", ascending=False)
display(dd.head(6).round(3))
print(f"理論比值 sqrt(6/5) = {math.sqrt(6/5):.4f}；ddof=1 只是整體放大，排名不變：",
      (dd["ddof=0 平均 SI"].rank() == dd["ddof=1 平均 SI"].rank()).all())
print(f"岩石 ddof=1 平均 SI = {dd.loc['Rock', 'ddof=1 平均 SI']:.3f}")
""")

code(r"""
# 證據 B：各版本前 5 名（依平均，n<10 不排名）與岩石／鋼的名次
for v in VERSIONS:
    s = si_summary[(si_summary["版本"] == v) & si_summary["平均排名"].notna()].sort_values("平均排名")
    top5 = "、".join(f"{r.屬性中文}({r.平均:.3f})" for r in s.head(5).itertuples())
    rk = s.set_index("屬性")["平均排名"]
    md_rk = s.set_index("屬性")["中位數排名"]
    small = si_summary[(si_summary["版本"] == v) & si_summary["樣本少(n<10)"]]["屬性中文"].tolist()
    print(f"{v:4s} 前5：{top5}")
    print(f"      岩石 平均第{int(rk['Rock'])}/中位數第{int(md_rk['Rock'])}；鋼 平均第{int(rk['Steel'])}/中位數第{int(md_rk['Steel'])}；樣本少：{small or '無'}")
""")

code(r"""
# 證據 C：# 重複代表不同形態的範例，以及能力完全相同的形態
examples = df[df["#"].isin([3, 386, 479, 678, 710])][["Form_ID", "#", "Name", "Form", "Type 1", "Type 2"] + STATS + ["SI", "same_stats_in_dex"]]
display(examples)
""")

md(r"""
### 8.3 驗證紀錄

格式：**驗證對象 → 驗證方法 → 具體證據（程式輸出） → 驗證結果 → 判斷與修正**

#### （一）資料處理

| # | 驗證對象 | 驗證方法 | 具體證據（程式輸出） | 驗證結果 | 判斷與修正 |
|---|---|---|---|---|---|
| D1 | `Type 2` 的 `"N/A"` 讀取方式 | 用預設 `read_csv()` 與 `keep_default_na=False` 各讀一次，比較 NaN 與 `"N/A"` 筆數 | 第 2.1 節表格：預設讀法 NaN=386、`"N/A"`=0；`keep_default_na=False` NaN=0、`"N/A"`=386 | 預設讀法會把「單屬性」變成缺失值 | 全本一律用 `keep_default_na=False`，並以 `Type 2 == "N/A"` 判斷單屬性 |
| D2 | `#` 重複是否代表不同形態 | 列出所有 `#` 重複組別及其 `Form`、能力值；同時確認 `Form_ID` 無重複、無整列重複 | 第 2.4 節：Form_ID 重複 0、整列重複 0、721 個編號；重複組如 #3 妙蛙花 Base/Mega、#386 代歐奇希斯四種形態（證據 C） | 同一 `#` 的各列 `Form` 不同、能力值多半也不同 | 分析單位維持「形態列」，不依 `#` 去重 |
| D3 | 六項能力完全相同的形態是否合併 | 以 `(#, 六項能力)` 找重複並列出 | 第 2.4 節第二格與 `outputs/identical_stat_forms.csv`：共 3 組 9 列：洛托姆家電形態（#479，Heat/Wash/Frost/Fan/Mow）、凱路迪歐 Ordinary/Resolute（#647）、超能妙喵公母（#678） | 能力相同但 `Form` 不同，部分屬性（Type 2）也不同 | **組內決定：不合併**。各形態的 `Form` 不同，且洛托姆家電形態的 Type 2 各不相同，合併會遺失屬性資訊並改變各屬性的 n；只以 `same_stats_in_dex` 旗標標記，維持「一列＝一個形態」的分析單位 |

#### （二）程式與計算

| # | 驗證對象 | 驗證方法 | 具體證據（程式輸出） | 驗證結果 | 判斷與修正 |
|---|---|---|---|---|---|
| C1 | SI 計算 | 純 Python 逐步手算壺壺、夢幻與隨機一隻，與程式結果比對 | 第 4.1 節手算表：壺壺手算 = 程式 ≈ 1.226；夢幻 = 0；隨機個體差異 < 1e-12 | 一致，`assert` 通過 | 無需修正 |
| C2 | TAI 計算 | 手算基準版本「岩石 × 防禦」與 S1「飛行 × 速度」 | 第 4.2 節：手算值與 `tai.csv` 相同；S1 全體基準 n=800（非展開後 1214） | 一致，`assert` 通過；確認全體基準未被雙屬性重複加權 | 無需修正 |
| C3 | 能力比例合計 | `np.isclose(六項比例合計, 1)` | 第 4.1 節：min/max 皆為 1（浮點誤差範圍內），`assert` 通過 | 一致 | 無需修正 |
| C4 | ddof=0 與 ddof=1 的差異 | 兩種 ddof 各算一次平均 SI | 證據 A：岩石 ddof=0 為 0.374、ddof=1 為 0.410；比值皆為 √(6/5) ≈ 1.095，排名不變 | ddof=1 只是整體放大 | 依題目定義採母體標準差 ddof=0；報告中須註明，否則數字會與他人對不上 |

#### （三）圖表與結論

| # | 驗證對象 | 驗證方法 | 具體證據（程式輸出） | 驗證結果 | 判斷與修正 |
|---|---|---|---|---|---|
| F1 | 平均與中位數排名差異 | 依平均、中位數各排一次名並標出不同者 | 第 5 節：平均第 1 岩石(0.374)、第 2 鋼(0.367)；中位數第 1 鋼(0.372)、第 2 岩石(0.336)；箱型圖顯示岩石組沒有超出 1.5×IQR 的極端值，上半部有多隻 SI 0.57–0.70 的個體；壺壺（蟲／岩石）在基準版本屬於蟲組 | 岩石與鋼互換；差距不大（平均差 0.007、中位數差 0.036） | 結論同時報告平均與中位數，並說明岩石為輕微右偏分布；不把差異歸因於單一個體 |
| F2 | 各敏感度版本的排名變化 | 四個版本分別計算排名並並列（`outputs/si_rank_by_version.csv`） | 證據 B 的輸出（各版本前 5 名與岩石、鋼的名次） | 見下方「敏感度摘要」 | 結論只寫在多數版本中都成立的描述 |
| F3 | 小樣本組 | n < 10 標記「樣本少」，不排名 | 基準版本飛行 n=4（平均 0.190）；箱型圖以淡色斜線呈現 | 飛行雖平均最低，但不列入排名 | 不對飛行（Type 1）下結論；在 S1 展開後飛行 n 足夠，可參考 S1 |
""")

code(r"""
# 敏感度摘要：自動產生，避免手寫數字出錯
def top_by(v, col):
    s = si_summary[(si_summary["版本"] == v) & si_summary[col.replace("平均", "平均排名").replace("中位數", "中位數排名")].notna()]
    return s.sort_values(col, ascending=False)["屬性中文"].head(3).tolist()


sens = pd.DataFrame({
    "版本": list(VERSIONS),
    "分組用列數": [len(samples[v][0]) for v in VERSIONS],
    "全體基準列數": [len(samples[v][1]) for v in VERSIONS],
    "平均前3": ["、".join(top_by(v, "平均")) for v in VERSIONS],
    "中位數前3": ["、".join(top_by(v, "中位數")) for v in VERSIONS],
    "樣本少(n<10)": ["、".join(si_summary[(si_summary["版本"] == v) & si_summary["樣本少(n<10)"]]["屬性中文"]) or "無" for v in VERSIONS],
    "Kruskal p": kw["p 值"].values,
})
display(sens)
""")

md(r"""
**敏感度摘要（依上表）**：岩石與鋼在四個版本的平均排名都是第 1 或第 2。S2 排除傳說後兩者互換（鋼第 1）；S1 納入 Type 2 後岩石的平均與中位數都是第 1；S3 排除 Mega／原始回歸後與基準相同（平均岩石第 1、中位數鋼第 1）。前幾名的組成大致維持（岩石、鋼、地面、幽靈、蟲），但名次會變動。S1 納入 Type 2 後，各組 n 增加、飛行不再是小樣本組。各版本 Kruskal–Wallis 檢定 p 值皆遠小於 0.05，只能描述為「各屬性的 SI 分布有差異」。

### 8.4 AI 使用說明

本專題使用 Claude（對話介面）與 Claude Code（產生 notebook 程式碼）輔助。研究問題、資料清理、指標定義與最後的結論判斷由我負責；AI 主要用來檢查我的計算、提出可能遺漏的問題，以及加快寫程式的速度。以下依使用情境逐項說明。

#### 1. 檢查我先算出的 SI 結果
我先用自己清理好的 Pokemon_clean.csv 算出各屬性的平均 SI 排名，再請 AI 檢查。
- AI 重算後的數值和我的結果一致，並指出我用的是母體標準差（ddof=0）；如果改用 ddof=1，數值會整體變大（岩石 0.374 → 0.410）。
  → 採用。我在報告中註明 ddof=0，並把兩種算法的差異列成一筆驗證紀錄。
- AI 指出改用中位數時，鋼系（0.372）會超過岩石系（0.336）。
  → 採用。原本我的結論只寫「岩石系最特化」，改成同時報告兩種排名：依平均岩石第 1（0.374）、依中位數鋼第 1（0.372），兩者排名相反，並說明岩石組的分布輕微右偏（上半部有多隻 SI 較高的個體），所以平均高於中位數。
- AI 建議用 Kruskal–Wallis 檢定確認組間差異。
  → 採用，但只作為輔助。結論只寫「分布有差異」，不推論原因。

#### 2. 結論用詞
我原本寫「岩石與鋼系較偏向特化設計」「屬性反映能力分配策略」。AI 提醒這些說法隱含設計者的意圖，超出資料能支持的範圍。
→ 採用。改成只描述數值分布，並在限制中說明資料不含實戰勝率。

#### 3. 資料處理上的建議
- AI 提醒 Type 2 的 "N/A" 用 pandas 預設讀法會被轉成 NaN。
  → 採用。讀檔時改用 keep_default_na=False，並比對兩種讀法的筆數。
- AI 指出洛托姆的家電形態、超能妙喵的公母形態等，六項能力完全相同。
  → 部分採用。我只標記這些形態，不直接刪除，因為依規範，分析單位是「形態列」；組內決定不合併，只保留標記。
- AI 一開始建議用「每個圖鑑編號只留第一筆」的方式做穩健性比較。
  → 不採用作為預設做法。同一編號可能代表不同形態，我改成先確認資料單位，再以「排除特殊形態」作為獨立的敏感度版本。特殊形態的定義由組內討論決定。

#### 4. 我自行訂定、AI 依此產生程式的部分
以下規則由我先訂好，再交給 Claude Code 實作：
- 基準分組使用 Type 1；敏感度比較包括納入 Type 2、排除傳說、排除特殊形態。
- 雙屬性展開時，每筆形態在各所屬屬性各計一次；全體基準一律用同一篩選樣本的原始形態列，避免重複加權。
- TAI（屬性能力優勢指數）的公式與輸出欄位。

#### 5. Claude Code 產生的程式碼與我的檢查
- **由 Claude Code 產生的部分**：我先寫好一份任務指令（欄位比對、品質檢查、樣本版本、SI／TAI 定義、圖表規格、核對基準與驗證紀錄格式），Claude Code 依指令寫出整本 notebook 的程式碼，包括：欄位比對與資料品質檢查、`make_sample()` 樣本版本函式、SI 與能力比例計算、TAI 長表、分組摘要與排名、Kruskal–Wallis 檢定、中文字型設定，以及箱型圖、雷達圖、TAI 熱力圖三張圖；各節的觀察文字初稿也由它依程式輸出撰寫。
- **檢查方式**：我在指令中事先給定核對基準（800 筆、721 個圖鑑編號、Legendary 65 筆、Type 2 == "N/A" 386 筆、各屬性平均與中位數 SI、壺壺 SI 約 1.226），並要求數字對不上時回報原因、不得調整算法去湊數字；notebook 中程式比對的結果 17 項全部一致。我也要求程式內建以下檢查，並確認整本執行後所有 assert 都通過：以純 Python 手算壺壺、夢幻（SI = 0）與一隻隨機寶可夢的 SI，和程式結果比對；手算一組 TAI 與 tai.csv 比對；確認六項比例合計為 1；分析前後比對 Pokemon_clean.csv 的 MD5，確認原檔未被修改。
- **修改內容**：看過第一版結果後，我透過指示 Claude Code 做了以下調整：特殊形態定義採用規則 (a)（Form 含 Mega／Primal，50 筆），並刪除規則 (b) 與其對照版本 S3b；六項能力相同的形態決定不合併、只保留標記；刪除資料來源表中的取得日期，以及屬性相剋候選資料段落；修正本 AI 使用說明中與最終做法不一致的描述。

#### 6. 我的反思
AI 在「檢查」上最有幫助：它能很快重算並找出平均值和中位數的落差，這部分我原本沒注意到。不過，資料單位該怎麼定、哪些形態算特殊、結論可以說到什麼程度，AI 的第一版建議不一定符合專題要求，最後都需要我依照資料和規範自己判斷。
""")

# =====================================================================
md(r"""
## 9. 結論（只描述數值分布）

1. 在基準版本（Type 1、800 筆形態列、ddof=0）中，各屬性的 SI 分布有差異（Kruskal–Wallis p < 0.05）。平均 SI 最高的是岩石（0.374）、鋼（0.367）、地面（0.322）、蟲（0.315）；最低的是毒（0.193）。飛行平均 0.190，但 n=4，屬樣本少，不做排名結論。
2. 依中位數排名，鋼（0.372）高於岩石（0.336），與依平均的排名相反。岩石組沒有超出 1.5×IQR 的極端值，但上半部有多隻 SI 在 0.57–0.70 之間的個體，分布輕微右偏，使平均高於中位數。全資料 SI 最高的壺壺（SI ≈ 1.226）主屬性為蟲，在基準版本計入蟲組而非岩石組。
3. TAI 顯示 SI 較高的屬性（鋼、岩石、地面）在防禦等少數能力上明顯高於全體基準（>100），在速度、特攻等項目低於基準，這就是「能力分配不均」在屬性平均上的呈現。
4. 三種敏感度版本（S1 納入 Type 2、S2 排除傳說、S3 排除 Mega／原始回歸）中，岩石與鋼的平均排名都在前 2，但名次會互換（S2 鋼第 1）。
5. 同一屬性內 SI 差距很大（見箱型圖、雷達圖與各屬性最高／最低個體表），屬性組的中心值不能代表每一個個體。

**限制與用詞說明**：本分析只描述資料中能力值的分布，不推論遊戲的設計意圖或因果關係，也不代表實戰強弱。**資料不含實戰勝率、招式、特性或對戰使用率**。

## 待確認事項

- ~~特殊形態定義~~：已決定採用 Form 含 Mega/Primal（50 筆）。
- ~~六項能力完全相同的形態是否合併~~：已決定**不合併**，只保留 `same_stats_in_dex` 旗標。
""")

code(r"""
MD5_AFTER = md5(DATA_PATH)
print("Pokemon_clean.csv MD5（分析後）:", MD5_AFTER)
assert MD5_BEFORE == MD5_AFTER, "原始資料檔被修改了！"
print("✔ Pokemon_clean.csv 未被修改")
print("\noutputs/ 檔案：", sorted(p.name for p in OUT.iterdir()))
print("figures/ 檔案：", sorted(p.name for p in FIG.iterdir()))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "RQ2_type_specialization.ipynb")
print("wrote RQ2_type_specialization.ipynb with", len(cells), "cells")
