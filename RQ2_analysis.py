# -*- coding: utf-8 -*-
"""
寶可夢資料分析專題 RQ2：屬性與能力特化程度
==========================================

研究問題：
    不同屬性的寶可夢，六項能力分配的「特化程度」分布是否不同？
    各屬性在哪些能力上高於或低於全體基準？

資料：
    Pokemon_clean.csv（由 Kaggle「Pokémon with stats」清理而來，800 筆、15 欄）
    本程式只讀取、不修改這個檔案；所有結果另存到 outputs/ 與 figures/。

指標：
    SI （能力特化指數）＝ 六項能力的母體標準差（ddof=0）÷ 六項能力的平均
         → 越高代表能力分配越不均；六項都一樣時 SI = 0
    TAI（屬性能力優勢指數）＝ 屬性組某能力平均 ÷ 同一樣本全體該能力平均 × 100
         → 100 代表和全體一樣；大於 100 代表高於全體

樣本版本：
    基準：Type 1 分組，全部 800 筆
    S1  ：Type 1 + Type 2 展開（雙屬性在兩個屬性各算一次）
    S2  ：排除傳說寶可夢
    S3  ：排除特殊形態（Form 含 Mega 或 Primal）

執行方式：
    把本檔和 Pokemon_clean.csv 放在同一個資料夾，執行
        python RQ2_analysis.py
    需要的套件：pandas、numpy、matplotlib、scipy
"""

import hashlib
import logging
import math
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # 不開視窗，直接存圖
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import kruskal


# =====================================================================
# 0. 基本設定
# =====================================================================

DATA_PATH = Path("Pokemon_clean.csv")
OUT = Path("outputs")                      # 表格輸出資料夾
FIG = Path("figures")                      # 圖片輸出資料夾
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# 六項能力欄位
STATS = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]

# 預期的 15 個欄位（順序也要相同）
EXPECTED_COLS = ["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Total",
                 "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed",
                 "Generation", "Legendary"]

# 屬性與能力的中文名稱（畫圖用）
TYPE_ZH = {"Normal": "一般", "Fire": "火", "Water": "水", "Grass": "草", "Electric": "電",
           "Ice": "冰", "Fighting": "格鬥", "Poison": "毒", "Ground": "地面", "Flying": "飛行",
           "Psychic": "超能力", "Bug": "蟲", "Rock": "岩石", "Ghost": "幽靈", "Dragon": "龍",
           "Dark": "惡", "Steel": "鋼", "Fairy": "妖精"}
STAT_ZH = {"HP": "HP", "Attack": "攻擊", "Defense": "防禦",
           "Sp. Atk": "特攻", "Sp. Def": "特防", "Speed": "速度"}

SMALL_N = 10                               # n < 10 的組別視為「樣本少」，不排名


def md5(path):
    """計算檔案的 MD5，用來確認原始資料在分析前後沒有被修改。"""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# 處理紀錄：每個步驟記下「處理前筆數 → 處理後筆數」與原因
process_log = []


def log_step(step, n_before, n_after, reason):
    process_log.append({"步驟": step, "處理前筆數": n_before,
                        "處理後筆數": n_after, "原因／說明": reason})


MD5_BEFORE = md5(DATA_PATH)
print("Pokemon_clean.csv MD5（分析前）:", MD5_BEFORE)


# =====================================================================
# 1. 讀檔與欄位比對
# =====================================================================

# 重要：Type 2 用字串 "N/A" 表示「沒有第二屬性」。
# pandas 預設會把 "N/A" 自動轉成 NaN（缺失值），所以一定要加 keep_default_na=False。
df = pd.read_csv(DATA_PATH, keep_default_na=False)

print("\n[1] 欄位比對")
print("實際欄名:", list(df.columns))
if list(df.columns) != EXPECTED_COLS:
    # 欄位不一致就停下來，不自動改名繼續
    raise ValueError("欄位與預期不一致，請人工確認！")
print("✔ 15 個欄位名稱與順序全部一致")
log_step("讀檔 read_csv(keep_default_na=False)", 800, len(df), "欄位比對 15/15 一致")


# =====================================================================
# 2. 資料品質檢查
# =====================================================================
print("\n[2] 資料品質檢查")

# 2.1 兩種讀法的對照：證明預設讀法會把 "N/A" 變成 NaN
df_default = pd.read_csv(DATA_PATH)
print(f"預設讀法：Type 2 為 NaN 的筆數 = {df_default['Type 2'].isna().sum()}")
print(f"keep_default_na=False：Type 2 == 'N/A' 的筆數 = {(df['Type 2'] == 'N/A').sum()}")
del df_default

# 2.2 型別：能力值等要是數值，Legendary 要是布林
for c in STATS + ["Total", "#", "Generation"]:
    assert pd.api.types.is_numeric_dtype(df[c]), f"{c} 不是數值"
if not pd.api.types.is_bool_dtype(df["Legendary"]):
    # 如果被讀成字串 "TRUE"/"FALSE"，就轉成布林
    df["Legendary"] = df["Legendary"].map({"TRUE": True, "FALSE": False})
assert pd.api.types.is_bool_dtype(df["Legendary"])
print("✔ 型別正確；Legendary 筆數 =", int(df["Legendary"].sum()))

# 2.3 空值：Type 2 的 "N/A" 視為單屬性，其他欄位不應有空值
other = [c for c in df.columns if c != "Type 2"]
bad = df[(df[other].astype(str).apply(lambda s: s.str.strip().isin(["", "N/A"]))).any(axis=1)]
print(f"Type 2 以外的欄位有空值的列數：{len(bad)}")
log_step("空值檢查", len(df), len(df), f"單屬性 {(df['Type 2'] == 'N/A').sum()} 筆；其他欄位空值 {len(bad)} 列")

# 2.4 重複：Form_ID 與整列都不應重複；# 重複代表同一隻的不同形態，不去重
assert df["Form_ID"].duplicated().sum() == 0
assert df.duplicated().sum() == 0
dup_dex = df[df["#"].duplicated(keep=False)].sort_values(["#", "Form_ID"])
dup_dex[["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Total"]].to_csv(
    OUT / "dex_duplicate_groups.csv", index=False, encoding="utf-8-sig")
print(f"圖鑑編號數：{df['#'].nunique()}；# 重複 {dup_dex['#'].nunique()} 組（不同形態，不去重）")
log_step("重複檢查", len(df), len(df), "Form_ID 與整列皆無重複；# 重複為不同形態，不去重")

# 同一個 # 底下六項能力完全相同的形態（例如洛托姆家電形態）：只標記、不合併
df["same_stats_in_dex"] = df.duplicated(subset=["#"] + STATS, keep=False)
identical = df[df["same_stats_in_dex"]]
identical[["Form_ID", "#", "Name", "Form", "Type 1", "Type 2"] + STATS].to_csv(
    OUT / "identical_stat_forms.csv", index=False, encoding="utf-8-sig")
print(f"同一 # 下能力完全相同的形態：{len(identical)} 列（只標記，不合併）")
log_step("標記能力相同形態", len(df), len(df), "加上 same_stats_in_dex 旗標，不合併")

# 2.5 加總檢查：六項能力加總應等於 Total，不相等的列另存（0 筆也輸出）
stat_sum = df[STATS].sum(axis=1)
anomaly = df[stat_sum != df["Total"]]
anomaly.to_csv(OUT / "anomaly_total.csv", index=False, encoding="utf-8-sig")
print(f"六項加總 ≠ Total 的筆數：{len(anomaly)}")
log_step("Total 加總檢查", len(df), len(df), f"不一致 {len(anomaly)} 筆")

# 2.6 特殊形態旗標：Form 含 Mega（Mega 進化）或 Primal（原始回歸）
df["is_special_form"] = df["Form"].str.contains("Mega|Primal", regex=True)
df[df["is_special_form"]][["Form_ID", "#", "Name", "Form", "Type 1", "Legendary"]].to_csv(
    OUT / "special_form_list.csv", index=False, encoding="utf-8-sig")
print(f"特殊形態（Mega／Primal）筆數：{df['is_special_form'].sum()}")
log_step("建立 is_special_form 旗標", len(df), len(df), "Form 含 Mega/Primal；未刪除")


# =====================================================================
# 3. 樣本版本
# =====================================================================

VERSIONS = {
    "基準": dict(口徑="Type 1", 規則="全部形態列"),
    "S1": dict(口徑="Type 1+2 展開", 規則="雙屬性展開，每個屬性各計一次"),
    "S2": dict(口徑="Type 1", 規則="排除 Legendary == True"),
    "S3": dict(口徑="Type 1", 規則="排除 is_special_form（Mega/Primal）"),
}


def make_sample(data, version):
    """依版本產生樣本。

    回傳兩個 DataFrame：
        group：用來分組的列，分組依據放在 Group_Type 欄
        base ：同一篩選樣本的「原始形態列」，用來計算全體基準
    S1 展開後雙屬性會出現兩次，所以全體平均一定要用 base，
    不能用 group，否則雙屬性的寶可夢會被重複加權。
    """
    # 第一步：依版本篩選
    if version in ("基準", "S1"):
        base = data.copy()
    elif version == "S2":
        base = data[~data["Legendary"]].copy()
    elif version == "S3":
        base = data[~data["is_special_form"]].copy()
    else:
        raise ValueError(version)

    # 第二步：決定分組方式
    if version == "S1":
        t1 = base.assign(Group_Type=base["Type 1"])                     # 全部依 Type 1
        t2 = base[base["Type 2"] != "N/A"]                              # 只取雙屬性
        t2 = t2.assign(Group_Type=t2["Type 2"])                         # 再依 Type 2
        group = pd.concat([t1, t2], ignore_index=True)                  # 接起來
    else:
        group = base.assign(Group_Type=base["Type 1"])
    return group, base


# =====================================================================
# 4. 指標計算
# =====================================================================
print("\n[4] 指標計算")

# 4.1 SI：先確認分母（六項平均）大於 0
stat_mean = df[STATS].mean(axis=1)
assert (stat_mean > 0).all(), "有六項平均 ≤ 0 的列"
# axis=1：每一列（每一隻）橫向計算；ddof=0：母體標準差（除以 6）
df["SI"] = df[STATS].std(axis=1, ddof=0) / stat_mean

# 能力比例：各項 ÷ 六項加總，六項比例合計應為 1
RATIO_COLS = [f"{s}_ratio" for s in STATS]
for s, r in zip(STATS, RATIO_COLS):
    df[r] = df[s] / stat_sum
assert np.isclose(df[RATIO_COLS].sum(axis=1), 1).all(), "比例合計不等於 1"
print("✔ SI 計算完成；六項比例合計皆為 1")


def si_by_hand(vals):
    """不用 numpy／pandas，用純 Python 一步步算 SI，用來核對程式結果。"""
    n = len(vals)
    mean = sum(vals) / n                                  # 平均
    var = sum((v - mean) ** 2 for v in vals) / n          # 變異數（除以 n，即 ddof=0）
    return math.sqrt(var) / mean                          # 標準差 ÷ 平均


# 手算驗證：壺壺、夢幻（SI 應為 0）、隨機一隻
rng = random.Random(2026)
rand_row = df.loc[rng.choice(list(df.index))]
checks = [
    ("壺壺 Shuckle", [20, 10, 230, 10, 230, 5], df.loc[df["Name"] == "Shuckle", "SI"].iloc[0]),
    ("夢幻 Mew", [100] * 6, df.loc[df["Name"] == "Mew", "SI"].iloc[0]),
    (f"隨機 {rand_row['Name']}", [int(rand_row[s]) for s in STATS], rand_row["SI"]),
]
for name, vals, prog in checks:
    hand = si_by_hand(vals)
    print(f"  {name}: 手算 {hand:.6f}／程式 {prog:.6f}")
    assert np.isclose(hand, prog), f"{name} 手算與程式不一致"
print("✔ SI 手算與程式一致")

# 逐筆輸出
si_cols = ["Form_ID", "#", "Name", "Form", "Type 1", "Type 2", "Legendary",
           "is_special_form", "same_stats_in_dex"] + STATS + RATIO_COLS + ["SI"]
df[si_cols].to_csv(OUT / "si_per_form.csv", index=False, encoding="utf-8-sig")

# 4.2 TAI：每個版本 × 每個屬性 × 每項能力
samples, sample_rows, tai_rows = {}, [], []
for v, meta in VERSIONS.items():
    g, b = make_sample(df, v)
    samples[v] = (g, b)
    sample_rows.append({"版本": v, "分組口徑": meta["口徑"], "篩選規則": meta["規則"],
                        "原始形態列數（全體基準用）": len(b), "分組用列數": len(g)})
    overall = b[STATS].mean()                 # 全體基準：一律用原始形態列 b
    for t, sub in g.groupby("Group_Type"):
        for s in STATS:
            tai_rows.append({"版本": v, "分組口徑": meta["口徑"], "屬性": t,
                             "屬性中文": TYPE_ZH[t], "能力欄": s,
                             "組平均": sub[s].mean(), "全體平均": overall[s],
                             "TAI": sub[s].mean() / overall[s] * 100, "樣本數": len(sub)})
    if v != "基準":
        log_step(f"{v} 樣本", len(df), len(g), meta["規則"])

pd.DataFrame(sample_rows).to_csv(OUT / "sample_versions.csv", index=False, encoding="utf-8-sig")
tai = pd.DataFrame(tai_rows)
tai.to_csv(OUT / "tai.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(sample_rows).to_string(index=False))

# TAI 手算核對：基準版本的岩石 × 防禦
rock_def = df.loc[df["Type 1"] == "Rock", "Defense"]
tai_hand = (rock_def.sum() / len(rock_def)) / (df["Defense"].sum() / len(df)) * 100
tai_tbl = tai.query("版本 == '基準' and 屬性 == 'Rock' and 能力欄 == 'Defense'")["TAI"].iloc[0]
assert np.isclose(tai_hand, tai_tbl)
print(f"✔ TAI 手算核對（岩石×防禦）：{tai_hand:.4f} = {tai_tbl:.4f}")


# =====================================================================
# 5. 分組比較
# =====================================================================
print("\n[5] 分組比較")


def summarize(x):
    """一組 SI 的描述統計。"""
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    return pd.Series({"n": len(x), "平均": x.mean(), "中位數": x.median(),
                      "標準差(ddof=0)": x.std(ddof=0), "Q1": q1, "Q3": q3, "IQR": q3 - q1,
                      "最小值": x.min(), "最大值": x.max()})


summ_list = []
for v in VERSIONS:
    g, _ = samples[v]
    s = g.groupby("Group_Type")["SI"].apply(summarize).unstack()
    s["n"] = s["n"].astype(int)
    s.insert(0, "屬性中文", [TYPE_ZH[t] for t in s.index])
    s.insert(0, "版本", v)
    s["樣本少(n<10)"] = s["n"] < SMALL_N
    ok = ~s["樣本少(n<10)"]                                    # 只有 n ≥ 10 才排名
    s["平均排名"] = s["平均"].where(ok).rank(ascending=False, method="min")
    s["中位數排名"] = s["中位數"].where(ok).rank(ascending=False, method="min")
    s["兩種排名不同"] = ok & (s["平均排名"] != s["中位數排名"])
    summ_list.append(s.reset_index().rename(columns={"Group_Type": "屬性"}))
si_summary = pd.concat(summ_list, ignore_index=True)
si_summary.to_csv(OUT / "si_group_summary.csv", index=False, encoding="utf-8-sig")

base_summary = si_summary[si_summary["版本"] == "基準"].sort_values("平均", ascending=False)
print(base_summary[["屬性中文", "n", "平均", "中位數", "平均排名", "中位數排名"]].round(3).to_string(index=False))

# 各屬性 SI 最高與最低的個體（基準版本）
ext = df.groupby("Type 1").apply(lambda d: pd.Series({
    "屬性中文": TYPE_ZH[d.name],
    "SI 最高": d.loc[d["SI"].idxmax(), "Name"] + " / " + d.loc[d["SI"].idxmax(), "Form"],
    "最高 SI": d["SI"].max(),
    "SI 最低": d.loc[d["SI"].idxmin(), "Name"] + " / " + d.loc[d["SI"].idxmin(), "Form"],
    "最低 SI": d["SI"].min()}), include_groups=False)
ext.to_csv(OUT / "si_extremes_by_type.csv", encoding="utf-8-sig")

# Kruskal–Wallis 檢定：只描述「各屬性 SI 分布是否有差異」，不推論因果
kw_rows = []
for v in VERSIONS:
    g, _ = samples[v]
    H, p = kruskal(*[sub["SI"].values for _, sub in g.groupby("Group_Type")])
    kw_rows.append({"版本": v, "H": H, "p 值": p,
                    "描述": "各屬性 SI 分布有差異" if p < 0.05 else "未觀察到分布差異"})
pd.DataFrame(kw_rows).to_csv(OUT / "kruskal.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(kw_rows).to_string(index=False))


# =====================================================================
# 6. 圖表
# =====================================================================
print("\n[6] 圖表")

# 關掉找字型時的提示訊息（不影響結果）
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# 中文字型：依序找系統中有的 CJK 字型
for name in ["Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC", "Heiti TC",
             "WenQuanYi Zen Hei", "Noto Sans CJK JP", "SimHei", "Arial Unicode MS"]:
    if name in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        break
else:
    raise RuntimeError("找不到中文字型，請先安裝（例如 fonts-noto-cjk）")
plt.rcParams["axes.unicode_minus"] = False          # 負號正常顯示
print("使用中文字型：", plt.rcParams["font.sans-serif"][0])


def save_fig(fig, filename):
    """存圖（dpi=150），並確認沒有缺字（中文變方框）。"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig.savefig(FIG / filename, dpi=150, bbox_inches="tight")
    assert not [x for x in w if "missing" in str(x.message).lower()], f"{filename} 有缺字"
    plt.close(fig)
    print("✔ 已存", FIG / filename)


# 6.1 箱型圖：基準版本各屬性 SI 分布，依中位數排序
order = df.groupby("Type 1")["SI"].median().sort_values(ascending=False).index.tolist()
counts = df["Type 1"].value_counts()
fig, ax = plt.subplots(figsize=(15, 7))
bp = ax.boxplot([df.loc[df["Type 1"] == t, "SI"] for t in order], patch_artist=True, widths=0.6,
                medianprops=dict(color="black", linewidth=1.6),
                flierprops=dict(marker="o", markersize=4, markerfacecolor="#555", alpha=0.7))
for patch, t in zip(bp["boxes"], order):
    if counts[t] < SMALL_N:                                 # 樣本少的組用淡色加斜線
        patch.set(facecolor="#dfe7f2", alpha=0.45, edgecolor="#999", hatch="//")
    else:
        patch.set(facecolor="#5b8cc6", alpha=0.9, edgecolor="#2c4f7c")

# 標出極端值（超出 1.5×IQR）的名稱，每組最多 3 個
for i, t in enumerate(order, start=1):
    sub = df[df["Type 1"] == t]
    q1, q3 = sub["SI"].quantile([0.25, 0.75])
    out = sub[(sub["SI"] > q3 + 1.5 * (q3 - q1)) | (sub["SI"] < q1 - 1.5 * (q3 - q1))]
    out = out.reindex((out["SI"] - sub["SI"].median()).abs().sort_values(ascending=False).index).head(3)
    for k, (_, r) in enumerate(out.iterrows()):
        label = r["Name"] if r["Form"] == "Base" else r["Form"]
        ax.annotate(label, (i, r["SI"]), xytext=(6, -3 + 9 * (k % 2)),
                    textcoords="offset points", fontsize=7.5)

ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels([f"{TYPE_ZH[t]}\n(n={counts[t]})" for t in order])
ax.set_ylabel("SI（能力特化指數，ddof=0）")
ax.set_xlabel("屬性（Type 1，依中位數由高到低排序）")
ax.set_title("基準版本：各屬性 SI 分布（淡色斜線 = n < 10，樣本少）")
ax.grid(axis="y", alpha=0.3)
save_fig(fig, "si_boxplot_type1.png")


# 6.2 雷達圖：高 SI 與低 SI 的代表個體，所有軸同一刻度
def radar(ax, rows, title, rmax):
    angles = np.linspace(0, 2 * np.pi, len(STATS), endpoint=False).tolist()
    angles += angles[:1]                                    # 首尾相接才會閉合
    for (label, vals), color in zip(rows, ["#c0392b", "#2c7fb8"]):
        v = list(vals) + [vals[0]]
        ax.plot(angles, v, color=color, linewidth=2, label=label)
        ax.fill(angles, v, color=color, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([STAT_ZH[s] for s in STATS])
    ax.set_ylim(0, rmax)
    ax.set_title(title, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.12), fontsize=8)


def stat_row(r):
    """把一列資料轉成（圖例文字, 六項能力）。"""
    label = r["Name"] if r["Form"] == "Base" else r["Form"]
    return f"{label}（SI={r['SI']:.3f}）", r[STATS].astype(float).tolist()


RMAX = int(np.ceil(df[STATS].values.max() / 50) * 50)        # 全資料最大值，向上取到 50 的倍數
rock = df[df["Type 1"] == "Rock"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), subplot_kw=dict(polar=True))
radar(axes[0], [stat_row(df[df["Name"] == "Shuckle"].iloc[0]), stat_row(df[df["Name"] == "Mew"].iloc[0])],
      "全體 SI 最高（壺壺）vs SI = 0（夢幻）", RMAX)
radar(axes[1], [stat_row(rock.loc[rock["SI"].idxmax()]), stat_row(rock.loc[rock["SI"].idxmin()])],
      "岩石屬性內 SI 最高 vs 最低", RMAX)
fig.suptitle(f"六項能力雷達圖（所有軸同一刻度 0–{RMAX}）", y=1.02)
fig.tight_layout()
save_fig(fig, "radar_high_low_si.png")

# 6.3 TAI 熱力圖：基準版本，以 100 為中心的發散色盤（紅 > 100，藍 < 100）
mat = tai[tai["版本"] == "基準"].pivot(index="屬性", columns="能力欄", values="TAI")[STATS].loc[order]
vmax = abs(mat.values - 100).max()
fig, ax = plt.subplots(figsize=(8.5, 10))
im = ax.imshow(mat.values, cmap="RdBu_r", aspect="auto",
               norm=TwoSlopeNorm(vcenter=100, vmin=100 - vmax, vmax=100 + vmax))
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat.values[i, j]
        ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(val - 100) > vmax * 0.6 else "black")
ax.set_xticks(range(len(STATS)))
ax.set_xticklabels([STAT_ZH[s] for s in STATS])
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{TYPE_ZH[t]} (n={counts[t]})" + (" ※樣本少" if counts[t] < SMALL_N else "")
                    for t in order])
ax.set_title("基準版本 TAI 熱力圖（100 = 全體平均；紅 > 100，藍 < 100）")
fig.colorbar(im, ax=ax, shrink=0.6, label="TAI")
save_fig(fig, "tai_heatmap_type1.png")


# =====================================================================
# 7. 核對基準
# =====================================================================
print("\n[7] 核對基準")

bm = base_summary.set_index("屬性")
r3 = lambda x: round(float(x), 3)                   # 取到小數第 3 位
bench = [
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
bench_df = pd.DataFrame(bench, columns=["項目", "核對基準", "實際"])
bench_df["一致"] = bench_df["核對基準"] == bench_df["實際"]
bench_df.to_csv(OUT / "benchmark_check.csv", index=False, encoding="utf-8-sig")
print(bench_df.to_string(index=False))
# 對不上就停下來回報，不調整算法去湊數字
assert bench_df["一致"].all(), "核對基準有不一致項目，請回報並找原因"
print(f"✔ {len(bench)} 項核對基準全部一致")


# =====================================================================
# 8. 收尾：處理紀錄與原檔檢查
# =====================================================================
pd.DataFrame(process_log).to_csv(OUT / "processing_log.csv", index=False, encoding="utf-8-sig")

assert md5(DATA_PATH) == MD5_BEFORE, "原始資料檔被修改了！"
print("\n✔ Pokemon_clean.csv 未被修改")
print("輸出表格：", sorted(p.name for p in OUT.glob("*.csv")))
print("輸出圖片：", sorted(p.name for p in FIG.glob("*.png")))
