# figures_in_order/ 图专夹索引（按正文/附录出现顺序）

**建夹时间**：2026-08-01
**目的**：以论文实际阅读顺序（LaTeX 编译后 PDF 里图片出现的先后）
罗列所有 figure，供 Alan 博士与 Econometrica 编辑室做视觉快速核对。

**图源目录**：`figures/`（原命名 `Fig02/03/07/S01`，历史遗留编号不连续）
**图目标目录**：`figures_in_order/`（**按正文出现顺序连续编号 Fig1-Fig4**）

---

## 主论文（`ftei_econometrica.pdf`）图片顺序

论文总计 **4 张图**（全部在主论文里，Online Supplement 无图）。

| 顺序 | 新文件名 | 源文件名 | 章节 | LaTeX label | Caption 摘要 |
|---|---|---|---|---|---|
| **1** | `Fig1_ftei_M_main__section2.png` | `Fig02_ftei_M_main.png` | §2 The FTEI Family | `fig:ftei_M_main` | Canonical $\FTEIM$ 在 S&P 500 上的滚动轨迹，预览 crisis-episode signature |
| **2** | `Fig2_beta_vix_family__section5_2.png` | `Fig03_beta_vix_family.png` | §5.2 Main Results | `fig:beta_vix_family` | 9-cell $\hat\beta_{\VIX}$ 点估计 + 95% Newey-West CI 可视化（FTEI-M/R1/R2 × S&P/NASDAQ/DJ） |
| **3** | `Fig3_mc_dose_response__section5_4.png` | `Fig07_mc_panelB_sensitivity.png` | §5.4 Persistence Channel | `fig:mc_dose_response` | GARCH(1,1) forward-pseudo-VIX MC dose-response curve across 3 persistence regimes |
| **4** | `Fig4_beta_vix_subsample__section6_1.png` | `FigS01_beta_vix_subsample.png` | §6.1.2 Exogenous 2008 GFC | `fig:beta_vix_subsample` | Pre/post-Lehman $\hat\beta_{\VIX}$ overlay with 95% NW bands across 9 cells |

---

## Online Supplement（`online_supplement.pdf`）图片顺序

**无图**（Online Supplement 全部用表格 + 证明文本承载论证）。

---

## 图版命名逻辑

- **旧命名的问题**：`Fig02 → Fig03 → Fig07 → FigS01` 编号不连续
  + Fig01/04/05/06/08/09 是历史生成但**没被最终版本使用**的候选图
  + FigS01 的 "S" 前缀让读者误以为它在 Online Supplement，实际却在主论文 §6.1.2
- **新命名的三段结构**：`FigN_shortLabel__sectionK.png`
  + `FigN` = 主论文里第 N 张图（1-4，连续）
  + `shortLabel` = 图的英文短标签（对应 LaTeX `\label{}`）
  + `sectionK` = 该图所在的章节号（供快速定位）

---

## 与主论文 PDF 物理页对齐

| Fig | 新命名 | v3.0 v7 编译后物理页 |
|---|---|---|
| Fig1 | `Fig1_ftei_M_main__section2.png` | p6-7 |
| Fig2 | `Fig2_beta_vix_family__section5_2.png` | p19 |
| Fig3 | `Fig3_mc_dose_response__section5_4.png` | p24 |
| Fig4 | `Fig4_beta_vix_subsample__section6_1.png` | p31 |

---

## 备注：投稿源码一致性（2026-08-01 已同步）

**已完成的一致性动作**：

1. `figures/` 里主论文实际引用的 4 张 png **重命名**为连续命名
   `Fig1_ftei_M_main.png / Fig2_beta_vix_family.png /
   Fig3_mc_dose_response.png / Fig4_beta_vix_subsample.png`
2. 主论文源码 4 处 `\includegraphics` **全部同步**到新命名
   (§2 / §5.2 / §5.4 / §6.1)
3. 主论文 xelatex 三 pass 重编：**42 pp / 0 undefined / 0 hard errors** ✅
4. 未使用的历史候选图（`Fig01/04/05/06/08/09` 主论文 6 张 +
   `FigS01-S12` supplement 12 张 = 21 张）**归档到** `figures/_legacy/`

**当前投稿目录 `figures/`（清洁）**：
```
Fig1_ftei_M_main.png            (§2)
Fig2_beta_vix_family.png        (§5.2)
Fig3_mc_dose_response.png       (§5.4)
Fig4_beta_vix_subsample.png     (§6.1)
_legacy/                        (21 张归档，投稿时可选择打包或忽略)
```

**投稿建议**：把 `figures/` 主目录 4 张与源码里 4 处 `\includegraphics`
一一对应，`_legacy/` 不打包进投稿 zip。
