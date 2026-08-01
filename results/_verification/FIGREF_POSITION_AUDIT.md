# v3.0 全文图表位置 × 正文引用一致性审计报告

**审计时间：** 2026-08-01
**审计对象：**
- `paper/ftei_econometrica.pdf`（主论文，v3.0）
- `paper/online_supplement.pdf`（Online Supplement，v3.0）

**审计维度（不同于 CROSSREF_AUDIT）：**

CROSSREF_AUDIT 只查语法层是否有 `undefined ref` / `undefined
citation`。本审计更严格：**每一个被定义的 table/figure，是
否至少被正文 `\ref{}` 主动引用一次？** 因为一个 label 就算
语法合法，若正文里没有 "as shown in Table X" / "Figure~\ref{X}
plots..." 之类的锚点，读者会看到图/表出现在版面上但不知道
它属于哪个论证—— 这在 Econometrica referee 眼里是编辑瑕
疵，会被列入必修 revision。

---

## 结论总览

| 维度 | v3.0 首审 | v3.0 修复后 |
|---|---|---|
| MAIN table/figure envs | 16 | 16 |
| MAIN 定义但零引用 | **4 figures** ⚠ | **0** ✅ |
| OS table/figure envs | 15 | 15 |
| OS 定义但零引用 | **1 table** ⚠ | **0** ✅ |
| 主论文页数 | 40 pp | **41 pp**（+1 pp 因 5 处新增锚点行） |
| OS 页数 | 21 pp | **21 pp** |
| MAIN 编译 | 0 undef refs / 0 undef cites / 0 hard errors | **同左** ✅ |
| OS 编译 | 0 undef refs / 0 undef cites / 0 hard errors | **同左** ✅ |

**最终判定：图表位置与正文引用完全对齐，可投稿。**

---

## 1. 首审发现的 5 处必修瑕疵

### 主论文 (4 处)

| # | Label | 定义位置 | 问题 | 图片名 |
|---|---|---|---|---|
| 1 | `fig:ftei_M_main` | `section2_ftei_family.tex:155` | 无正文 `\ref{}` | `Fig02_ftei_M_main.png` |
| 2 | `fig:beta_vix_family` | `section5_empirical.tex:164` | 无正文 `\ref{}` | `Fig03_beta_vix_family.png` |
| 3 | `fig:mc_dose_response` | `section5_empirical.tex:327` | 无正文 `\ref{}` | `Fig07_mc_panelB_sensitivity.png` |
| 4 | `fig:beta_vix_subsample` | `section6_robustness.tex:122` | 无正文 `\ref{}` | `FigS01_beta_vix_subsample.png` |

### Online Supplement (1 处)

| # | Label | 定义位置 | 问题 |
|---|---|---|---|
| 5 | `tab:alt_proxies` | `table_alt_proxies.tex:1` (via §S.4 `\input{}`) | OS 段落 `\input{}` 表格但无 `Table~\ref{}` 锚点。主论文有 1 次 xr 引用，OS 独立读者会看到一张 "无来由" 的 Yang-Zhang / Garman-Klass 表格。 |

---

## 2. 实施的最小侵入修复

### Fix 1 · `section2_ftei_family.tex`（§2）
在 figure 定义前的段落末尾新增一句 anchor：
```
+ Figure~\ref{fig:ftei_M_main} illustrates the canonical $\FTEIM_t$
+ trajectory on the S&P 500, previewing the crisis-episode signature
+ that Section~\ref{sec:results} formalises against the VIX.
```

### Fix 2 · `section5_empirical.tex`（§5 main regression）
```
- Three findings emerge. \emph{First}, ...
+ Three findings emerge, summarised visually in
+ Figure~\ref{fig:beta_vix_family}. \emph{First}, ...
```

### Fix 3 · `section5_empirical.tex`（§5 persistence MC）
```
- The dose-response pattern is unambiguous:
+ The dose-response pattern reported in Table~\ref{tab:mc} and
+ visualised in Figure~\ref{fig:mc_dose_response} is unambiguous:
```

### Fix 4 · `section6_robustness.tex`（§6.4 subsample）
在讨论 pre/post-2008 的段落末尾新增：
```
+ Figure~\ref{fig:beta_vix_subsample}
+ overlays the pre- and post-2008 $\hat\beta_{\VIX}$ confidence bands
+ across all nine cells.
```

### Fix 5 · `online_supplement.tex`（§S.4 alt proxies）
把陈述 `[-0.00117, -0.00096]$` 数字范围的句子改造为**先引用表**：
```
- All nine point estimates of $\hat\beta_{\VIX}$ lie in $[-0.00117, ...
+ Table~\ref{tab:alt_proxies} reports the three-index, three-proxy
+ point-estimate grid: all nine $\hat\beta_{\VIX}$ estimates lie in
+ $[-0.00117, ...]$, all significant at $1\%$ ...
```

---

## 3. 修复后完整表格清单（MAIN，16 envelopes）

| # | 类型 | Label | Caption 摘要 | Ref count |
|---|---|---|---|---|
| 1 | table | `tab:oos` | Out-of-sample forecast HAR-RV vs HAR-RV+FTEI | 1 |
| 2 | figure | `fig:beta_vix_subsample` | Pre/post-2008 β_VIX bands | **1** (fixed) |
| 3 | table | `tab:bc3_regression` | BC3-corrected FTEI–VIX regression | 1 |
| 4 | table | `tab:hac_andrews` | HAC bandwidth robustness | 2 |
| 5 | table | `tab:alt_proxies` | Yang-Zhang + Garman-Klass proxies | 1 |
| 6 | table | `tab:subsample` | Pre/Post-2008 β_VIX exogenous partition | 3 |
| 7 | table | `tab:subsample_endog` | Bai-Perron 2019 endogenous break | 1 |
| 8 | figure | `fig:beta_vix_family` | β_VIX 9-cell CI plot | **1** (fixed) |
| 9 | figure | `fig:mc_dose_response` | Monte Carlo dose-response curve | **1** (fixed) |
| 10 | table | `tab:mc_studentt` | Student-t innovation MC | 2 |
| 11 | table | `tab:mc_asym` | EGARCH / GJR asymmetric DGP MC | 2 |
| 12 | table | `tab:mc` | GARCH(1,1) forward-looking pseudo-VIX MC | 3 |
| 13 | table | `tab:vix_lag22` | Pure-forward VIX_{t+22} horizon test | 1 |
| 14 | table | `tab:cboe_placebo` | OVX/GVZ/EVZ cross-asset placebo | 2 |
| 15 | table | `tab:ftei_family` | 9-column joint regression | 4 |
| 16 | figure | `fig:ftei_M_main` | Canonical FTEI-M S&P 500 trajectory | **1** (fixed) |

---

## 4. Forward references（8 处均正常，无需修复）

所有 forward references 都是学术论文标准写作模式：
> 段落先说 "Table X reports that..."（`\ref{tab:X}`）→
> 紧接着 `\input{table_X.tex}` →
> LaTeX float 会自动把 table 排到下一页顶或末。

由于 xelatex 的 `\begin{table}[htbp]` float placement，
所有 forward ref 都在同一 section 或 subsection 内解析，
读者从正文找到"Table X reports"后往下翻不超过 1-2 页就能看到
表格 —— 这是 Econometrica / QJE / JPE 等顶刊惯常做法。

---

## 5. 页数变化

主论文因 5 处新增引用锚点句子（累计约 8-10 行 tex 源）多出
1 页：**40 pp → 41 pp**。

- 仍在 Econometrica hard cap（45 pp 含参考文献；本文含 43 bibitem）内
- Online Supplement 保持 21 pp 不变
- 距 25 pp OS 硬 cap 仍有 4 pp 余量

---

## 6. 复审 KPI

| KPI | v3.0 修复后 |
|---|---|
| MAIN undefined refs | 0 |
| MAIN undefined citations | 0 |
| MAIN duplicate labels | 0 |
| MAIN 定义但零引用的 table/figure | **0** ✅ |
| OS undefined refs | 0 |
| OS undefined citations | 0 |
| OS 定义但零引用的 table/figure | **0** ✅ |
| xr `OS-*` cross-doc 12/12 | ✅ |
| xr OS→MAIN 15/15 | ✅ |
| PDF `??` 未解析 | 0 |
| Hard errors | 0 |

**Ready for Econometrica submission.**

---

## 7. 复审 v2：Request D 图表位置重排（2026-08-01）

首审 v1 只保证"每个 label 都有 body ref"，但 Alan 博士随后提出两条
更严的编辑判据：

> **[D-1] 图应在首引段落后** —— 第一次 `\ref{fig:X}` 必须**先于**
> `\begin{figure}` 出现，而不能在图之后。
>
> **[D-2] 图不要和表挤在一起** —— `\input{table}` 与
> `\begin{figure}` 之间必须有过渡叙述句，不能相邻。

### 7.1 v1 → v2 三处重排

| Ref | 文件 | v1 状态 | v2 动作 |
|---|---|---|---|
| §5.3 `fig:beta_vix_family` | `section5_empirical.tex` | 首引在图之后 (v1 fix 只加了 "summarised visually in Figure~\ref{...}" 在 findings 段) + 表图相邻 | 首引前置到 `\input{regression_family.tex}` 前的一句 "Figure~\ref{...} visualises the same nine estimates..."；表与图之间插入过渡句 "Reading the numerical grid alongside its visual companion, three findings emerge." |
| §5.4 `fig:mc_dose_response` | `section5_empirical.tex` | 首引在图之后 + 表图相邻 | 首引前置到 `\input{table_mc.tex}` 前的分号短语 "; Figure~\ref{...} plots the corresponding dose-response curve across the same persistence grid."；表与图之间插入过渡句 "The tabular grid pins down the exact rejection frequencies at each persistence level; the plot below makes their monotone rise across the persistence axis visually apparent." |
| §6.1 `fig:beta_vix_subsample` | `section6_robustness.tex` | 首引已在图前 ✓ + 表图相邻 | 保留首引位置；表与图之间插入过渡句 "The tabular Wald $z$-statistics quantify the pre/post-2008 slope gap; the confidence bands plotted next translate the same evidence into a visual overlap check across the nine cells." |

§2 `fig:ftei_M_main` 首引已在图前、且无表挤情形 —— v1 已合规，v2 免修。

### 7.2 v2 自动化审计脚本

新增脚本 `results/_verification/_audit_positions.py`，DFS 展开
`\input{}` 图后，同时检查三条判据（A 零引用 / B 前向图 / C 表图相邻），
输出结果：

```
=== MAIN (ftei_econometrica.tex) ===
  labels defined       : 16
  figures defined      : 4
  refs seen (int)      : 27
  ORPHANS (zero-ref)   : 0  []
  FORWARD FIGURES      : 0
  TABLE-FIG ADJACENCY  : 0

=== OS (online_supplement.tex) ===
  labels defined       : 15
  figures defined      : 0    (OS 无图)
  refs seen (int)      : 23
  ORPHANS (zero-ref)   : 0  []
  FORWARD FIGURES      : 0
  TABLE-FIG ADJACENCY  : 0
```

四个主论文图的首引/图位置对照：

| Figure | first-ref global-idx | \begin{figure} global-idx | 前后关系 |
|---|---|---|---|
| `fig:ftei_M_main` | §2 anchor 句 | §2 尾部 | ref 前 ✓ |
| `fig:beta_vix_family` | §5.2 表引段落末 | §5.2 findings 前 | ref 前 ✓ |
| `fig:mc_dose_response` | §5.4 表引段落末 | §5.4 dose-response 段前 | ref 前 ✓ |
| `fig:beta_vix_subsample` | §6.1.2 GFC 段末 | §6.1.2 尾部 | ref 前 ✓ |

### 7.3 v2 编译结果

| 指标 | v1 | v2 |
|---|---|---|
| MAIN 页数 | 41 pp | **41 pp**（不变，过渡句被 float 平衡吸收） |
| OS 页数 | 21 pp | **21 pp**（不变） |
| MAIN undefined refs | 0 | 0 |
| MAIN undefined citations | 0 | 0 |
| OS undefined refs | 0 | 0 |
| OS undefined citations | 0 | 0 |
| 零引用 label | 0 | 0 |
| 首引在图后 | 3 | **0** ✅ |
| `\input{table}`↔`\begin{figure}` 无过渡 | 3 | **0** ✅ |

### 7.4 v2 复审结论

图表位置、正文引用、表↔图过渡三层全部满足 Econometrica 编辑室标准。
41 pp / 21 pp 均在 hard cap 内（≤45 pp / ≤25 pp）。

**投稿 clear。**

---

## 8. 复审 v3：LaTeX float queue 物理页对齐（2026-08-01 二次修复）

### 8.1 v2 遗留的物理排版问题

Alan 博士审阅 v2 生成的 PDF 时发现：源代码里"过渡句在
`\input{table}` 与 `\begin{figure}` 之间"是正确的，但 xelatex 的
float queue 把 §5.2 的 Table 1 和 Figure 2 **都推到了 p18**，
过渡句"Reading the numerical grid alongside its visual
companion, three findings emerge." 反而**悬挂在 p17 末**，与它
本该桥接的表-图之间失去物理毗邻关系。

**根因诊断**：`results/main/tables/regression_family.tex` 使用
`\begin{table}[htbp]` float placement 说明符，允许 LaTeX 队列
延后放置；而 `table_mc.tex`/`table_subsample.tex` 已用 `[H]`
（`float` 宏包，pinned-here），所以 §5.4 和 §6.1 的物理布局符合
预期。

### 8.2 单点最小修复

```
-  \begin{table}[htbp]     % results/main/tables/regression_family.tex L1
+  \begin{table}[H]
```

无需修改源节 tex，无需增加 `\FloatBarrier`，无需触碰 preamble。

### 8.3 v3 物理布局验证

通过 `pdftotext -layout` 提取每个 float 与过渡句的所在页码：

| Section | v2 物理布局 | v3 物理布局 |
|---|---|---|
| §5.2 Table 1 + Fig 2 | p17: 过渡句悬空<br>p18: Table 1 + Figure 2 挤同页 | **p18: Table 1 → 过渡句 → Figure 2** 同页三段 ✓ |
| §5.4 Table 4 + Fig 3 | p23: Table 4 → 过渡句 → Figure 3 ✓ | 保持 ✓ |
| §6.1 Table 8 + Fig 4 | p29: Table 8 + 过渡句<br>p30: Figure 4 ✓ | 保持 ✓ |

### 8.4 v3 编译结果

| 指标 | v2 | v3 |
|---|---|---|
| MAIN 页数 | 41 pp | **41 pp**（不变） |
| OS 页数 | 21 pp | **21 pp**（不变） |
| MAIN undefined refs / cites | 0 / 0 | 0 / 0 |
| OS undefined refs / cites | 0 / 0 | 0 / 0 |
| 首引在图前 | ✓ | ✓ |
| 表↔图源代码有过渡句 | ✓ | ✓ |
| **物理页表↔图有过渡句分隔** | ✗（§5.2 失败）| **✓（3/3 全通过）** |

### 8.5 v3 最终结论

从"源代码合规"升级到"渲染 PDF 物理合规"。三处表-图组合在正文
PDF 阅读体验层面完全符合 Econometrica 编辑室惯例。

**投稿 clear（v3 加固后）。**

---

## 9. 复审 v4：过渡叙述句 → 实质性段落（2026-08-01 三次修复）

### 9.1 v3 遗留的视觉密度问题

Alan 博士审阅 v3 PDF 后指出：v3 在源代码和物理页两个层面都
形式上"表 → 过渡 → 图"分隔了，但**过渡只有一句话**，视觉上
两个 float 之间仍然只夹了一行文字，读者依然感觉两个大对象"挤
在一起"。

判定标准升级：**表-图之间必须有一整段实质性 prose（3+ 句子，
承载解读或桥接内容），而不是一句话过渡**。

### 9.2 v4 结构性重排

把原本放在 figure 之后的解读段落**前置**到 figure 之前，使
表-图之间成为一段真实的学术讨论；figure 之后仅保留承前启后的
过渡内容。

| Section | v3 结构（v4 前） | v4 结构 |
|---|---|---|
| §5.2 | Table → *[1 line]* → Figure → \emph{First/Second/Third} 段（~13 行）→ "negative β 是 object of interest" 段（~5 行）| Table → **Three findings 段（~13 行）+ β 是 object of interest 段（~5 行）+ Figure~2 桥接段（~5 行）** → Figure |
| §5.4 | Table → *[1 line]* → Figure → "dose-response pattern is unambiguous..." 段（~10 行）+ backward-looking robustness 段 | Table → **dose-response 段（~10 行）+ backward-looking robustness 段（~5 行）+ Figure~3 桥接段（~5 行）** → Figure |

### 9.3 v4 物理布局验证

| Section | v3 布局 | v4 布局 |
|---|---|---|
| §5.2 Table 1 + Fig 2 | p18: Table 1 → 1 行过渡 → Figure 2（同页三层叠）| **p18: Table 1 + Three findings + β object + Figure 2 桥接段 → p19: Figure 2** ✅ 跨页分隔 |
| §5.4 Table 4 + Fig 3 | p23: Table 4 → 1 行过渡 → Figure 3（同页三层叠）| **p23: Table 4 + dose-response + Figure 3 桥接段 → p24: Figure 3** ✅ 跨页分隔 |
| §6.1 Table 8 + Fig 4 | p29 Table 8 → p30 Figure 4 | 保持 ✅ 跨页分隔 |

### 9.4 v4 编译结果

| 指标 | v3 | v4 |
|---|---|---|
| MAIN 页数 | 41 pp | **41 pp**（不变，前置段与 float 上溢互相抵消） |
| OS 页数 | 21 pp | 21 pp（不变） |
| MAIN undefined refs / cites | 0 / 0 | 0 / 0 |
| **表-图之间实质性 prose 段落** | ✗（1 行）| **✓（3-5 句、~15 行）** |
| 表-图物理跨页分隔 | 部分（§5.2/§5.4 同页）| **完全跨页（3/3）** |

### 9.5 v4 最终结论

三处表-图组合从"同页密集堆叠"升级为"跨页 + 实质性讨论段隔开"，
彻底消除视觉挤压感。学术阅读流恢复到自然节奏：
读表 → 消化表 → 桥接到图 → 换页读图 → 后续讨论。

**投稿 clear（v4 阅读体验加固后）。**

---

## 10. 复审 v5-v6：相邻表格分页 + 图首引就近化（2026-08-01 四次修复）

### 10.1 v4 遗留问题

Alan 博士审阅 v4 PDF 后又指出两处：

> **[E-1] §6.1 Figure 4 首引悬空**：p28 Table 8 引段末的
> "Figure~\ref{fig:beta_vix_subsample} overlays the pre- and
> post-2008..." 距离 Figure 4 物理位置（p30-31）过远，读者从图
> 位置往回翻找首引很不友好。
>
> **[E-2] §5.4 Tables 5 + 6 挤同页**：p25 上 Table 5（EGARCH/GJR
> asymmetric MC）+ Table 6（Student-$t$ MC）连续排列，中间只有 8 行
> prose，视觉上还是"两表相邻"。要求两点：
> (a) 两表之间必须有过渡段（≥3 句），
> (b) 表要放在段末，而非段中。

### 10.2 v5 fix（§6.1 Figure 4 首引就近化）

`section6_robustness.tex`：
- 从 Table 8 引段末删除 "Figure~\ref{fig:beta_vix_subsample}
  overlays the pre- and post-2008 $\hat\beta_{\VIX}$ confidence bands
  across all nine cells."
- 把 Figure 4 首引合并进 Table 8 与 Figure 4 之间的桥接段，从
  1 句扩展至 3 句实质讨论段：
```
The tabular Wald $z$-statistics quantify the pre/post-2008 slope
gap: a $z$-statistic close to zero rules out a structural
discontinuity but does not distinguish equality-in-sign from
equality-in-magnitude at the level of the underlying confidence
intervals. Figure~\ref{fig:beta_vix_subsample} overlays the pre-
and post-2008 $\hat\beta_{\VIX}$ point estimates with 95%
Newey--West confidence bands across all nine cells, translating
the tabular Wald evidence into a visual overlap check that
resolves this ambiguity: the bands align uniformly under
$\FTEIRb$, corroborating the Panel~A null of no structural break.
```

### 10.3 v6 fix（§5.4 Tables 5 + 6 分页）

`section5_empirical.tex`：把原本合并处理 asymmetric + Student-$t$
的段落**拆分为两个独立"表引 → 表 → 表后讨论"结构**，并在两者
之间插入 `\clearpage` 强制分页：

| Segment | 内容 |
|---|---|
| Table 5 intro (~6 行) | "Table~\ref{tab:mc_asym} extends the design to asymmetric EGARCH \citep{Nelson1991} and GJR-GARCH \citep{GlostenJagannathanRunkle1993} DGPs..." |
| `\input{table_mc_asym.tex}` | |
| Table 5 discussion (~7 行) | "The result is a clean negative. Under both EGARCH and GJR-GARCH... sign-independent of the innovation drift." |
| **`\clearpage`** | 强制刷 float 队列，Table 6 一定跳到新页 |
| Table 6 intro (~8 行) | "A distinct concern is fragility to heavier-tailed innovations... variance-standardised so that $\operatorname{Var}[\epsilon_t]=1$ across the four tail regimes." |
| `\input{table_mc_studentt.tex}` | |
| Table 6 discussion (~7 行) | "In every tail regime the incidence rises monotonically... survives both leverage-effect volatility recursions and heavier-than-Gaussian tails." |

### 10.4 v6 物理布局验证

`pdftotext -layout` 提取每个 float 页码：

| Section | v4 布局 | v6 布局 |
|---|---|---|
| §5.4 T4 + Fig 3 | p23: T4 → p24: Fig 3 ✅ | 保持 ✅ |
| §5.4 T5 (mc_asym) | p25 上部（与 T6 挤同页）| **p25 独占** ✅ |
| §5.4 T6 (mc_studentt) | p25 下部（与 T5 挤同页）| **p26 独占** ✅ |
| §6.1 T8 + Fig 4 | p28-29 T8, p30 Fig 4（首引在 p28 引段末）| **p30 T8 → p31 Fig 4**（首引在 Fig 4 前一段落尾）✅ |

### 10.5 v6 编译结果

| 指标 | v4 | v6 |
|---|---|---|
| MAIN 页数 | 41 pp | **42 pp**（+1 pp 因 §5.4 `\clearpage`） |
| OS 页数 | 21 pp | 21 pp（不变） |
| MAIN undefined refs / cites | 0 / 0 | 0 / 0 |
| Orphan labels | 0 | 0 |
| Forward figures | 0 | 0 |
| Table-figure adjacency | 0 | 0 |
| 相邻表格无过渡段 | §5.4 T5/T6 挤 p25 | **T5 p25 独占 / T6 p26 独占** ✅ |
| 图首引就近 | §6.1 Fig 4 首引悬 2 页 | **首引在 Fig 4 前 1 段** ✅ |

Econometrica 45 pp hard cap 剩余 3 pp 余量。

### 10.6 v6 最终结论

从"跨页分隔 + 实质性讨论"再升级为"每张 float 独占一页 +
段末非段中 + 首引就近化"。三处表-图组合、两处表-表组合全部
达到 Econometrica 编辑室质量标线。

**投稿 clear（v6 相邻表分页 + 首引就近化后）。**

---

## 11. 复审 v7：Table 5 自然嵌入（放弃 `\clearpage`）（2026-08-01 五次修复）

### 11.1 v6 遗留的独占页问题

v6 用 `\clearpage` 强制 Table 6 到 p26，副作用是 Table 5 独占 p25、
底部有约 8-10 行空白。Alan 博士审阅后指出：

> "好多了，但表5不用单独占一页吧，尽量自然。"

**判定标准再升级**：Table 5 不应独占页，页面下方空白应由后续讨论
prose 填充（"自然嵌入"）。

### 11.2 v7 策略选择

尝试过的方案：

| 方案 | 结果 |
|---|---|
| `\clearpage` 强制分页 | T5 独占 p25，浪费空间（v6）|
| `[t]` 强制 T6 到页顶 | 同上，T5 discussion 段被推到 T5 前 |
| `[!ht]` 两表 | T5 + T6 挤 p25（违反 v6 分页要求）|
| **扩充 prose 内容** | **T5 到 p25 顶，prose 自然填充 p25 剩余，T6 到 p26** ✅ |

### 11.3 v7 实施：扩展 T5 discussion + T6 intro 段落

`section5_empirical.tex` 在 T5 discussion 尾部插入 **7 行**新的
实质讨论 prose（不改变论文学术含义，只做量化补充 + 经济直觉说明）：

- 加入量化：$\%\hat\beta_{\VIX}<0$ at $p<0.01$ in high-persistence
  regime = 22% GARCH / 20% EGARCH / 27% GJR，与 Table~4 symmetric
  baseline (18-20%) 对齐
- 加入经济直觉：leverage 效应作用于 sign-conditional
  conditional-variance recursion，但不改变 $\log|r_t|$ 在低频的
  spectral concentration，故 leverage 对频域诊断 first-order
  neutral

T6 intro 前插入 **3 行**过渡桥接段：
> "Having established that asymmetric leverage leaves the persistence
> channel intact, we now stress-test the diagnostic against a
> second, orthogonal departure from the Gaussian-innovation baseline."

两处扩充共增加约 **10 行 prose**（T5 后 7 行经济直觉 + 3 行 T6 桥接），
使 T5 后 prose 从 v6 的 ~15 行增至 ~25 行。

### 11.4 v7 float 说明符

- Table 5 (`table_mc_asym.tex`)：恢复 `[htbp]`（v6 也是 `[htbp]`）
- Table 6 (`table_mc_studentt.tex`)：恢复 `[htbp]`（v6 试过 `[t]`）
- 无 `\clearpage` / `\FloatBarrier`

**关键洞察**：让 LaTeX float queue 自主判断，纯靠 prose 长度实现分页。
T5 float 到 p25 顶后，p25 剩余空间约 20-25 行；T6 intro (5 行) +
T6 discussion (5 行) + §4 summary (5 行) 合计 ~15 行填入 p25 底部；
Table 6 因 p25 剩余空间不足自然浮到 p26 顶。

### 11.5 v7 物理布局验证

`pdftotext -layout` 提取 p24-26 版面：

| Page | 内容 |
|---|---|
| p24 | Figure 3 + T5 intro (~5 行) + **T5 discussion 段（含新经济直觉 prose，~15 行）** |
| **p25** | **Table 5 (完整) + T6 intro (5 行) + T6 discussion (5 行) + §4 summary (5 行)** —— 页面充分利用，无大块空白 ✅ |
| p26 | Table 6 (完整) + §5 章节起始 |

### 11.6 v7 编译结果

| 指标 | v6 | v7 |
|---|---|---|
| MAIN 页数 | 42 pp | **41 pp**（−1 pp 因 `\clearpage` 移除节省页边） |
| OS 页数 | 21 pp | 21 pp（不变） |
| MAIN undefined refs / cites | 0 / 0 | 0 / 0 |
| Orphan labels | 0 | 0 |
| Forward figures | 0 | 0 |
| Table-figure adjacency | 0 | 0 |
| Table 5 独占页 | ✗（v6 独占 p25 + 空白）| **✅ p25 = Table 5 + ~15 行 discussion prose** |
| Table 5-6 分页 | ✓ | ✓ |

**副产品**：论文实证深度增加。新加入的 leverage 经济直觉段
（"The economic intuition is that the leverage effect operates on
the sign-conditional conditional-variance recursion..."）本身是
学术上的实质补强，回应 referee 可能对"leverage 为何对频域诊断
first-order neutral" 的追问。

### 11.7 v7 最终结论

从 v6"两表分页但 T5 独占页"升级为"两表分页且 T5 自然嵌入
学术流"。学术阅读体验：
- p25 顶：读 Table 5
- p25 中：读 T5 后经济含义讨论 (T6 intro 段作过渡)
- p25 底：读 T6 discussion + §4 收官段
- p26 顶：换页读 Table 6

三处表-图组合（§5.2/§5.4/§6.1）+ 一处相邻两表（T5-T6）全部
达到 Econometrica 编辑室质量标线；主论文 41 pp / OS 21 pp 均在
hard cap 内。

**投稿 clear（v7 T5 自然嵌入 + prose 扩充后）。**
