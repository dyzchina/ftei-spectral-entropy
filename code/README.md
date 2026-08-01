# FTEI × Econometrica — Data Pipeline

## 一句话
从 Yahoo Finance + FRED 下载 FTEI 论文所需的**全部数据**（3 大美股指数 + VIX + 利率/宏观 + 跨资产 + 跨国指数），保存到 `../data/raw/`。

## 快速开始

```bash
# 1. 进入 scripts 目录
cd submission/scripts

# 2. 装依赖（推荐用 workspace 里现成的 venv_gpt_acad，否则新建）
pip install -r requirements.txt

# 3. 确认 .env 存在且 FRED_API_KEY 已填
cat .env

# 4. 全部下载（约 30-60 秒，取决于网速）
python download_data.py

# 或者只下 Phase 3 用到的核心数据（三大指数 + VIX）
python download_data.py --group core
```

## 数据结构

```
submission/
└── data/
    ├── raw/                 ← 下载的原始 CSV
    │   ├── GSPC.csv         S&P 500 OHLCV
    │   ├── IXIC.csv         NASDAQ Composite
    │   ├── DJI.csv          Dow Jones
    │   ├── VIXCLS.csv       VIX (FRED)
    │   ├── DGS10.csv        10Y Treasury (FRED)
    │   ├── ...
    │   └── MANIFEST.json    元数据 + 校验和
    └── processed/           ← 派生变量（后续 Phase 生成）
        ├── returns.parquet
        ├── ftei_rolling.parquet
        └── ...
```

## 命令行参数

| 参数 | 说明 | 默认 |
|---|---|---|
| `--start` | 起始日期 | `2000-01-01` |
| `--end` | 结束日期 | `2024-12-31` |
| `--group` | `all` / `core` / `core_equity` / `cross_asset` / `cross_country` / `fred` | `all` |

## 已包含数据（29 个数据集）

**Yahoo Finance（13）**：
- `core_equity` (3)：S&P 500, NASDAQ, Dow Jones
- `cross_asset` (4)：Gold, WTI Oil, USD Index, TLT
- `cross_country` (6)：DAX, FTSE, CAC, Nikkei, HSI, SSE

**FRED（9）**：
- Sentiment：VIXCLS
- Rates：DGS10, DGS2, T10Y2Y
- Credit：BAA, AAA
- Policy：DFF
- Macro：CPIAUCSL, UNRATE

## 关于 API Key

FRED API key 在 `.env` 文件里（**不会被 git 追踪**，见 `.gitignore`）。
如果换机器/换人，只需 copy `.env.example` → `.env`，填入自己的 key（从 [FRED API 申请](https://fred.stlouisfed.org/docs/api/api_key.html)）。

## 下一步

1. 跑一遍 `download_data.py` 验证一切通
2. 让 Cline 或后续 Python 脚本读取 `data/raw/` 派生 `data/processed/`
3. 更新 `ftei_main.py`：把 `load_returns()` 改成读 `data/raw/GSPC.csv` 等真实数据

---
*生成时间：2026-07-19 · CherryClaw*
