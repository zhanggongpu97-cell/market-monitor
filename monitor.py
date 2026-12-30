#!/usr/bin/env python3
"""每日因子监测：趋势 / 波动与广度 / 均值回归（水位偏离）。
数据：成分与市值排名 = TradingView scanner；日线 = Yahoo Finance chart API（未复权收盘，盘中未收完的 K 线剔除）。
用法：python3 monitor.py <输出目录>   → instruments.json / breadth.json / breadth_hist.json / kline_<市场>.json
"""
import json, os, sys, time, datetime as dt, urllib.request, urllib.parse
import numpy as np, pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0"}
NOW = time.time()

INDICES = [("美股", "^GSPC", "标普500", "SP:SPX"), ("美股", "^NDX", "纳指100", "NASDAQ:NDX"), ("美股", "^DJI", "道琼斯", "DJ:DJI"), ("美股", "^RUT", "罗素2000", "TVC:RUT"), ("美股", "^SOX", "费城半导体", "NASDAQ:SOX"),
           ("港股", "^HSI", "恒生指数", "HSI:HSI"), ("港股", "^HSCE", "国企指数", "HSI:HSCEI"), ("港股", "3033.HK", "恒生科技（3033 ETF）", "HKEX:3033"),
           ("日本", "^N225", "日经225", "TVC:NI225"), ("日本", "1306.T", "TOPIX（1306 ETF）", "TSE:1306"), ("台湾", "^TWII", "台湾加权", "TWSE:TAIEX"),
           ("韩国", "^KS11", "KOSPI", "KRX:KOSPI"), ("韩国", "^KQ11", "KOSDAQ", "KRX:KOSDAQ")]
IV = {"^GSPC": "^VIX", "^NDX": "^VXN"}
UNIVERSES = [("美股", "america", 101, "ndx"), ("港股", "hongkong", 50, "cap"), ("日本", "japan", 30, "cap"), ("台湾", "taiwan", 30, "cap"), ("韩国", "korea", 30, "cap")]
UNI_NAME = {"美股": "纳指100成分", "港股": "港股市值前50", "日本": "日股市值前30", "台湾": "台股市值前30", "韩国": "韩股市值前30"}


def http(url, data=None, hdr=None, tries=4):
    h = dict(UA); h.update(hdr or {})
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=40).read()
        except Exception as e:
            err = e; time.sleep(2 + 4 * k)
    raise err


def scan(mkt, body):
    return json.loads(http("https://scanner.tradingview.com/%s/scan" % mkt, json.dumps(body).encode(), {"Content-Type": "application/json"}))["data"]


def universe(mkt_cn, mkt, n, mode):
    cols = ["name", "description", "market_cap_basic", "exchange", "sector"]
    srt = {"sortBy": "market_cap_basic", "sortOrder": "desc"}
    if mode == "ndx":
        d = scan(mkt, {"symbols": {"query": {"types": []}, "tickers": [], "groups": [{"type": "index", "values": ["NASDAQ:NDX"]}]}, "columns": cols, "sort": srt, "range": [0, 150]})
    else:
        flt = [{"left": "type", "operation": "equal", "right": "stock"}, {"left": "subtype", "operation": "in_range", "right": ["common", "foreign-issuer"]}]
        if mkt != "hongkong": flt.append({"left": "is_primary", "operation": "equal", "right": True})
        d = scan(mkt, {"filter": flt, "markets": [mkt], "columns": cols, "sort": srt, "range": [0, n * 3]})
    out = []; seen = set()
    for x in d:
        tk, desc, cap, ex, sec = x["d"]
        if mkt == "hongkong":
            if len(tk) == 5 and tk[0] == "8": continue            # 人民币柜台
            ysym = tk.zfill(4) + ".HK"
        elif mkt == "japan": ysym = tk + ".T"
        elif mkt == "taiwan": ysym = tk + (".TWO" if ex == "TPEX" else ".TW")
        elif mkt == "korea": ysym = tk + ".KS"
        else: ysym = tk.replace(".", "-")
        if desc in seen and mode != "ndx": continue
        seen.add(desc)
        out.append(dict(mkt=mkt_cn, sym=ysym, tk=tk, name=desc, mcap=cap, sector=sec, tv=x["s"]))
        if len(out) >= n: break
    for i, o in enumerate(out): o["rank"] = i + 1
    return out


def chart(sym, rng):
    raw = http("https://query1.finance.yahoo.com/v8/finance/chart/%s?range=%s&interval=1d" % (urllib.parse.quote(sym), rng))
    j = json.loads(raw)["chart"]["result"][0]
    q = j["indicators"]["quote"][0]; m = j["meta"]
    idx = pd.to_datetime(np.array(j["timestamp"]) + m.get("gmtoffset", 0), unit="s").normalize()
    df = pd.DataFrame({"c": q["close"], "h": q["high"], "l": q["low"], "o": q["open"]}, index=idx)
    reg = (m.get("currentTradingPeriod") or {}).get("regular") or {}
    live = bool(reg) and reg.get("start", 0) <= NOW < reg.get("end", 0)
    if live and j["timestamp"][-1] >= reg["start"]:
        df = df.iloc[:-1]                                          # 当日未收盘
    elif not live and len(df) and pd.isna(df.c.iloc[-1]) and m.get("regularMarketPrice") and m.get("regularMarketTime", 0) >= j["timestamp"][-1]:
        df.iloc[-1, 0] = m["regularMarketPrice"]                   # 已收盘但日线尚未落库：用收盘报价补
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["c"])
    return df


def rsi(c, n=14):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def feats(c):
    f = pd.DataFrame({"c": c})
    f["ma20"], f["ma60"], f["ma200"] = c.rolling(20).mean(), c.rolling(60).mean(), c.rolling(200).mean()
    # 趋势 = Trend on candles 的 K 线颜色（反推规则，日线）：绿=上涨，灰=盘整，黑=下跌
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    dif = ema(c, 12) - ema(c, 26); dea = ema(dif, 9); e20 = ema(c, 20); e60 = ema(c, 60)
    r20 = (f.ma20 > f.ma20.shift(1)) & (e20 > e20.shift(1)); f20 = (f.ma20 < f.ma20.shift(1)) & (e20 < e20.shift(1))
    r60 = (f.ma60 > f.ma60.shift(1)) & (e60 > e60.shift(1)); f60 = (f.ma60 < f.ma60.shift(1)) & (e60 < e60.shift(1))
    pull = (dif > 0) & (dif < dea); bounce = (dif <= 0) & (dif > dea)        # 零轴上死叉 / 零轴下金叉
    above = np.where(pull & f20, "下跌", np.where(pull & f60, "盘整", "上涨"))
    below = np.where(bounce & r20, "上涨", np.where(bounce & r60, "盘整", "下跌"))
    f["trend"] = np.where(dif > 0, above, below); f.loc[f.ma60.isna(), "trend"] = ""
    f["rv20"] = np.log(c).diff().rolling(20).std(ddof=1) * np.sqrt(252)
    f["rv_pct"] = f.rv20.rolling(252, min_periods=120).rank(pct=True)
    f["dd"] = c / c.rolling(252, min_periods=60).max() - 1
    f["dev200"] = c / f.ma200 - 1
    f["rsi"] = rsi(c)
    f["z20"] = (c - f.ma20) / c.rolling(20).std(ddof=1)
    f["hi20"] = c >= c.rolling(20).max(); f["lo20"] = c <= c.rolling(20).min()
    f["hi252"] = c >= c.rolling(252, min_periods=200).max(); f["lo252"] = c <= c.rolling(252, min_periods=200).min()
    return f


def level(r, z):
    if np.isnan(r): return ""
    if r >= 70 or z >= 2: return "超买"
    if r <= 30 or z <= -2: return "超卖"
    return "偏高" if r >= 60 else "偏低" if r <= 40 else "中性"


def volreg(p):
    return "" if p is None or np.isnan(p) else "低" if p < 0.30 else "高" if p > 0.70 else "中"


def r4(x, n=4):
    return None if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))) else round(float(x), n)


def row(meta, f, grp):
    t = f.iloc[-1]; p = f.iloc[-2]; c = f.c
    run = int((f.trend[::-1] != t.trend).values.argmax()) or len(f)
    d = dict(mkt=meta["mkt"], grp=grp, sym=meta["sym"], name=meta["name"], rank=meta.get("rank"), date=str(f.index[-1].date()),
             close=r4(t.c, 3), d1=r4(c.iloc[-1] / c.iloc[-2] - 1), d5=r4(c.iloc[-1] / c.iloc[-6] - 1), d20=r4(c.iloc[-1] / c.iloc[-21] - 1),
             trend=t.trend, trend_days=run, prev_trend=p.trend, ma200="上方" if t.c > t.ma200 else "下方" if t.c <= t.ma200 else "",
             rv20=r4(t.rv20), rv_pct=r4(t.rv_pct, 3), vol=volreg(t.rv_pct), prev_vol=volreg(p.rv_pct),
             dd=r4(t.dd), dev200=r4(t.dev200), rsi=r4(t.rsi, 1), z20=r4(t.z20, 2), level=level(t.rsi, t.z20), prev_level=level(p.rsi, p.z20),
             hi252=bool(t.hi252), lo252=bool(t.lo252), mcap=r4(meta.get("mcap"), 0), sector=meta.get("sector"), tv=meta.get("tv"))
    return d


KBARS = 1260                                   # 日 K 图：近 5 年
TC = {"上涨": "G", "盘整": "Y", "下跌": "B"}
KFILE = {"美股": "us", "港股": "hk", "日本": "jp", "台湾": "tw", "韩国": "kr"}


def kpack(sym, df, f):
    """紧凑编码：每根 = 距上一根的天数, 收盘差, 开−收, 高−max(开,收), min(开,收)−低 [+趋势字母，变化时才写]；价格 ×10^s 取整。"""
    d = df.tail(KBARS); tr = f.trend.reindex(d.index); c0 = float(d.c.iloc[-1])
    s = 3 if c0 < 10 else int(min(2, max(0, 5 - np.floor(np.log10(c0)))))
    q = lambda v: int(round(float(v) * 10 ** s))
    out = []; pc = 0; pt = None; pd_ = d.index[0]
    for ts, r in d.iterrows():
        c = q(r.c); o = c if pd.isna(r.o) else q(r.o)
        h = max(c, o) if pd.isna(r.h) else max(q(r.h), c, o); l = min(c, o) if pd.isna(r.l) else min(q(r.l), c, o)
        t = TC.get(tr[ts], "N")
        out.append("%d,%d,%d,%d,%d%s" % ((ts - pd_).days, c - pc, o - c, h - max(o, c), min(o, c) - l, t if t != pt else ""))
        pc = c; pt = t; pd_ = ts
    return dict(sym=sym, s=s, d0=str(d.index[0].date()), k=";".join(out))


rows = []; closes = {}; fails = []; krows = []
# ---- 指数（10 年，用于 5 年分位与 CAGR）
for mkt, sym, name, tv in INDICES:
    try:
        df = chart(sym, "10y"); f = feats(df.c); d = row(dict(mkt=mkt, sym=sym, name=name, tv=tv), f, "指数")
        krows.append(("idx", kpack(sym, df, f)))
        dv = f.dev200.dropna().iloc[-1260:]; d["dev200_pct5y"] = r4((dv <= dv.iloc[-1]).mean(), 3)
        c = df.c; past = c[c.index <= c.index[-1] - pd.Timedelta(days=int(5 * 365.25))]
        d["cagr5"] = r4((c.iloc[-1] / past.iloc[-1]) ** 0.2 - 1) if len(past) else None
        d["escape"] = bool(c.iloc[-1] >= f.ma200.iloc[-1] * 1.19)
        if sym in IV:
            try: d["iv"] = r4(chart(IV[sym], "1mo").c.iloc[-1], 2)
            except Exception: d["iv"] = None
        rows.append(d)
    except Exception as e:
        fails.append((sym, str(e)[:80]))
    time.sleep(0.25)
# ---- 个股（2 年）
brows = []; bhist = []
for mkt_cn, mkt, n, mode in UNIVERSES:
    uni = universe(mkt_cn, mkt, n, mode); F = {}
    for u in uni:
        try:
            try: df = chart(u["sym"], "5y")
            except Exception:
                if mkt != "korea": raise
                u["sym"] = u["tk"] + ".KQ"; df = chart(u["sym"], "5y")
            if len(df) < 30: raise ValueError("history too short")
            f = feats(df.c); F[u["sym"]] = f; rows.append(row(u, f, "个股")); krows.append((KFILE[mkt_cn], kpack(u["sym"], df, f)))
        except Exception as e:
            fails.append((u["sym"], str(e)[:80]))
        time.sleep(0.25)
    # 广度：以该市场最新交易日为准，对齐到市场日历
    cal = sorted(set().union(*[set(f.index) for f in F.values()]))[-380:]
    def panel(col):
        return pd.DataFrame({s: f[col] for s, f in F.items()}).reindex(cal).ffill(limit=3)
    C, M20, M60, M200, TR = panel("c"), panel("ma20"), panel("ma60"), panel("ma200"), panel("trend")
    H20, L20, H252, L252 = panel("hi20"), panel("lo20"), panel("hi252"), panel("lo252")
    def share(a, b): return (a > b).sum(axis=1) / (a.notna() & b.notna()).sum(axis=1)
    B = pd.DataFrame({"p20": share(C, M20), "p60": share(C, M60), "p200": share(C, M200),
                      "up": (TR == "上涨").sum(axis=1) / (TR.isin(["上涨", "下跌", "盘整"])).sum(axis=1),
                      "dn": (TR == "下跌").sum(axis=1) / (TR.isin(["上涨", "下跌", "盘整"])).sum(axis=1),
                      "nh20": (H20 == True).sum(axis=1), "nl20": (L20 == True).sum(axis=1), "nh252": (H252 == True).sum(axis=1), "nl252": (L252 == True).sum(axis=1),
                      "adv": (C.pct_change() > 0).sum(axis=1) / C.pct_change().notna().sum(axis=1)})
    t = B.iloc[-1]; w = B.iloc[-6]; m = B.iloc[-21]
    brows.append(dict(mkt=mkt_cn, uni=UNI_NAME[mkt_cn], n=len(F), date=str(B.index[-1].date()),
                      p20=r4(t.p20, 3), p60=r4(t.p60, 3), p200=r4(t.p200, 3), up=r4(t.up, 3), rg=r4(1 - t.up - t.dn, 3), dn=r4(t.dn, 3),
                      nh20=int(t.nh20), nl20=int(t.nl20), nh252=int(t.nh252), nl252=int(t.nl252), adv=r4(t.adv, 3),
                      p60_5d=r4(w.p60, 3), p60_20d=r4(m.p60, 3), p20_5d=r4(w.p20, 3), up_5d=r4(w.up, 3)))
    for dte, b in B.iloc[-120:].iterrows():
        bhist.append(dict(mkt=mkt_cn, date=str(dte.date()), p20=r4(b.p20, 3), p60=r4(b.p60, 3), p200=r4(b.p200, 3)))

if len(rows) < 200 or len(brows) < 5:              # 数据源异常时不覆盖旧文件
    sys.exit("取到的数据太少（%d 行、%d 个市场），已中止，旧文件保持不变" % (len(rows), len(brows)))
# ---- 输出单位：百分数（页面显示值与数据一致，便于核对）
def scale(d, keys, nd):
    for k in keys:
        if d.get(k) is not None: d[k] = round(d[k] * 100, nd) if nd else int(round(d[k] * 100))
for d in rows:
    scale(d, ["d1", "d5", "d20"], 2); scale(d, ["rv20", "dd", "dev200", "cagr5"], 1); scale(d, ["rv_pct", "dev200_pct5y"], 0)
    if d.get("rsi") is not None: d["rsi"] = int(round(d["rsi"]))
    if d.get("z20") is not None: d["z20"] = round(d["z20"], 1)
    if d.get("close") is not None: d["close"] = round(d["close"], 2)
for d in brows:
    scale(d, ["p20", "p60", "p200", "up", "dn", "adv", "p60_5d", "p60_20d", "p20_5d", "up_5d"], 0); d["rg"] = 100 - d["up"] - d["dn"]
for d in bhist: scale(d, ["p20", "p60", "p200"], 1)

code = open(os.path.abspath(__file__), encoding="utf-8").read()
stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
meta = [{"label": "monitor.py", "value": code, "type": "code", "lang": "python"},
        {"label": "数据来源", "value": "Yahoo Finance 日线（未复权收盘）；成分与市值排名来自 TradingView scanner"},
        {"label": "生成时间 (UTC)", "value": stamp}, {"label": "未取到数据的代码", "value": ", ".join(s for s, _ in fails) or "无"}]
small = [{"label": "计算脚本", "value": "见「全部标的」数据源里的 monitor.py"}, {"label": "生成时间 (UTC)", "value": stamp}]
json.dump({"rows": rows, "meta": meta}, open(os.path.join(OUT, "instruments.json"), "w"), ensure_ascii=False)
json.dump({"rows": brows, "meta": small}, open(os.path.join(OUT, "breadth.json"), "w"), ensure_ascii=False)
json.dump({"rows": bhist, "meta": small}, open(os.path.join(OUT, "breadth_hist.json"), "w"), ensure_ascii=False)
for key in ["idx"] + list(KFILE.values()):
    json.dump({"rows": [r for k, r in krows if k == key], "meta": small}, open(os.path.join(OUT, "kline_%s.json" % key), "w"), ensure_ascii=False)
print("rows", len(rows), "breadth", len(brows), "hist", len(bhist), "fails", fails)
