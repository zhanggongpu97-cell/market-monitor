# 三因子市场监测

静态网站：`index.html` + `d3.min.js` + 9 个数据文件（`*.json`）。

更新数据：`python3 monitor.py .`（需要 Python 3、numpy、pandas），会重写本目录下的数据文件。
数据来源：Yahoo Finance 日线；成分与市值排名来自 TradingView。
