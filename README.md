# 舞迹 DanceTrace

练舞视频对照与复盘课程项目。本仓库仅含代码，不包含私人舞蹈视频、练习记录、分享密钥或模型权重。

## 本地运行

建议使用 Python 3.12。两位协作者各自克隆仓库并安装依赖：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python setup_model.py
python start.py
```

浏览器打开 http://127.0.0.1:8770/ 。首次使用分别选择自己的导师视频和练习视频，选人并确认对应起点后分析。每次分析最多30秒，视频不超过100MB、3分钟。启动失败时运行 `python server.py` 查看原因。

`setup_model.py` 从 Google 官方存储下载 MediaPipe Full Pose 模型，需联网。模型权重不提交到 GitHub。

## 文件位置

- `site/index.html`：页面结构
- `site/style.css`：页面样式
- `site/app.js`：播放器、分析请求、人工复盘与浏览器记录
- `server.py`：上传、人物检测、姿态比较与视频导出
- `work/wuji-runtime/`：各自电脑上的运行数据，Git 忽略此目录

## 两人协作

1. 开始修改前先同步最新主分支。
2. 每个功能新建分支，例如 `codex/improve-player`。
3. 修改后提交并推送自己的分支，创建 Pull Request。
4. 另一位检查后合并，避免两人直接覆盖主分支。

代码同步不会自动更新正在运行的网站。更新本地代码后，后端改动需要重启服务，前端改动需要刷新页面。不要提交视频、密钥或个人练习记录。

## 已有功能和限制

个人对照支持音轨候选对齐、逐部位姿态比较、人物局部重检、差异截图和人工复核。本地记录保存在各自浏览器，尚无账号和云同步。报告通过浏览器打印另存为 PDF。齐舞分析为实验功能。

当前使用 MediaPipe 和计算规则，未接入外部大语言模型。候选差异可能来自视角、跟踪或对齐误差，不能当作专业评分。私人仓库的协作权限只允许修改代码，不等于网站的在线管理权限。
