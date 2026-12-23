# NightVision-X

[打开在线演示](https://hyatzy.github.io/nightvision-x-browser/)

NightVision-X 在浏览器中运行 Multinex、LAM 融合和 YOLO26n。首次使用会加载本站的 ONNX 模型和 WebAssembly 运行时。用户选择的图片和视频仅在本机处理。

- **图像增强**　拖动分隔线查看原图和 LAM 结果。调整阈值或平滑半径，观察亮度分布变化。点击下载保存推理尺寸的 PNG。图片长边最多 768 像素，宽高对齐到偶数。
- **目标检测**　在同一置信度阈值下比较原图、Multinex 和 LAM。点击画面可放大。检测框数量不能单独衡量准确率。
- **实验分析**　切换归档版本查看离线实验的指标和图表，默认显示 win_v1。mac_v0 仅有指标数据。可导出当前版本的 JSON。
- **视频处理**　按每秒 25 帧采样前 12 秒，单幅长边最多 640 像素。浏览器通过 MediaRecorder 录制无声 WebM，时长受本机处理速度影响。

示例图片来自 ExDark 数据集，街景为 2015_03079，夜间树景为 2015_00579。模型、实验记录和运行时随站点提供。界面以原生 HTML、CSS、JavaScript 和 SVG 实现，支持系统减少动态效果设置。

在站点根目录执行 `python3 -m http.server 8732 --bind 127.0.0.1`，再访问 `http://127.0.0.1:8732/` 即可本地运行。
