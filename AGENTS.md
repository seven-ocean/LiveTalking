# AGENTS.md — zl-talking（Python WebRTC 服务端）

分支：`feature/aihumanV2-MetaXC500`。**客户特供版，不轻易切换分支**；操作前 `git branch --show-current`，不是预期分支立即停止并询问用户。核心：aiortc / HumanPlayer / SDP / WS 降级。

## 通用交付约束（客户离线版）

- 客户线上只通过 release 包更新，不直接改线上文件。
- 增量包：release id `YYYY.MM.DD-NN` + git tag `patch/<id>` + `releases/patch-<id>/`（`patch-<id>.tar.gz`、MANIFEST、CHANGELOG、sha256）。
- 全量包：`releases/full-<version>-<id>/`，固定三件 `full-<version>-<id>-part1-app/part2-models/part3-avatars.tar.gz`，tag `full/<version>-<id>`。
- 交付包只放在 `releases/patch-<id>/` 或 `releases/full-<version>-<id>/`，不要放 `/data/shuziren/zl` 根目录；根目录只保留源码、安装树和工具。
- 全量包由 `aihuman_offline_real` 生成，固定三件：`part1-app`（源码+离线依赖+中间件+运行环境）、`part2-models`、`part3-avatars`；不要拆成更多分卷。
- 全量包 `part3-avatars` 只保留生产在用形象；测试/重复形象（如 `wav2lip256_avatar10_test`、`musetalk_avater_test_5`）不打包。
- 交付包必须含 `apply.sh`/`verify.sh`/`rollback.sh`/`README.txt`/`SHA256SUMS`/`source-patches/`；前端改动含 `web-dist/`。
- 禁止生产密码/密钥入库/入包；禁止提交 `.ipynb_checkpoints/`、`dist/`、`node_modules/`、`runtime/data/`、`logs/`。
- 离线：不用公网 STUN/CDN/在线依赖；依赖来自本地 wheels/仓库。
- 先对比真实生产 `runtime/conf`，不按默认模板猜拓扑；`web-dist` 删旧再整体替换，`index.html` no-store。
- 必须备份、可回滚、验证：构建/语法、单测、sha256、mock 安装根、`nginx -t`、端口/健康检查。
- 分支纪律：当前 `zl-*` 分支是客户特供版，不轻易切换/新建/合并；改动前 `git branch --show-current`；不一致立即停止并询问用户。
- 端口基线：客户生产默认 nginx 51000 直连（无 mux）；51001/TCP 桌面网关；51002/51003 语音；51004/51014 zl-talking；51011 zl-ai；WebRTC 媒体 32768–60999/UDP。仅单端口受限现场才用 mux 51000→nginx 51090，必须现场确认。
- 已知坑：客户生产 nginx 应在 51000；若现场是 mux 51000→51090，先确认它确实只放通单端口；51001 可能缺 `/prod-api`；111=zl-ai 51011 不在；turn/udpmux 只在单端口模式需要；Electron 25 需全量 SDP sanitize；待机只在 live 异常时出现且保留唤醒词。

## 客户实装安全（强制，release 必读）

> 本目录的改动最终会进入 `releases/` 并装到客户生产机。客户生产默认是 **nginx 直接监听 51000、WebRTC 直连**；本机测试环境的 `port_mux 51000 → nginx 51090` 只是可选/单端口拓扑，不能当成客户基线。

- **先检测端口拓扑，再动手**：
  - 客户直连模式：nginx `listen 51000`，不启动 mux；51001/TCP 桌面网关，51002/51003 语音，51004/51014 zl-talking，51011 zl-ai；WebRTC 媒体走 host/UDP，放通 32768–60999/UDP。
  - 单端口模式：仅当现场明确只放通一个端口/需要 TURN/TCP 时启用；mux 占 51000，nginx 用 `WEB_INNER_PORT`（默认 51090），TURN 复用 51000/TCP、51000/UDP。
  - 发布脚本先读现场 `runtime/conf/nginx.conf` 的 `listen` 和 `runtime/conf/aihuman.env`，按现场模式验证；不得因为包里带 51090 就改现场，不得默认 `start mux`。
  - nginx listen 51000 且 mux 在跑，或 nginx listen 51090 但 mux 没跑，直接报错停止，不自动改现场拓扑。
- **nginx 启动门禁**：`nginx -t -p <root> -c <root>/runtime/conf/nginx.conf` 必须通过；用 `nginx -T` 校验实际生效的 `listen`；确保 `<root>/logs/nginx` 存在；`error_log` 必须绝对路径；失败立即回滚并非零退出。
- **配置只合并不覆盖**：不得整包覆盖客户 `runtime/conf/*`；只补缺失键，保留 `transport=webrtc`、REF/ICE、端口和现场调优；改前备份，`aihuman.env` 权限 600。
- **环境隔离**：客户脚本只依赖 bash/coreutils/tar/gzip 和包内二进制；不假设 `/data/shuziren/zl/zl-*`、`/root`、`.toolchain`、Maven 路径存在；不继承开发机的 `CUDA_VISIBLE_DEVICES`、代理、`TMPDIR` 等变量；不在客户机执行构建、`pip install`、`apt`。
- **发布门禁**：`sha256sum -c`、`nginx -t`、端口/HTTP/健康检查、日志 `Traceback/ImportError/ModuleNotFoundError` 扫描全部通过才允许成功；任一失败自动回滚并非零退出。
- **回滚完整性**：安装前备份代码、web-dist、jar、conf、DB、形象；回滚脚本可单独执行；备份缺项明确报错，不得“恢复一半还返回 0”。
- **媒体拓扑**：客户按 WebRTC 直连验证，host/UDP 优先，TURN 只作兜底；不得把本测试环境的 51000 转发链路写死进发布逻辑。


## 启动与端口

- `tcp_proxy.py`：51004（对外代理，nginx `/zltalk-ws/` 指向这里）
- `app.py --listenport`：51014（内部 backend，`TALK_PORT+10`）
- 媒体：aiortc 随机 UDP 端口（默认 `32768–60999`）
- 本地 TURN：3478（仅单端口模式由 port_mux/udp_mux 在 51000 上分流）

## 客户实装约束

- 客户生产默认 nginx 51000 直连，WebRTC 走 host/UDP；`port_mux/udp_mux` 只在单端口模式启用，不能作为客户默认启动项。
- 发布包不得修改客户 venv/site-packages（随包 wheel 除外）；不改现场 `runtime/conf`，只补缺失键。
- 交付前清 `__pycache__`，`py_compile`、SDP 单测、日志扫描纳入 verify。

## 验证

```bash
cd zl-talking
python3 -m py_compile server/sdp_sanitize.py server/rtc_manager.py
python3 tests/test_sdp_sanitize.py
```

## 形象创建（avatar-studio）

- **网关不能整包读 avatar 上传**：`gpu_lb.dispatch` 只对会话级 POST（`/human`、`/humanaudio`、
  `/set_audiotype`、`/record`、`/interrupt_talk`、`/is_speaking`、`/stop_session`）读 body 嗅探
  sessionid；`/api/avatar/*` 必须跳过。大 body（>32MB 或未知长度）走
  `_forward_stream_upload` 流式转发，不能 `request.read()` 进内存。
- 上传上限：前后端/网关/nginx 统一 16GB；前端不再用 200MB/5GB 之类的硬限制。
- 源视频归一化：`server/video_preprocess.py` 用 PyAV 探测、runtime ffmpeg 转码；
  默认长边 1920 / 25fps，`work_resolution=source` 才保留 4K（仍统一 25fps）。
  运行时按 25fps 播放，源视频 30/60fps 必须先归一化，否则动作变慢/时长不一致。
- 参数：Wav2Lip `img_size` 固定 256；`wav2lip_96` 固定 96；`wav2lip_384` 固定 384；MuseTalk 内部固定 resize 256。
  自动参数（`auto_params=true`）按工作分辨率算 `face_det_batch_size`/`pads`/`extra_margin`；
  动作帧必须与基座同尺寸（`avatar.json` 的 `work_width/work_height`）。
- `wav2lip_384`（4K/近景）：独立模型类型，`img_size=384`，权重
  `models/wav2lip/wav2lip384.pth`（507 key，SAM + conv_384，即 hyfevian/wav2lip384 官方权重），模块
  `avatars/wav2lip_384_avatar.py`；贴回走 `avatars/face_mask.py`。
  **2026-12-07 起 384 默认走官方快速路径 `MaskBlender.blend_384`**：dlib/mask 在 **384×384 预测脸**
  上做（不是 4K bbox），脸轮廓 + 脖子扩展 + 眼/鼻孔 + 底角窗口都在 384 上算，`GaussianBlur(31,15)`、
  mask resize 到 bbox、逐通道 mean/std 后 `cv2.blendLinear`；`_lip_match`/`_add_detail` 默认关闭。
  目标 `paste ≤30ms`、`fps≥24`；4K 实测 `pblend≈25ms`、`paste≈30ms`。旧的 4K bbox 复杂掩码
  55~64ms/帧会丢帧冻结，只保留给 256/96 或 A/B。
  384 形象必须有 **`coords_384.pkl`（和 `face_imgs_384` 同一套裁剪）**；缺失时 `load_avatar`
  会回退 `coords.pkl`（256 坐标），导致人脸/贴回错位。2026-12-07 起 1080p 与 4K 都改成
  **padded 裁剪**：`face_imgs_384` 与 `coords_384.pkl` 用同一套 padded 坐标重裁；最终现场值
  4K 保留下巴 **8px**、1080p **1px**（见下文「4K/1080p 人脸」）。tight 人脸 + padded 坐标
  混用会把人脸拉伸，现场表现为“面部变形”。
  4K 旧 tight 备份在 `face_imgs_384.bak-tight-20261207-182246` / `coords_384.pkl.bak-tight-20261207-182246`，
  只能成对使用。`face_mask` 的 dlib 在 `LipReal384.__init__` 预热，避免第一句话第一帧 500~700ms 尖峰。
  **形象级 mask/mel（2026-12-07 现场调参）**：`avatar.json` 的
  `effective_params.wav2lip_mask` 控制贴回：`official` = 官方 FaceStabilizer 脸轮廓（不加脖子/眼鼻/
  底角窗口，4K 上会面部变形，已弃用）；`fast`/缺省 = 带脖子/眼鼻/底角窗口（1080p/4K 当前都用 fast）。
  `effective_params.wav2lip384_mel_scale` 按形象调张嘴幅度：**2026-12-07 22:19 现场试参：
  1080p 与 4K 都设为 1.0**（写在各自 `avatar.json`，不是仅 launch）。
  人脸 padding：**4K = 8px，1080p = 1px**（都从 tight coords 向下扩，成对重裁
  `face_imgs_384`/`coords_384`；不是 18/36px）。1.0 是现场试嘴幅度的值，若嘴太大再按端微调。
  2026-12-07 17:42 之前 1080p 用的是 **`wav2lip` 256**（备份 `avatar.json.bak-384-20261207-174245`），
  现场认为那一版嘴幅度合适；384 官方权重按 mel×1.25 训练，嘴幅度天生更大，只能靠 mel scale 往回收。
  **形象级调参锁定（2026-12-08）**：`effective_params.tuned` 列出已人工确认的键
  （`pads`/`extra_margin`/`wav2lip384_mel_scale`），`coords_pad` 记录 `coords.pkl` 烘焙时的
  底部 pad（老形象 4K=36、1080p=18）。`resolve_avatar_params()` 在 `auto_params=true` 时
  只对未 tuned 的键自动计算；`build_avatar_meta` 合并旧 `effective_params`，编辑动作/重建
  不会丢掉现场值。按形象调参统一用：
  `python scripts/set_avatar_params.py --avatar <id> --mark-tuned` /
  `--mel-scale 1.0` / `--pads 0,8,0,0 --recrop-384`。
  改 pads 必须加 `--recrop-384`（成对重裁 `face_imgs_384` + `coords_384.pkl`），只改 JSON 不生效。
  **4K 输出与码率（2026-12-07 现场定标）**：`effective_params.webrtc_scale=1.0` 保留原生
  2160×3840；码率 `webrtc_4k_bitrate=37000`/`webrtc_4k_min_bitrate=18000`。
  **编码器没有被替换**：WebRTC/WS 日志仍是 `h264_mxenc`（沐曦 VPU），`preset/threads`
  只是通用参数，mxenc 会忽略 x264 线程设置；没有回退 libx264。
  **37M 码流本身是好的**：用 `ZL_MXENC_DUMP` 把 mxenc 原始 NAL 落盘，`ffmpeg -f h264`
  直接解 **373 帧 / 0 错误**。PS 自带 CLI（aiortc/ffmpeg）在 37M 下会报
  `avcodec_send_packet Invalid data`，这是**测试客户端 RTP/组装路径的限制**，不能据此判定
  桌面 Chromium 硬解失败；12M 下 CLI 正常，只说明 CLI 对高码率更挑。
  4K 固定 SPS 已确认**没有 HRD**（High 5.1、2160×3840、ref=1）；4K vpue 原始流不带 SPS/PPS，
  `rtc_mxenc.py` 已改为**每个 IDR 都补发 SPS/PPS**，晚加入/丢包后 1s 内可恢复。
  `-bufsize` 已恢复 18:17 基线 `max(bitrate//2, 1MB)`（不再封顶 6MB）。桌面端若 37M 仍软解/卡，
  先看 `decoder=` 与 WebRTC/WS 模式；退回 12M/7M 只作为临时兜底。
  **4K/1080p 人脸（2026-12-07 22:19 现场定）**：4K 用 **8px** 下巴、1080p 用 **1px**
  （都从 tight coords 向下扩，成对重裁；不是 18/36px）。4K 首帧 bbox `(746,1261,919,1339)`，
  尺寸 420×515；1080p `(374,626,459,669)`，尺寸 210×252。4K 37M/scale1.0 待机实测
  `fps=24.7`、`vbps≈36.6M`、`vgap=40ms`、`vdrop=0`；贴回 paste 以讲话 `[perf]` 为准。
  备份：`face_imgs_384.18px-*`/`coords_384.pkl.18px-*`，`face_imgs_384_12px`/`_6px`。
  备份：18px 源目录 `face_imgs_384_18px`、`coords_384_18px.pkl`；36px 备份
  `face_imgs_384.36px-*`/`coords_384.pkl.36px-*`；tight 备份 `face_imgs_384.tight-restored-*`。
  如果 18px 仍觉得脸长，先对比待机（无口型）与说话画面，确认是 4K 源/显示比例还是贴回；不要再直接上 36px。
  以下旧描述保留给 256/96 的 `blend` 路径和 A/B：
  旧 4K bbox 路径：dlib 68 点脸轮廓（0..17）+ 下巴以下 neck-lower 扩展 + `GaussianBlur(31,15)` +
  核心区 mean/std 色差 + `cv2.blendLinear`；合成前对 bbox **底部左右外角**（x 外 20%、30px 渐隐）
  加软窗口，避免绿幕底角被模型输出压暗成黑影；
  底部收边放在 `GaussianBlur` **之后**，fade 自适应（`min(13, max(2, h - chin_y))`）避免把贴近底边的下巴压掉；
  同时挖掉双眼/眉毛孔（保留原眼）并把原帧高频纹理回填到脸颊/下颌外侧（避开嘴和下巴），
  解决模型输出无皮肤纹理导致的“脸颊糊/贴图感”（实测脸颊 Laplacian 4–7 → 12–13）。
  唇色匹配 `_lip_match` 只允许在「外唇 48..59 减内唇 60..67（再膨胀）」的 ring 上做
  mean/std（std 比夹 0.9~1.15、色偏夹 ±15、strength 默认 0.5，只在外唇内收 3px 羽化）；
  **禁止**用 `pts[48:68]` 整块 fillPoly：外唇+内唇会连成自交多边形，把牙齿/口腔高光算进统计，
  张嘴时 LUT 会把唇色和唇周皮肤一起提亮成白圈（用户反馈的“嘴唇周围白色背景光”）。
  **不要**改成“只取下巴弧 6..11”的脖子多边形——那会改变下巴 ROI 的掩码（实测逐像素差 181–212），
  有下巴变形风险；现在的窗口方案下巴 ROI 差值为 0。
  掩码外保留原帧，解决背景框/头发马赛克/脖子硬接；**不能只用嘴部掩码或与 diff 相交**，
  否则下巴不跟随（实测只剩硬贴的 83%）。需要 dlib：`dlib-bin` 装进 venv，
  `models/dlib/shape_predictor_68_face_landmarks.dat`；缺失时自动降级为几何下半脸+脖子掩码。
  默认走 PyTorch（384 ONNX 的 MACAExecutionProvider 加载即多占约 18GB RSS），
  需要 MRT 时显式开 `ZL_WAV2LIP384_ONNX=1`（4K 不建议）。PyTorch 下 batch>1 正常：
  实测 bs1=13.6ms/帧、bs2=9.4、bs4=7.7；默认 `ZL_WAV2LIP384_BATCH=2`（与 0.20s 旧帧阈值匹配，
  bs4 的 160ms 突发会顶到阈值），启动自检失败自动回退 1。ONNX/MRT 的 SAM ReduceMax 在 batch>=2
  会崩，ONNX 用“按样本拆 SAM reduce”的静态 batch 模型（`wav2lip384_bs4.onnx`）。
- 能力中心 Human（capability 4001）新增 384 专属 launch 参数：
  `wav2lip384_batch`（默认 4）、`wav2lip384_use_onnx`（默认 true）、`wav2lip384_onnx_path`、
  `wav2lip384_mel_scale`（默认 1.0；官方 1.25 会放大张口，现场按形象在 0.8~1.3 微调）。
  256 仍用 `batch_size`/`use_onnx`；`img_size` 由模型名固定，不读 capability。
  `app.py` 启动时读 `runtime/conf/zl-talking.launch.json`，env `ZL_WAV2LIP384_*` 作为兜底。
  不拆 capability 记录；只有 384 需要独立计费/智能体时才拆。
- 工作台 `web/avatar-studio.html` 会按工作分辨率给出模型大小建议并可一键采用：
  720p 远景 → `wav2lip_96`（96×96），1080p 中景 → `wav2lip`（256×256），
  4K/近景 → `wav2lip_384`（384×384）。
- `wav2lip_96`（720p/远景）：独立模型类型，`img_size=96`，标准 Wav2Lip GAN 96 权重
  `models/wav2lip/wav2lip96.pth`（352 key），模块 `avatars/wav2lip_96_avatar.py`；
  优先 ONNX `models/onnx/wav2lip/wav2lip96.onnx` + MACAExecutionProvider(MRT)，
  失败回退 PyTorch。适合 720p 全身/远景、小人脸；96 ONNX 在 batch 16 正常，不覆盖/不影响
  现有 `wav2lip`/`wav2lip_384`。
- 内存保护：`server/avatar_frames.py` 的 FrameStore 把 `full_imgs` 落盘为 `full_imgs_rt/*.jpg`，
  运行时按需解码 + 预取（`ZL_AVATAR_FRAME_BUFFER` 默认 60 帧、`ZL_AVATAR_FRAME_WORKERS` 默认 4），
  常驻内存与视频时长无关；4K 单套约 2GB。`ZL_AVATAR_FRAME_STORE=0` 回退旧的整段读入。
  `AVATAR_MAX_BASE_MEMORY_GB`（默认 3）按运行时缓存估算。
  **FrameStore 是滑动方向缓存**：`__getitem__` 在索引跳变时会翻转预取方向并清空 pending。
  渲染循环里**禁止每帧访问 `frame_list_cycle[0]` 之类的固定旧索引**（原 4K 缩放取原始宽度就是这么写的），
  否则方向每帧翻转、预取队列被反复清空，4K 会掉到 12~14fps、`vdrop` 暴涨、声音正常画面卡。
  原始宽度/高度在 `process_frames` 循环外取一次（已在 2026-12-07 修复）。
- 4K 形象：运行时保持 2160×3840；**默认用 384 的 `wav2lip_384`**（`face_imgs_384`），
  贴回走脸轮廓+脖子掩码（`avatars/face_mask.py`），掩码外保留 4K 原帧。
  需要回退 256 时 `scripts/migrate_avatar_runtime.py --faces-256` 显式切回 `wav2lip`。
  1080p/720p 继续 256/96；`ZL_WAV2LIP_MASK=auto|off|all` 控制掩码范围。
- 编码：WS/WebRTC 全分辨率（720p/1080p/4K）走 MetaX C500 VPU `h264_mxenc`
  （`ZL_H264_ENCODER=auto|libx264|h264_mxenc`、`ZL_WEBRTC_ENCODER=auto|libx264|h264_mxenc`），
  厂商 ffmpeg 缺失/启动失败时回退 libx264；SPS/PPS 必须与 IDR 放在同一个 AU（否则 Electron 25 等旧
  Chromium 拿不到首帧参数，表现为「等待首帧画面」）；厂商 ffmpeg 需要
  `runtime/lib/libxcb-shape.so.0` 和 `/opt/maca` 的 `LD_LIBRARY_PATH`。
  4K H.264 目标 37Mbps / 最低 18Mbps，1080p 8Mbps / 最低 4Mbps。
- **H.264 level 按宏块数选**（`server/ws_h264.py::h264_level`，`rtc_mxenc` 复用）：
  1080p/1072×1920 = 8160 MB → 4.2；1446×2572 = 14651 MB 超过 4.2 的 MaxFS(8704) → **5.0**；
  2160×3840 = 32400 MB → 5.1。原来只按像素 5MP 判断，1446×2572 误标 4.2，
  客户端硬解遇到超规格帧会停解，桌面端 5s 无新帧就触发看门狗重连——表现为“画面老中断”。
- **WS 兜底通道编码（2026-12-07）**：`server/ws_video.py` 的 libx264 原来固定 2 线程，
  1080p 实测只能编 14fps（目标 25fps），WS 槽一次会话丢 800 帧、客户端 `decodeFps=1`，
  现场表现为待机/句间回退到 WS 时一顿一顿。现在按输出面积给线程（≥1080p 6 线程、
  ≥3MP 8 线程，`WS_VIDEO_X264_THREADS` 可覆盖）；码率从 `0.18bpp` 降到 `0.10bpp`
  （1080p≈5M、1440p≈8M、4K≈16M，`WS_VIDEO_BITRATE` 可覆盖）。验收看 `[ws-stats]`：
  `enc.threads`、`aus_sent/5s` 应≈fps×5，`ws_slot.drops` 不再持续增长。
  **桌面端会在每句 TTS 后主动 `webrtc.release` 再 prewarm/bind 新 session**，
  服务端日志里的 `Connection state is closed` 属客户端主动释放，不是 ICE 失败；
  句间/待机画面由 WS 兜底，因此 WS 编码性能直接影响待机观感。
- ffmpeg 进程名：`runtime/bin/` 下 `zl-ws-x264` / `zl-ws-mxenc` / `zl-rtc-mxenc` /
  `zl-avatar-norm` / `zl-flv-push` / `zl-flv-x264` 是 ffmpeg 的软链，ps/top 一眼可辨；
  新增/修改 ffmpeg 启动点时保持“别名优先”。`rtc_mxenc` 必须在 PC/session 关闭时
  `close`（`rtc_manager._close_pc_encoders`），否则客户端断开后 ffmpeg 会残留。

- 迁移：`scripts/migrate_avatar_runtime.py --root data/avatars` 生成 `full_imgs_rt`，
  4K 默认生成并切到 384（`wav2lip_384`）；`--faces-256` 才切回 256。幂等，不删除原 `full_imgs`/`face_imgs`。
- 模型常驻/切换：`runtime/conf/talk-perf.env` 设 `export ZL_MODEL_IDLE_RELEASE_SECONDS=0`。
  **本机 48GB 当前：`TALK_MODEL_SWITCH_MODE=auto` + `ZL_WAV2LIP384_ONNX=1`（ONNX bs4）
  + `ZL_AVATAR_FRAME_WORKERS=8` + `ZL_AVATAR_FRAME_BUFFER=40` + `ZL_AVATAR_CACHE_MAX=1`**。
  4K 12px + ONNX 加载后 cgroup≈46.6/48G（匿名 36.4G，缓存 9.5G），OOM kill 仍 7 次；
  缓存 40/1 是为了避免 4K+1080p 两套帧同时驻留顶到上限。keep 不可用（曾 7 次 OOM）。
  **客户大内存机（建议 ≥64GB）**：改 `TALK_MODEL_SWITCH_MODE=keep` 并打开
  `ZL_WAV2LIP384_ONNX=1` 保 384 推理速度；keep 模式也加了保险——加载新模型前若显存/内存
  低于安全余量，仍会降级为进程级重启，宁可断一次也不让服务被 OOM 杀掉。
- 形象 LRU（已实装，`app.py::_evict_avatars`）：数量上限 `ZL_AVATAR_CACHE_MAX`（默认 2）、
  内存护栏 `ZL_AVATAR_MEM_HIGH_PCT`（默认 80%，**按 cgroup current 而不是本进程 RSS**，
  高压时只保留 1 套形象）、空闲 `ZL_AVATAR_IDLE_EVICT_SECONDS`（默认 300s）；
  正在会话使用的形象不淘汰。加载新形象前会先同步淘汰一轮，避免两套 4K 帧同时驻留。
  模型权重另有 `_release_idle_model_runtimes()`（`ZL_MODEL_IDLE_RELEASE_SECONDS`，
  restart 模式靠进程退出释放，本机设 0）。
- `scripts/ops.sh status`：内存列按**进程树 RSS**汇总，按中文显示宽度对齐；
  页脚输出 cgroup `current/max`、anon、file cache 和累计 `OOM kill` 次数。
  排查“是不是爆内存”先看这一行，不要用 `free`（容器里 `free` 显示的是宿主机）。
- `scripts/ops.sh status` 已带内存列：每个服务按**进程树 RSS**汇总（wrapper 的子进程算在内），
  页脚输出 cgroup `current/max`、anon、file cache 和累计 `OOM kill` 次数。
  排查“是不是爆内存”先看这一行，不要用 `free`（容器里 `free` 显示的是宿主机）。
- `data/tmp` 上传/归一化文件在任务结束后清理；超过 24h 的残留由 `cleanup_stale_tmp()` 清理。

## SDP 不变量（非常重要）

- `server/sdp_sanitize.py` 必须保持纯 Python、无 aiortc 依赖，方便单测。
- `_negotiate()` 顺序：`_rewrite_sdp_public_ip()` → `_normalize_answer_sdp()`（内部调用 sanitizer）。
- sanitizer 必须保证：
  - fingerprint 只留一条会话级 sha-256；
  - `a=setup` 只留会话级；
  - `ice-ufrag`/`ice-pwd` 只留媒体级、每段一对，处理重复/拼接/脏字符；
  - 过滤 tcp、回环、链路本地、docker 网桥候选；
  - CRLF + 末尾 CRLF。
- 不要只修 fingerprint 或只修 setup；Electron 25 会继续报下一条 `Invalid SDP line`。
- 改 sanitizer 必须补/更新 `tests/test_sdp_sanitize.py`，并跑通。

## 会话/降级

- `REUSE_SESSION_ON_OFFER` 复用前检查 `HumanPlayer.closed`；已关闭 player 不能复用。
- WS 降级 `ws_video.py` 复用 sessionid；原会话被 reaper 回收时允许不带 sessionid 自建/选最近会话。
- 不要删除 `isStandbyActive` 相关的服务端兼容（视频源切换）。
- **容量回收不抢在线会话**（2026-11-25）：
  - `/human`、`/humanaudio`、`/interrupt_talk`、`/is_speaking`、`/set_audiotype`、`/record` 必须
    `session_manager.touch(sessionid)`；否则 `/metrics` 的 `idle` 永远停在创建时刻，LRU 会把在线会话当最旧。
  - `_has_capacity()` / `evict_idle_session()` / gpu_lb 满员回收只能动「无活 PC + 无 WS 租约 +
    空闲 ≥ `TALK_QUEUE_EVICT_IDLE_SECONDS`（默认 5s）」的会话；没有就返回 503 `queue=true` 排队。
    绝不能有无条件 `evict_oldest()` 兜底——单卡 `max_session=1` 时会把正在出画面的用户踢掉，
    表现为画面冻结、zl-ai `/humanaudio` 报 `session not found`。
  - `/stop_session` 必须 `drop_session_pcs()`，否则 track 会重新拉起 render 循环。
  - **发布/预览页（`preview=true` 会话）关闭或 WebRTC pc closed/failed 必须立即释放**：
    `session_manager.remove_session()` 关闭会话自有 FrameStore（`BaseAvatar.close()`）并触发
    `release_preview_resources()`，立即 `_drop_avatar`（仅无活跃会话使用）、`_release_idle_model_runtimes(force=True)`
    释放未使用模型、`torch.cuda.empty_cache()`，后台 `gc.collect()+malloc_trim(0)` 归还主机内存；
    `/stop_session` 带 `preview/avatar` 时无会话也要释放（覆盖仅 `/warmup` 预热后关闭的页面）。
    公开 H5 页会话不带 `preview`，保持原空闲缓存策略（`ZL_AVATAR_IDLE_EVICT_SECONDS`/`ZL_MODEL_IDLE_RELEASE_SECONDS`）。
    每会话 `custom_img_cycle` 的 FrameStore 必须在 `remove_session` 显式 `close()`，否则 worker 线程持有引用导致泄漏。

## 音画同步（2026-12-07：视频批次先就绪、音频后释放）

- **音频生产独立线程**：`audio_producer()` 以 20ms/帧实时跑 `asr.run_step()`，只采集音频 + 算特征，
  不再逐帧推播放轨。`inference()` 每批**先**把预测视频帧入 `res_frame_queue`，**再**把该批
  `audio_frames` 通过 `_push_audio_frames()` 推播放轨。这样固定话术/长句不会出现“音频播完、嘴才动”。
- **batch 必须小**：`wav2lip`（256）在 `app.py` 强制 `batch_size=4`（384 本来就是 4）。batch=16 时
  一轮音频采集 640ms，视频批次在批边界会空 600~800ms（`fwait max` 实测 822ms），视频队列被抽空；
  batch=4 后 `fwait max` 降到 ~150ms，`vdrop=0`、`dup=0`。
- **音频队列固定小水位**：`PlayerStreamTrack` 音频队列 25 帧（≈500ms），满了阻塞 `put` 背压；
  不再出现 runway 的 `aq=100`（2s）长期积压。启动/重连清掉历史静音积压。
- **视频按音频播放头追赶**：`_catch_up_video()` 用 `_audio_media_time` 对比 `_video_ts/90000`，
  落后超过 `ZL_WEBRTC_VIDEO_MAX_LAG_SECONDS`（默认 **0.12s**，原 0.20/0.30）就跳帧并推进时间轴；
  对所有模型生效，不再只对 384、也不再用 `pushed_at` 入队年龄（batch 突发会误判）。
- **生产端丢帧记账**：`res_frame_queue` 满时丢最旧预测帧，`note_video_dropped()` 推进
  `_video_producer_skips`，播放轨跳过对应媒体时间；视频队列不会反压音频/贴回。
- **首帧对齐**：音频/视频都等各自首帧入队（`_play_started`，最多 0.5s）再同时起播。
- **补帧限制**：`frame_pace=fill` 只在**待机**且上一帧刚发出 ≤80ms 时补一帧；`speaking` 状态
  一律不补，队列空就等真实帧，否则视频内容被拉慢，声音播完嘴巴还在动。日志 `[sync] video skip=N lag=Xms`。
- WS 降级通道 `_FifoSlot.drop_older()` 仍按 `ZL_WS_VIDEO_MAX_LAG_SECONDS`（默认 0.20s）处理，
  日志 `[sync] ws video drop stale=N`；`[ws-stats]` 里 `feed_stale_dropped` 可查。
- 不要改回“音频先推、视频后到”或“batch=16 大突发”：前者固定话术必现嘴慢，后者批边界必冻。
- **离线录制按内容帧落盘**（2026-12-09）：`/record` 的 4K 视频走独立写线程（渲染线程只入队，
  避免 cvtColor+写 12MB 管道拖慢贴回），视频帧按 1/25s 严格跟随已录音频（50 个 20ms 音频帧 =
  25 视频帧）。`end_record` 必须先把流水线里积压的口型帧排空（`_record_draining`，最多 30s）
  再关管道；4K 贴回落后时若立即关管道，视频尾部会比音频短（实测 746 帧/29.8s vs 音频 35.6s，
  表现为越到后面嘴越对不上）。`end_record` 要在 executor 里执行，不能阻塞事件循环。
  不要改回“停止即关管道”，也不要用墙钟补帧（会把尾部冻住）。

## WebRTC 码率护栏（2026-11-24）

- 参数来源：AI 能力中心 → human（数字人推理）→ `default_params.launch`
  （`webrtc_bitrate`/`webrtc_min_bitrate` kbps，`webrtc_bitrate_cap_factor`、
  `webrtc_maxrate_factor`、`webrtc_bufsize_ms`，以及分档
  `webrtc_4k_bitrate`/`webrtc_4k_min_bitrate`、`webrtc_1080p_bitrate`/`webrtc_1080p_min_bitrate`、
  `webrtc_720p_bitrate`/`webrtc_720p_min_bitrate`），保存后写 `runtime/conf/zl-talking.launch.json`。
  `app.py` **优先 CLI，其次直接读该 launch.json**（客户现场 ops.sh 可能未更新，不要去覆盖客户的启动脚本），
  再回落环境变量/代码默认。旧 `webrtc_bitrate=4000` 不能压住 4K/1080p：低于该档下限时自动用分档默认
  （4K 37/18M、1080p 8/4M、720p 2.5/1.2M）。改完需重启 zl-talking。
- `server/rtc_bitrate_guard.py` 是运行时 monkeypatch（aiortc 1.14.0）：
  - `target_bitrate` setter 夹在 `[最低码率, 目标 × 上探倍数]`，REMB 不能再顶到 4.5M；
  - 编码器重建时给 libx264 设 `maxrate = 上限 × 峰值倍数`、`bufsize = 上限 × 窗口`；
  - 目标码率变化小于 25% 不重建编码器（避免 REMB 抖动造成 IDR 风暴），累计目标超过阈值才重建；
  - `ZL_WEBRTC_RC_GUARD=0` 可整体关闭，`ZL_WEBRTC_RC_REBUILD_RATIO` 调整重建阈值。
- 验收看 `[perf]`：`vcap` = 上探上限，`vtb` = 当前编码目标，`vbps` = 只统计 `outbound-rtp`
  的真实视频码率，`kf` = 5s 内关键帧/重建次数。正常：`vtb ≤ vcap`、`vbps` 在目标附近、
  `kf ≤ 1~2/5s`、`vgap≈40ms`、`dropped=0`。
- 不要直接改 venv 里的 aiortc 文件；护栏必须在进程内安装，升级 aiortc 时先回归本文件。

## 离线约束

- 不使用公网 STUN/TURN；`TURN_ICE_SERVERS` 服务端可为空。
- 不下载模型/依赖；使用本地 models/wheels。
- 不改 `runtime/conf`；配置由安装包/ops.sh 管理。
- `web/` 页面只允许引用 `web/vendor/` 下的本地静态资源（Bootstrap 5.3、Bootstrap Icons 1.10、
  jQuery 3.6/2.1.1、SockJS、Inter 字体）；禁止新增 CDN、Google Fonts、code.jquery.com 等在线地址。
  新增页面资源时先落到 `web/vendor/` 再引用。

## zl-talking 单独回滚脚本（patch-2026.12.15-01）

- `scripts/rollback_zl_talking_20261215_01.sh`：只回滚 12.15-01 改动的 5 个 zl-talking 文件
  （`app.py`、`avatars/base_avatar.py`、`server/routes.py`、`server/rtc_manager.py`、
  `server/session_manager.py`），保留 `web-dist`、`zl-admin.jar`、`runtime/conf`、数据库、形象和模型。
- 用法：`bash scripts/rollback_zl_talking_20261215_01.sh --dry-run --root <安装根>`，
  确认后 `--yes --root <安装根>`；备份默认取 `<root>/backup/patch-2026.12.15-01-*/`，可用 `--backup` 指定。
- 修改前会把当前 5 个文件备份到 `<root>/backup/zl-talking-rollback-before-<时间>/`；
  任一步失败自动恢复修改前文件并非零退出。只依赖 bash/coreutils/python3/ps 和安装根自带 `scripts/ops.sh`。
- 不用于整包回滚；整包回滚仍用对应包的 `fix.sh --rollback`。
