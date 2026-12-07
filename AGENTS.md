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
- 端口基线：51000/TCP（port_mux：web、`/prod-api`、`/zltalk-ws`、TURN/TCP）、51000/UDP（TURN/UDP）、51001/TCP（`/ws/desktop` 等）、32768–60999/UDP（WebRTC 直连媒体）；内部端口只本机。
- 已知坑：51000 可能是 port_mux→51090；51001 可能缺 `/prod-api`；111=zl-ai 51011 不在；turn/udpmux 要显式重启；Electron 25 需全量 SDP sanitize；待机只在 live 异常时出现且保留唤醒词。

## 启动与端口

- `tcp_proxy.py`：51004（对外代理，nginx `/zltalk-ws/` 指向这里）
- `app.py --listenport`：51014（内部 backend，`TALK_PORT+10`）
- 媒体：aiortc 随机 UDP 端口（默认 `32768–60999`）
- 本地 TURN：3478（port_mux/udp_mux 在 51000 上分流）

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
  `avatars/wav2lip_384_avatar.py`；贴回走 `avatars/face_mask.py`：dlib 68 点脸轮廓（0..17）+
  下巴以下 neck-lower 扩展 + `GaussianBlur(31,15)` + 核心区 mean/std 色差 + `cv2.blendLinear`；
  合成前对 bbox **底部左右外角**（x 外 20%、30px 渐隐）加软窗口，避免绿幕底角被模型输出压暗成黑影；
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
  `wav2lip384_batch`（默认 4）、`wav2lip384_use_onnx`（默认 true）、`wav2lip384_onnx_path`
  （默认 bs4 模型）。256 仍用 `batch_size`/`use_onnx`；`img_size` 由模型名固定，不读 capability。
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
  运行时按需解码 + 预取（`ZL_AVATAR_FRAME_BUFFER` 默认 40 帧、`ZL_AVATAR_FRAME_WORKERS` 默认 2），
  常驻内存与视频时长无关；4K 单套约 2GB。`ZL_AVATAR_FRAME_STORE=0` 回退旧的整段读入。
  `AVATAR_MAX_BASE_MEMORY_GB`（默认 3）按运行时缓存估算。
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
- ffmpeg 进程名：`runtime/bin/` 下 `zl-ws-x264` / `zl-ws-mxenc` / `zl-rtc-mxenc` /
  `zl-avatar-norm` / `zl-flv-push` / `zl-flv-x264` 是 ffmpeg 的软链，ps/top 一眼可辨；
  新增/修改 ffmpeg 启动点时保持“别名优先”。`rtc_mxenc` 必须在 PC/session 关闭时
  `close`（`rtc_manager._close_pc_encoders`），否则客户端断开后 ffmpeg 会残留。

- 迁移：`scripts/migrate_avatar_runtime.py --root data/avatars` 生成 `full_imgs_rt`，
  4K 默认生成并切到 384（`wav2lip_384`）；`--faces-256` 才切回 256。幂等，不删除原 `full_imgs`/`face_imgs`。
- 两套模型常驻：`runtime/conf/talk-perf.env` 设 `export ZL_MODEL_IDLE_RELEASE_SECONDS=0`
  （否则默认 180s 空闲回收会把另一套模型踢掉）；`TALK_MODEL_SWITCH_MODE=auto` 在内存/显存
  充足时 keep，两套同时常驻；不足才进程级重启。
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

## 音画同步（2026-12-04）

- `PlayerStreamTrack` 的队列元素带 `pushed_at`；`recv()` 每次先丢队头“排队超过阈值”的旧帧，
  丢帧时同步推进 `_video_ts`/`_audio_pts`（时间轴跳过这段内容），避免视频比音频晚 1–2s。
  - 阈值：`ZL_WEBRTC_VIDEO_MAX_LAG_SECONDS`（默认 0.20s）、`ZL_WEBRTC_AUDIO_MAX_LAG_SECONDS`（默认 0.30s）；
  - 只丢“已经旧了”的帧：正常推理批次是同一时刻 push 的，不会被误丢；
  - 视频起播等音频最多 **0.5s**（原 1.5s 会积压 30+ 帧，起播即落后 1.2s）；
  - 日志 `[sync] video/audio drop stale=N`，稳态应只在起播出现一次。
- WS 降级通道 `_FifoSlot.drop_older()` 同步处理，阈值 `ZL_WS_VIDEO_MAX_LAG_SECONDS`（默认 0.20s），
  日志 `[sync] ws video drop stale=N`；`[ws-stats]` 里 `feed_stale_dropped` 可查。
- 不要用“清空整队/按 qsize 丢帧”替代：会误伤 batch=16 的正常突发，导致画面跳段。

## WebRTC 码率护栏（2026-11-24）

- 参数来源：AI 能力中心 → human（数字人推理）→ `default_params.launch`
  （`webrtc_bitrate`/`webrtc_min_bitrate` kbps，`webrtc_bitrate_cap_factor`、
  `webrtc_maxrate_factor`、`webrtc_bufsize_ms`），保存后写 `runtime/conf/zl-talking.launch.json`。
  `app.py` **优先 CLI，其次直接读该 launch.json**（客户现场 ops.sh 可能未更新，不要去覆盖客户的启动脚本），
  再回落环境变量/代码默认。改完需重启 zl-talking。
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
