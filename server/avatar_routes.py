import os
import json
import shutil
import uuid
from aiohttp import web
from server.task_manager import task_manager
from utils.logger import logger


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _cleanup_temp_video(video_path):
    """只清理 data/tmp 下的上传临时文件，绝不碰 data/avatars 或外部路径。"""
    if not video_path:
        return
    try:
        temp_root = os.path.abspath("./data/tmp")
        target = os.path.abspath(video_path)
        if os.path.commonpath([temp_root, target]) == temp_root and os.path.isfile(target):
            os.remove(target)
    except (OSError, ValueError):
        pass

def json_ok(data=None):
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body),
    )

def json_error(msg: str, code: int = -1):
    return web.Response(
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}),
    )

async def create_avatar_task(request):
    """
    POST /api/avatar/task
    Parameters: model, avatar_id, video_file (upload), video_path (local), ...
    """
    try:
        temp_upload = None
        if request.content_type == 'multipart/form-data':
            reader = await request.multipart()
            params = {}
            video_path = None

            while True:
                part = await reader.next()
                if part is None:
                    break

                if part.name == 'video_file':
                    filename = part.filename
                    temp_dir = os.path.abspath('./data/tmp')
                    os.makedirs(temp_dir, exist_ok=True)
                    # 上传前先确认磁盘能容纳“源视频 + 归一化 + 帧序列”的基本空间
                    length = request.content_length or 0
                    try:
                        free = shutil.disk_usage(temp_dir).free
                    except OSError:
                        free = 0
                    if length and free and length + max(2 * 1024 ** 3, int(length * 0.5)) > free:
                        return json_error(
                            f"本机剩余磁盘不足：视频约 {length / 1024 ** 3:.1f}GB，"
                            f"可用 {free / 1024 ** 3:.1f}GB，请清理空间或压缩后再上传"
                        )
                    video_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{filename}")
                    temp_upload = video_path
                    with open(video_path, 'wb') as f:
                        while True:
                            chunk = await part.read_chunk()
                            if not chunk:
                                break
                            f.write(chunk)
                else:
                    value = await part.text()
                    params[part.name] = value

            if video_path:
                params['video_path'] = video_path
        else:
            params = await request.json()

        def _fail(msg, code=-1):
            _cleanup_temp_video(temp_upload)
            return json_error(msg, code=code)

        model_type = params.get('model')
        avatar_id = params.get('avatar_id')

        if not model_type or not avatar_id:
            return _fail("model and avatar_id are required")

        if avatar_id.endswith('_reply'):
            return _fail("avatar_id 不能以 _reply 结尾（该后缀为讲解子形象保留）")

        if 'video_path' not in params:
            return _fail("video_file or video_path is required")

        data_path = os.path.abspath('./data/avatars')

        video_path = params['video_path']
        if not os.path.isabs(video_path):
            video_path = os.path.join(data_path, video_path)

        save_path = data_path

        # 编辑已有形象时把 avatar.json 带进参数解析：tuned 的 pads/extra_margin/mel
        # 必须原样保留，不能在自动参数模式下被重新计算覆盖。
        existing_meta = None
        existing_meta_file = os.path.join(save_path, avatar_id, 'avatar.json')
        if os.path.exists(existing_meta_file):
            try:
                with open(existing_meta_file, 'r', encoding='utf-8') as f:
                    existing_meta = json.load(f)
            except Exception as e:
                logger.warning(f"[avatar] 读取已有 avatar.json 失败 {existing_meta_file}: {e}")

        if not os.path.isfile(video_path):
            return _fail(f"视频文件不存在: {video_path}")

        # 源视频探测 + 自动参数：默认归一化到 1080p/25fps，wav2lip 的 img_size 固定 256
        from server.video_preprocess import probe_video, estimate_base_memory
        from server.avatar_params import resolve_avatar_params, base_frames_from_actions

        try:
            info = probe_video(video_path)
        except Exception as e:
            return _fail(f"无法读取视频信息: {e}")

        auto_params = _as_bool(params.get('auto_params'), True)
        effective = resolve_avatar_params(
            model_type, info, params, auto_params=auto_params, existing=existing_meta
        )

        actions_value = params.get('actions')
        actions_obj = actions_value
        if isinstance(actions_value, str) and actions_value.strip():
            try:
                actions_obj = json.loads(actions_value)
            except json.JSONDecodeError:
                return _fail("actions 不是合法 JSON")

        skip_base = _as_bool(params.get('skip_base'), False)
        base_exists = os.path.isdir(os.path.join(save_path, avatar_id, 'full_imgs'))
        if not (skip_base and base_exists):
            max_mem_gb = float(os.environ.get('AVATAR_MAX_BASE_MEMORY_GB', '3'))
            frames = base_frames_from_actions(info, actions_obj)
            mem = estimate_base_memory(frames, effective['work_width'], effective['work_height'],
                                       face_side=effective.get('img_size'))
            if max_mem_gb > 0 and mem > max_mem_gb * 1024 ** 3:
                return _fail(
                    f"预计基座/动作帧常驻内存约 {mem / 1024 ** 3:.1f}GB，超过限制 {max_mem_gb:.1f}GB；"
                    f"请缩短视频或讲解片段，或把工作分辨率改为 1080p（当前 {effective['work_resolution']}）"
                )

        task_params = {
            "video_path": video_path,
            "save_path": save_path,
            "img_size": effective['img_size'],
            "nosmooth": effective['nosmooth'],
            "bbox_shift": effective['bbox_shift'],
            "extra_margin": effective['extra_margin'],
            "parsing_mode": effective['parsing_mode'],
            "version": effective['version'],
            "face_det_batch_size": effective['face_det_batch_size'],
            "pads": effective['pads'],
            "effective_params": effective,
            "source_info": info.to_dict(),
            "requested_params": {
                k: params.get(k) for k in (
                    'img_size', 'pads', 'bbox_shift', 'extra_margin',
                    'parsing_mode', 'version', 'face_det_batch_size',
                    'work_resolution', 'auto_params',
                ) if k in params
            },
        }

        # 编辑模式：跳过基座重新生成，只重生成动作帧 + 讲解形象
        if params.get('skip_base') is not None:
            task_params['skip_base'] = skip_base

        # 动作编排：形象命名 + 动作片段标记（{"idle": {"start": s, "end": e}, ...}）
        if params.get('name'):
            task_params['name'] = params['name']
        if actions_value:
            task_params['actions'] = actions_value

        task_id_input = params.get('task_id')
        notify_url = params.get('notifyurl')

        task_id = task_manager.add_task(model_type, avatar_id, task_params, task_id=task_id_input, notify_url=notify_url)
        return json_ok(data={"task_id": task_id})

    except Exception as e:
        logger.exception("create_avatar_task error:")
        _cleanup_temp_video(temp_upload)
        return json_error(str(e))

async def get_avatar_task_status(request):
    """
    GET /api/avatar/task/{task_id}
    """
    task_id = request.match_info.get('task_id')
    task = task_manager.get_task(task_id)
    if not task:
        return json_error("Task not found", code=404)

    return json_ok(data=task.to_dict())

async def list_avatar_tasks(request):
    """
    GET /api/avatar/tasks
    """
    tasks = task_manager.list_tasks()
    return json_ok(data={"tasks": tasks})

async def delete_avatar_task(request):
    """
    DELETE /api/avatar/task/{task_id}
    """
    task_id = request.match_info.get('task_id')
    success, msg = task_manager.delete_task(task_id)
    if not success:
        return json_error(msg)
    return json_ok(data={"msg": msg})

def _parse_avatar_id(avatar_id):
    """校验 avatar_id 合法性，防止路径穿越。"""
    if not avatar_id or "/" in avatar_id or "\\" in avatar_id or ".." in avatar_id:
        raise ValueError(f"非法 avatar_id: {avatar_id}")
    return avatar_id

async def _parse_request_parts(request):
    """解析 multipart（含视频上传）或 JSON 请求体，返回 (params, video_path)。"""
    if request.content_type == 'multipart/form-data':
        reader = await request.multipart()
        params = {}
        video_path = None
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == 'video_file':
                filename = part.filename
                temp_dir = os.path.abspath('./data/tmp')
                os.makedirs(temp_dir, exist_ok=True)
                video_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{filename}")
                with open(video_path, 'wb') as f:
                    while True:
                        chunk = await part.read_chunk()
                        if not chunk:
                            break
                        f.write(chunk)
            else:
                value = await part.text()
                params[part.name] = value
        if video_path:
            params['video_path'] = video_path
    else:
        params = await request.json()
        video_path = params.get('video_path')
    return params, video_path

async def update_avatar_actions(request):
    """
    POST /api/avatar/actions
    形象已存在时，单独生成/更新动作片段（编辑场景）。
    Body: {avatar_id, video_path(或上传 video_file), actions: {"idle": {"start": s, "end": e}, ...}}
    """
    try:
        params, video_path = await _parse_request_parts(request)

        def _fail(msg, code=-1):
            _cleanup_temp_video(video_path)
            return json_error(msg, code=code)

        avatar_id = _parse_avatar_id(params.get('avatar_id'))
        if not avatar_id:
            return _fail("avatar_id is required")
        if 'actions' not in params:
            return _fail("actions is required")

        actions = params['actions']
        if isinstance(actions, str):
            actions = json.loads(actions)

        video_path = params.get('video_path')
        if not video_path:
            return _fail("video_file or video_path is required")
        if not os.path.isabs(video_path):
            video_path = os.path.join('./data/avatars', video_path)

        # 编辑动作时动作帧必须与已有基座同尺寸，否则运行中输出分辨率会跳变
        meta_path = os.path.join('./data/avatars', avatar_id, 'avatar.json')
        work_width = work_height = 0
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    _meta = json.load(f)
                work_width = int(_meta.get('work_width') or 0)
                work_height = int(_meta.get('work_height') or 0)
            except Exception:
                work_width = work_height = 0

        try:
            from server.action_builder import build_avatar_actions
            items = build_avatar_actions(
                avatar_id, video_path, actions, save_path='./data/avatars',
                target_width=work_width, target_height=work_height,
            )
        finally:
            _cleanup_temp_video(video_path)

        # 同步更新形象元信息中的 actions 摘要（avatar.json 存在时）
        meta_file = os.path.join('./data/avatars', avatar_id, 'avatar.json')
        if os.path.exists(meta_file):
            try:
                with open(meta_file, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                meta['actions'] = actions
                with open(meta_file, 'w', encoding='utf-8') as f:
                    json.dump(meta, f, ensure_ascii=False, indent=4)
            except Exception as e:
                logger.warning(f"[avatar] 更新 {meta_file} 失败: {e}")

        return json_ok(data={"avatar_id": avatar_id, "actions": items})
    except Exception as e:
        logger.exception("update_avatar_actions error:")
        _cleanup_temp_video(locals().get('video_path'))
        return json_error(str(e))

async def list_avatars(request):
    """
    GET /api/avatar/list
    扫描 data/avatars/*/avatar.json 返回已创建形象列表（按 created_at 降序）。
    无 avatar.json 但存在 full_imgs/ 的目录也列出（命令行创建的形象，容错）。
    """
    try:
        data_root = os.path.abspath('./data/avatars')
        avatars = []
        if os.path.isdir(data_root):
            for name in sorted(os.listdir(data_root)):
                avatar_dir = os.path.join(data_root, name)
                if not os.path.isdir(avatar_dir) or name.startswith('.'):
                    continue
                if name.endswith('_reply'):
                    continue  # 讲解子形象隐藏，父形象以「讲解✓」徽标呈现
                meta_file = os.path.join(avatar_dir, 'avatar.json')
                actions_file = os.path.join(avatar_dir, 'actions.json')
                if os.path.exists(meta_file):
                    try:
                        with open(meta_file, 'r', encoding='utf-8') as f:
                            meta = json.load(f)
                        meta['actions'] = meta.get('actions', {})
                        # has_reply_avatar：有讲解动作即标记（单目录方案下无 _reply 子形象，靠 actions 判定；旧数据兼容 reply_avatar_id）
                        meta['has_reply_avatar'] = bool(meta.get('reply_avatar_id')) or 'reply' in (meta.get('actions') or {})
                        avatars.append(meta)
                        continue
                    except Exception as e:
                        logger.warning(f"[avatar] 读取 {meta_file} 失败: {e}")
                # 容错：命令行创建的形象没有 avatar.json
                if os.path.isdir(os.path.join(avatar_dir, 'full_imgs')):
                    created_at = 0.0
                    try:
                        created_at = os.path.getmtime(avatar_dir)
                    except OSError:
                        pass
                    actions = {}
                    if os.path.exists(actions_file):
                        try:
                            with open(actions_file, 'r', encoding='utf-8') as f:
                                actions = json.load(f)
                        except Exception:
                            actions = {}
                    avatars.append({
                        "avatar_id": name,
                        "name": name,
                        "model": "",
                        "created_at": created_at,
                        "actions": actions,
                        "has_reply_avatar": any(item.get('audiotype') == 2 for item in actions) or os.path.isdir(
                            os.path.join(data_root, f"{name}_reply")),
                    })
        avatars.sort(key=lambda x: x.get('created_at', 0), reverse=True)
        return json_ok(data={"avatars": avatars})
    except Exception as e:
        logger.exception("list_avatars error:")
        return json_error(str(e))

async def get_avatar_detail(request):
    """
    GET /api/avatar/{avatar_id}
    返回单个形象详情（avatar.json + actions.json）。
    """
    try:
        avatar_id = _parse_avatar_id(request.match_info.get('avatar_id'))
        avatar_dir = os.path.join(os.path.abspath('./data/avatars'), avatar_id)
        if not os.path.isdir(avatar_dir):
            return json_error("Avatar not found", code=404)

        meta = {"avatar_id": avatar_id, "name": avatar_id, "model": "", "created_at": None, "actions": {}}
        meta_file = os.path.join(avatar_dir, 'avatar.json')
        if os.path.exists(meta_file):
            try:
                with open(meta_file, 'r', encoding='utf-8') as f:
                    meta.update(json.load(f))
            except Exception as e:
                logger.warning(f"[avatar] 读取 {meta_file} 失败: {e}")

        actions = []
        actions_file = os.path.join(avatar_dir, 'actions.json')
        if os.path.exists(actions_file):
            try:
                with open(actions_file, 'r', encoding='utf-8') as f:
                    actions = json.load(f)
            except Exception as e:
                logger.warning(f"[avatar] 读取 {actions_file} 失败: {e}")
        meta['actions'] = actions
        meta['has_base'] = os.path.isdir(os.path.join(avatar_dir, 'full_imgs'))
        # actions 为 actions.json 列表（含 audiotype），讲解=2；旧数据兼容 reply_avatar_id / _reply 目录
        meta['has_reply_avatar'] = bool(meta.get('reply_avatar_id')) or any(
            item.get('audiotype') == 2 for item in actions) or os.path.isdir(
            os.path.join(os.path.dirname(avatar_dir), f"{avatar_id}_reply"))
        return json_ok(data=meta)
    except Exception as e:
        logger.exception("get_avatar_detail error:")
        return json_error(str(e))

async def avatar_storage(request):
    """GET /api/avatar/storage — 上传前给页面一个可用的磁盘空间提示。"""
    try:
        path = os.path.abspath('./data/tmp')
        os.makedirs(path, exist_ok=True)
        usage = shutil.disk_usage(path)
        return json_ok(data={
            "free": usage.free,
            "total": usage.total,
            # 页面按这个值提示；真正上传时后端还会再校验
            "max_upload": max(0, int(usage.free * 0.6)),
        })
    except Exception as e:
        logger.exception("avatar_storage error:")
        return json_error(str(e))


def setup_avatar_routes(app):
    app.router.add_post("/api/avatar/task", create_avatar_task)
    app.router.add_get("/api/avatar/task/{task_id}", get_avatar_task_status)
    app.router.add_delete("/api/avatar/task/{task_id}", delete_avatar_task)
    app.router.add_get("/api/avatar/tasks", list_avatar_tasks)
    app.router.add_post("/api/avatar/actions", update_avatar_actions)
    app.router.add_get("/api/avatar/list", list_avatars)
    app.router.add_get("/api/avatar/storage", avatar_storage)
    app.router.add_get("/api/avatar/{avatar_id}", get_avatar_detail)
