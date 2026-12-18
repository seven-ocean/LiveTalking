###############################################################################
#  服务器路由 — 统一异常处理的 API 路由
###############################################################################

import json
import os
import asyncio
from aiohttp import web

from utils.logger import logger


# ─── 路由工具函数 ──────────────────────────────────────────────────────────

def json_ok(data=None):
    """返回成功 JSON 响应"""
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body),
    )


def json_error(msg: str, code: int = -1):
    """返回错误 JSON 响应"""
    return web.Response(
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}),
    )


from server.session_manager import session_manager
from server.avatar_routes import setup_avatar_routes

def get_session(request, sessionid: str):
    """从 app 中获取 session 实例"""
    return session_manager.get_session(sessionid)


# ─── 路由处理函数 ──────────────────────────────────────────────────────────

async def human(request):
    """文本输入（echo/chat 模式），支持 voice/emotion 参数"""
    try:
        params: dict = await request.json()

        sessionid: str = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        session_manager.touch(sessionid)

        if params.get('interrupt'):
            avatar_session.flush_talk()

        datainfo = {}
        if params.get('tts'):  # tts 参数透传（voice, emotion 等）
            datainfo['tts'] = params.get('tts')

        if params['type'] == 'echo':
            avatar_session.put_msg_txt(params['text'], datainfo)
        elif params['type'] == 'chat':
            llm_response = request.app.get("llm_response")
            if llm_response:
                asyncio.get_event_loop().run_in_executor(
                    None, llm_response, params['text'], avatar_session, datainfo
                )

        return json_ok()
    except Exception as e:
        logger.exception('human route exception:')
        return json_error(str(e))


async def interrupt_talk(request):
    """打断当前说话"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        session_manager.touch(sessionid)
        avatar_session.flush_talk()
        return json_ok()
    except Exception as e:
        logger.exception('interrupt_talk exception:')
        return json_error(str(e))


async def humanaudio(request):
    """上传音频文件"""
    try:
        form = await request.post()
        sessionid = str(form.get('sessionid', ''))
        fileobj = form["file"]
        filebytes = fileobj.file.read()

        datainfo = {}

        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        session_manager.touch(sessionid)
        avatar_session.put_audio_file(filebytes, datainfo)
        return json_ok()
    except Exception as e:
        logger.exception('humanaudio exception:')
        return json_error(str(e))


async def set_audiotype(request):
    """设置自定义状态（动作编排）"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        session_manager.touch(sessionid)
        avatar_session.set_custom_state(params['audiotype'])
        return json_ok()
    except Exception as e:
        logger.exception('set_audiotype exception:')
        return json_error(str(e))


async def record(request):
    """录制控制"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        session_manager.touch(sessionid)
        if params['type'] == 'start_record':
            avatar_session.start_recording()
        elif params['type'] == 'end_record':
            # 停止录制会等待 4K 流水线把积压口型帧排空，放到线程里避免阻塞事件循环
            await asyncio.get_event_loop().run_in_executor(None, avatar_session.stop_recording)
        return json_ok()
    except Exception as e:
        logger.exception('record exception:')
        return json_error(str(e))


async def is_speaking(request):
    """查询是否正在说话"""
    params = await request.json()
    sessionid = params.get('sessionid', '')
    avatar_session = get_session(request, sessionid)
    if avatar_session is None:
        return json_error("session not found")
    session_manager.touch(sessionid)
    return json_ok(data=avatar_session.is_speaking())


async def client_config(request):
    """客户端：获取 WebRTC 等可安全暴露的配置。

    返回 ICE 服务器列表（含 TURN 凭据，供客户端直接用于 RTCPeerConnection）、
    ICE 收集超时时间等。生产环境如需隐藏 TURN 凭据，应改用短时凭证服务。
    """
    try:
        opt = request.app.get("opt")
        if not opt:
            return json_error("Config not found")
        return json_ok(data={
            "ice_servers": getattr(opt, "ice_servers", [{"urls": "stun:stun.freeswitch.org:3478"}]),
            "ice_gathering_timeout": getattr(opt, "ice_gathering_timeout", 5.0),
        })
    except Exception as e:
        logger.exception('client_config exception:')
        return json_error(str(e))


async def admin_config(request):
    """Admin: 获取全局配置参数"""
    try:
        opt = request.app.get("opt")
        if opt:
            launch_keys = [k for k in os.environ.get("ZL_TALKING_LAUNCH_KEYS", "").split(",") if k]
            return json_ok(data={
                "config": vars(opt),
                "launchFile": os.environ.get("ZL_TALKING_LAUNCH_FILE", ""),
                "launchKeys": launch_keys,
            })
        return json_error("Config not found")
    except Exception as e:
        logger.exception('admin_config exception:')
        return json_error(str(e))


async def admin_sessions(request):
    """Admin: 获取活跃的会话及其配置"""
    try:
        sessions_info = []
        for sid, avatar_session in session_manager.sessions.items():
            if avatar_session:
                s_opt = getattr(avatar_session, 'opt', None)
                s_data = {
                    "sessionid": sid,
                    "speaking": avatar_session.is_speaking() if hasattr(avatar_session, 'is_speaking') else False,
                    "recording": getattr(avatar_session, 'recording', False),
                }
                if s_opt:
                    s_data.update({
                        "model": getattr(s_opt, "model", ""),
                        "avatar_id": getattr(s_opt, "avatar_id", ""),
                        "REF_FILE": getattr(s_opt, "REF_FILE", ""),
                        "transport": getattr(s_opt, "transport", ""),
                        "batch_size": getattr(s_opt, "batch_size", 0),
                        "customopt": getattr(s_opt, "customopt", []),
                    })
                sessions_info.append(s_data)
        return json_ok(data={"sessions": sessions_info})
    except Exception as e:
        logger.exception('admin_sessions exception:')
        return json_error(str(e))


async def stop_session(request):
    """显式停止并释放指定会话资源；预览会话关闭后立即释放形象/模型/显存"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '') or ''
        raw_preview = params.get('preview')
        preview = raw_preview is True or str(raw_preview or '').strip().lower() in (
            '1', 'true', 'yes', 'on',
        )
        avatar_id = str(params.get('avatar') or '').strip()
        existing = session_manager.get_session(sessionid) if sessionid else None
        if existing is not None and not avatar_id:
            avatar_id = str(getattr(getattr(existing, 'opt', None), 'avatar_id', '') or '')
        session_manager.stop_session(sessionid)
        session_manager.remove_session(sessionid)
        # 释放会话时把残留的 pc 一并关掉，否则 track 会重新拉起 render 循环（表现为越切越卡）
        rtc_manager = request.app.get("rtc_manager")
        if rtc_manager is not None:
            try:
                await rtc_manager.drop_session_pcs(sessionid)
            except Exception:
                logger.exception('stop_session drop pc failed sessionid=%s', sessionid)
            try:
                rtc_manager.session_tab.pop(sessionid, None)
            except Exception:
                pass
        # 无会话的预热资源（/warmup 加载但未建 WebRTC）或被显式标记 preview 的会话
        if preview:
            session_manager.release_preview_resources(avatar_id)
        return json_ok()
    except Exception as e:
        logger.exception('stop_session exception:')
        return json_error(str(e))


async def health(request):
    """健康检查：快速返回当前会话数量，用于诊断事件循环是否存活"""
    return json_ok(data={"sessions": len(session_manager.sessions)})


# ─── 路由注册 ──────────────────────────────────────────────────────────────

def setup_routes(app):
    """注册所有路由到 aiohttp app"""
    app.router.add_post("/human", human)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/record", record)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/is_speaking", is_speaking)
    app.router.add_get("/config", client_config)
    app.router.add_get("/api/admin/config", admin_config)
    app.router.add_get("/api/admin/sessions", admin_sessions)
    app.router.add_post("/stop_session", stop_session)
    app.router.add_get("/health", health)

    # 注册 avatar 生成相关的路由
    setup_avatar_routes(app)

    app.router.add_static('/', path='web')
