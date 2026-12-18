###############################################################################
#  全局会话管理器 (Session Manager)
###############################################################################

import asyncio
import time
import uuid
from typing import Dict, Optional
from utils.logger import logger
from avatars.base_avatar import BaseAvatar

def _rand_session_id() -> str:
    """生成 UUID session ID"""
    return str(uuid.uuid4())

class SessionManager:
    """
    全局数字人会话管理器。
    
    统一管理 avatar_sessions 生命周期，并在脱离 WebRTC 时依然保持服务可用。
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.sessions: Dict[str, BaseAvatar] = {}
            self.build_session_fn = None
            # 会话租约（WS 降级通道用）：被租用的会话在 WebRTC pc 关闭时不销毁
            self.leases: Dict[str, int] = {}
            # 租约最近一次获取时间：用于清理“客户端异常断开、finally 没跑到”的租约泄漏
            self.lease_at: Dict[str, float] = {}
            # pc 关闭时发现有租约 → 记下“待销毁”，等租约全部释放后再补做
            self.pending_destroy: set = set()
            # 最近活跃时间（按会话）：供空闲回收兜底（见 app.py 的会话回收任务）
            self.last_active: Dict[str, float] = {}
            # 会话创建时间：容量满时按“最旧”释放，与 last_active 分开记录
            self.created_at: Dict[str, float] = {}
            # 预览/发布页会话释放回调（由 app.py 注册）：立即回收形象帧/模型/显存
            self.release_resources_hook = None
            self.initialized = True

    def set_release_resources_hook(self, fn):
        self.release_resources_hook = fn

    def release_preview_resources(self, avatar_id: Optional[str] = None) -> None:
        fn = self.release_resources_hook
        if not callable(fn):
            return
        try:
            fn(avatar_id)
        except Exception:
            logger.exception("预览资源释放回调失败 avatar_id=%s", avatar_id)

    def touch(self, sessionid: str) -> None:
        """标记会话有活跃使用（收到 /offer、/human、/humanaudio、WS 连接等）。"""
        if sessionid:
            self.last_active[sessionid] = time.time()

    def idle_seconds(self, sessionid: str) -> float:
        ts = self.last_active.get(sessionid)
        return time.time() - ts if ts else float('inf')

    def init_builder(self, build_session_fn):
        """配置用于构建 avatar_session 的工厂函数"""
        self.build_session_fn = build_session_fn
        
    def get_session(self, sessionid: str) -> Optional[BaseAvatar]:
        """获取已存活的会话"""
        return self.sessions.get(sessionid)

    def has_session(self, sessionid: str) -> bool:
        """检查会话是否存在"""
        return sessionid in self.sessions and self.sessions[sessionid] is not None
        
    async def create_session(self, params: dict, sessionid: str = None) -> str:
        """
        在异步环境中创建一个新会话
        如果 sessionid 为 None，则自动生成。
        """
        if self.build_session_fn is None:
            raise Exception("SessionManager builder not initialized")

        if sessionid is None:
            sessionid = _rand_session_id()

        logger.info('Creating sessionid=%s, current session num=%d', sessionid, len(self.sessions))
        # 建会话（尤其加载新形象/新模型）前，若当前没有活动会话，先把空闲缓存还给驱动；
        # 有活动会话时不动（empty_cache 与另一条推理线程并发在 MACA 上不稳）。
        if not self.sessions:
            self.release_gpu_cache()
        # 预先占位防止重复
        self.sessions[sessionid] = None
        self.created_at[sessionid] = time.time()
        self.touch(sessionid)

        try:
            # 在线程池中构建 session（加载模型非常耗时）
            avatar_session = await asyncio.get_event_loop().run_in_executor(
                None, self.build_session_fn, sessionid, params
            )
            self.sessions[sessionid] = avatar_session
            return sessionid
        except BaseException:
            # 构建失败或超时取消时清理占位，避免留下 None 导致后续访问异常。
            # 注意：asyncio.CancelledError（超时取消）继承自 BaseException，
            # 普通 `except Exception` 抓不到，会残留占位导致 sessions 计数只增不减。
            logger.exception('Failed to create session %s', sessionid)
            self.sessions.pop(sessionid, None)
            raise
        
    def add_session(self, sessionid: str, avatar_session: BaseAvatar):
        """同步添加静态或外部管理的会话（供非服务端入口调用）"""
        self.sessions[sessionid] = avatar_session
        self.created_at.setdefault(sessionid, time.time())

    def active_count(self) -> int:
        """当前真正建成的会话数（不含建会话中的 None 占位）。"""
        return sum(1 for s in self.sessions.values() if s is not None)

    def oldest_session(self, exclude=None, predicate=None) -> Optional[str]:
        """按最后活跃时间取最旧的会话；exclude 可为 id 或 id 集合。

        predicate 用于排除“不能动”的会话（例如还有活 PC / 被 WS 租用）。
        """
        if exclude is None:
            exclude = set()
        elif isinstance(exclude, str):
            exclude = {exclude}
        candidates = []
        for sid, sess in list(self.sessions.items()):
            if sess is None or sid in exclude:
                continue
            if predicate is not None and not predicate(sid):
                continue
            seen = self.last_active.get(sid) or self.created_at.get(sid) or 0.0
            candidates.append((seen, sid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    def evict_oldest(self, exclude=None, predicate=None) -> Optional[str]:
        """按容量策略释放最旧会话，返回被释放的 sessionid。"""
        sid = self.oldest_session(exclude=exclude, predicate=predicate)
        if not sid:
            return None
        logger.info(
            "按容量策略释放最旧会话 sessionid=%s（idle=%.1fs）",
            sid, self.idle_seconds(sid),
        )
        self.stop_session(sid)
        self.remove_session(sid)
        return sid

    def stats(self):
        """会话快照（/capacity、/metrics 使用）。"""
        now = time.time()
        out = []
        for sid, sess in list(self.sessions.items()):
            if sess is None:
                continue
            out.append({
                "sessionid": sid,
                "avatar": getattr(getattr(sess, "opt", None), "avatar_id", None),
                "created": self.created_at.get(sid),
                "idle": self.idle_seconds(sid),
                "leased": self.is_leased(sid),
                "lease_age": self.lease_age(sid),
            })
        return out
        
    def stop_session(self, sessionid: str):
        """显式停止会话资源，但不删除引用"""
        avatar_session = self.sessions.get(sessionid)
        if avatar_session is None:
            return
        logger.info(f"Stopping session {sessionid}")
        if hasattr(avatar_session, 'request_stop'):
            avatar_session.request_stop()
        elif hasattr(avatar_session, 'quit_event'):
            avatar_session.quit_event.set()

    def remove_session(self, sessionid: str):
        """销毁会话资源"""
        avatar_session = self.sessions.get(sessionid)
        self.stop_session(sessionid)
        # 兜底：HumanPlayer 的 worker 线程在 _stop() 里只等 200ms，超时就丢给后台；
        # 切换频繁时会累积残留线程持续跑推理/渲染抢 GPU，这里再强制收一次。
        try:
            player = getattr(getattr(avatar_session, "output", None), "_player", None)
            if player is not None and hasattr(player, "force_stop"):
                player.force_stop()
        except Exception:
            logger.exception("强制停止 HumanPlayer 失败 sessionid=%s", sessionid)
        # 关闭会话自有的动作帧 FrameStore，否则后台线程会一直持有缓存引用
        if avatar_session is not None:
            close = getattr(avatar_session, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.exception("关闭会话资源失败 sessionid=%s", sessionid)
        if sessionid in self.sessions:
            logger.info(f"Removing session {sessionid}")
            self.sessions.pop(sessionid, None)
        self.last_active.pop(sessionid, None)
        self.created_at.pop(sessionid, None)
        self.leases.pop(sessionid, None)
        self.lease_at.pop(sessionid, None)
        self.pending_destroy.discard(sessionid)
        if not self.sessions:
            self.release_gpu_cache()
        if avatar_session is not None:
            sess_opt = getattr(avatar_session, "opt", None)
            if bool(getattr(sess_opt, "preview", False)):
                self.release_preview_resources(getattr(sess_opt, "avatar_id", None))

    @staticmethod
    def release_gpu_cache():
        """会话销毁后把 PyTorch 的 CUDA 缓存还给驱动。

        不调用的话，分配器会跨会话保留大块缓存，反复开关数字人时显存水位只涨不降，
        最终在下一次推理时 OOM（表现为画面卡死在最后一帧）。
        """
        try:
            import torch

            # 注意：不要在这里 gc.collect()。本进程缓存着多套形象的帧数组（每套 ~1GB），
            # 全量 GC 会卡住事件循环数秒，表现为“点开/关闭数字人时页面一顿”。
            # 只把分配器的空闲块还给驱动即可。
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.exception("release_gpu_cache 失败")

    # ─── 会话租约（WS 降级通道专用）──────────────────────────────────
    def lease_session(self, sessionid: str):
        """标记会话被外部（WS 降级通道）占用，期间 WebRTC pc 关闭不销毁该会话。"""
        self.leases[sessionid] = self.leases.get(sessionid, 0) + 1
        self.lease_at[sessionid] = time.time()

    def lease_age(self, sessionid: str) -> float:
        ts = self.lease_at.get(sessionid)
        return time.time() - ts if ts else float('inf')

    def force_release(self, sessionid: str):
        """强制清掉租约（用于 finally 没跑到的泄漏场景）。"""
        self.leases.pop(sessionid, None)
        self.lease_at.pop(sessionid, None)

    def is_leased(self, sessionid: str) -> bool:
        return self.leases.get(sessionid, 0) > 0

    def mark_pending_destroy(self, sessionid: str):
        """pc 关闭时发现会话仍被租用，记录待销毁，待租约释放后再清理。"""
        # 会话已被显式释放（/stop_session、容量回收）时不要再登记，避免 pending_destroy 泄漏
        if self.has_session(sessionid):
            self.pending_destroy.add(sessionid)

    def release_session(self, sessionid: str) -> bool:
        """释放一次租约；返回 True 表示此前有被推迟的销毁需要调用方立刻执行。"""
        cnt = self.leases.get(sessionid, 0)
        if cnt > 1:
            self.leases[sessionid] = cnt - 1
            return False
        self.leases.pop(sessionid, None)
        self.lease_at.pop(sessionid, None)
        if sessionid in self.pending_destroy:
            self.pending_destroy.discard(sessionid)
            return True
        return False

# 单例抛出
session_manager = SessionManager()
