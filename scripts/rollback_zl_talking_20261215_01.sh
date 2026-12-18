#!/usr/bin/env bash
# ============================================================================
# 只回滚 patch-2026.12.15-01 的 zl-talking 改动（保留 web-dist / zl-admin.jar）
#
#   bash rollback_zl_talking_20261215_01.sh --dry-run [--root <安装根>]
#   bash rollback_zl_talking_20261215_01.sh --yes [--root <安装根>] [--no-restart]
#   bash rollback_zl_talking_20261215_01.sh --yes --backup <备份目录> [--root <安装根>]
#
# 备份来源：<root>/backup/patch-2026.12.15-01-<时间>/（fix.sh 安装前备份）
# 只依赖 bash/coreutils/python3/ps 和安装根自带 scripts/ops.sh；不联网。
# ============================================================================
set -u

PKG_ID="patch-2026.12.15-01"
TALK_FILES=(
  "app.py"
  "avatars/base_avatar.py"
  "server/routes.py"
  "server/rtc_manager.py"
  "server/session_manager.py"
)
# patch-2026.12.15-01 安装前（zl-talking 63dd4f7）这 5 个文件的 SHA256
EXPECTED_FILES=(
  "app.py"
  "avatars/base_avatar.py"
  "server/routes.py"
  "server/rtc_manager.py"
  "server/session_manager.py"
)
EXPECTED_SHA=(
  "51496b24b7cd7234f35297ae2c0bea20f9953f9553a1aea40f22c4c39a70889c"
  "f14971b4b227961b17cc7d77a500acac455fb6b1a34d4089c3da748e5f4a3ccf"
  "ac4625eddd0f07e64dacd71c7b76ade3a9435648e67b907a55f0c8f07813886c"
  "f09de86b6d638e37199aa1dc08c15b87a7dded5010b93a3abbffa87a77c95069"
  "e0bfe2ea40d09fb1b3c8296a66e3b4f6611ec6002afd15189fb1f76ee3bfca54"
)
# patch-2026.12.15-01 安装后的文件 SHA256（备份若命中这些值说明不是安装前备份）
PATCHED_SHA=(
  "e842d863e108a50a02bca090f6704bfd1f419160795fd0a19d8ecc68dc54b17a"
  "85821b0b547879bcb7821453964781a90f7fdf61d0702d22c3aa64997d960023"
  "16acf48a123ed6428e010fabd536c8f1339e48bd2897a38e90d19a84380e40a7"
  "08f4fe06b1f0ab9335784aecfbc01d97dfbbd6a2108cf64237ff626f5f7fe9a6"
  "b87ebf9eeebfd1b33d6cbeae61487ed746dbb94cf94c218614f220507cc86f5b"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=""
BACKUP_DIR=""
DRY=0
ASSUME_YES=0
NO_RESTART=0
SAFETY_DIR=""

log()  { printf '[rollback] %s\n' "$*"; }
warn() { printf '[rollback] WARN: %s\n' "$*" >&2; }
die()  { printf '[rollback] ERROR: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="${2:?--root 需要目录}"; shift 2 ;;
    --backup) BACKUP_DIR="${2:?--backup 需要备份目录}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --yes|-y) ASSUME_YES=1; shift ;;
    --no-restart) NO_RESTART=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "未知参数：$1（--help 查看用法）" ;;
  esac
done

# ── 安装根定位 ─────────────────────────────────────────────────────────────
resolve_root() {
  if [ -z "$ROOT" ] && [ -n "${AIHUMAN_ROOT:-}" ]; then
    ROOT="$AIHUMAN_ROOT"
  fi
  if [ -z "$ROOT" ]; then
    local cand
    for cand in "$SCRIPT_DIR/../.." "$SCRIPT_DIR/.."; do
      [ -d "$cand" ] || continue
      if [ -f "$cand/scripts/ops.sh" ] && [ -f "$cand/runtime/conf/aihuman.env" ]; then
        ROOT="$cand"
        break
      fi
    done
  fi
  [ -n "$ROOT" ] || die "未指定安装根，且无法从脚本位置自动探测；请加 --root <安装根>"
  ROOT="$(cd "$ROOT" 2>/dev/null && pwd)" || die "安装根不存在：$ROOT"
  [ -f "$ROOT/scripts/ops.sh" ] || die "安装根缺少 scripts/ops.sh：$ROOT"
  [ -f "$ROOT/runtime/conf/aihuman.env" ] || die "安装根缺少 runtime/conf/aihuman.env：$ROOT"
  [ -d "$ROOT/zl-talking" ] || die "安装根缺少 zl-talking 目录：$ROOT"
  OPS="$ROOT/scripts/ops.sh"
  ENVF="$ROOT/runtime/conf/aihuman.env"
  NGINX_CONF="$ROOT/runtime/conf/nginx.conf"
  DIST="$ROOT/zl-admin/apps/web-antd/dist"
  JAR="$ROOT/zl-ai/zl-admin/target/zl-admin.jar"

  PY="$ROOT/runtime/python/bin/python3.10"
  [ -x "$PY" ] || PY="$ROOT/runtime/venv/talking/bin/python"
  [ -x "$PY" ] || PY="$(command -v python3 2>/dev/null || true)"
  [ -n "$PY" ] || die "找不到 python3"
}

preflight_commands() {
  local c
  for c in bash cp mv rm mkdir sed awk grep tail stat sha256sum date ps; do
    have "$c" || die "缺少命令：$c"
  done
  return 0
}

sha_of() {
  sha256sum "$1" 2>/dev/null | awk '{print $1}'
}

expected_sha_for() {
  local f="$1" i
  for i in "${!EXPECTED_FILES[@]}"; do
    if [ "${EXPECTED_FILES[$i]}" = "$f" ]; then
      printf '%s\n' "${EXPECTED_SHA[$i]}"
      return 0
    fi
  done
  return 1
}

patched_sha_for() {
  local f="$1" i
  for i in "${!EXPECTED_FILES[@]}"; do
    if [ "${EXPECTED_FILES[$i]}" = "$f" ]; then
      printf '%s\n' "${PATCHED_SHA[$i]}"
      return 0
    fi
  done
  return 1
}

find_latest_backup() {
  local base="$ROOT/backup" d best="" f ok
  [ -d "$base" ] || return 1
  for d in "$base"/${PKG_ID}-*; do
    [ -d "$d" ] || continue
    ok=1
    for f in "${TALK_FILES[@]}"; do
      [ -f "$d/zl-talking/$f" ] || { ok=0; break; }
    done
    [ "$ok" = "1" ] || continue
    if [ -z "$best" ] || [[ "$d" > "$best" ]]; then
      best="$d"
    fi
  done
  [ -n "$best" ] || return 1
  printf '%s\n' "$best"
}

resolve_backup() {
  if [ -z "$BACKUP_DIR" ]; then
    BACKUP_DIR="$(find_latest_backup)" || die "未找到 ${PKG_ID} 的 zl-talking 备份（$ROOT/backup/${PKG_ID}-*/zl-talking/）；请用 --backup 指定"
  fi
  BACKUP_DIR="$(cd "$BACKUP_DIR" 2>/dev/null && pwd)" || die "备份目录不存在：$BACKUP_DIR"
  [ -d "$BACKUP_DIR" ] || die "备份目录不存在：$BACKUP_DIR"

  local f st line
  for f in "${TALK_FILES[@]}"; do
    if [ -f "$BACKUP_DIR/zl-talking-files.txt" ]; then
      st=""
      while IFS= read -r line; do
        case "$line" in
          "present $f") st="present"; break ;;
          "absent $f") st="absent"; break ;;
        esac
      done < "$BACKUP_DIR/zl-talking-files.txt"
      [ -n "$st" ] || die "备份清单缺项：$f（$BACKUP_DIR/zl-talking-files.txt）"
      [ "$st" = "present" ] || die "备份清单记录 $f 为 absent，不能执行只回滚恢复：$BACKUP_DIR"
    fi
    [ -f "$BACKUP_DIR/zl-talking/$f" ] || die "备份缺少 zl-talking/$f：$BACKUP_DIR"
  done

  # 校验备份确为安装前版本：拒绝把 12.15-01 已更新文件当备份；
  # 若现场升级前版本比源码 HEAD 更早（如直接基于 12.3），允许按备份清单恢复但给出提示。
  local bad=0 actual want patched
  for f in "${TALK_FILES[@]}"; do
    actual="$(sha_of "$BACKUP_DIR/zl-talking/$f")"
    want="$(expected_sha_for "$f")"
    patched="$(patched_sha_for "$f")"
    if [ "$actual" = "$patched" ]; then
      warn "备份文件与 12.15-01 已安装版本相同，不是安装前备份：zl-talking/$f"
      bad=1
    elif [ "$actual" != "$want" ]; then
      warn "备份 zl-talking/$f 与源码 HEAD(63dd4f7) 哈希不同（可能是现场更早版本），按备份清单继续"
    fi
  done
  [ "$bad" = "0" ] || die "备份校验失败，未做任何改动：$BACKUP_DIR"
  log "备份校验通过：$BACKUP_DIR"
}

# ── 当前状态安全备份 ────────────────────────────────────────────────────────
snapshot_other_components() {
  [ -f "$DIST/index.html" ] && printf 'dist_index=%s\n' "$(sha_of "$DIST/index.html")"
  [ -f "$JAR" ] && printf 'jar=%s\n' "$(sha_of "$JAR")"
}

safety_backup() {
  SAFETY_DIR="$ROOT/backup/zl-talking-rollback-before-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$SAFETY_DIR/zl-talking" || { warn "创建安全备份目录失败：$SAFETY_DIR"; return 1; }
  : > "$SAFETY_DIR/zl-talking-files.txt" || return 1
  local f
  for f in "${TALK_FILES[@]}"; do
    if [ -f "$ROOT/zl-talking/$f" ]; then
      mkdir -p "$SAFETY_DIR/zl-talking/$(dirname "$f")" || return 1
      cp -a "$ROOT/zl-talking/$f" "$SAFETY_DIR/zl-talking/$f" || { warn "备份当前 zl-talking/$f 失败"; return 1; }
      printf 'present %s\n' "$f" >> "$SAFETY_DIR/zl-talking-files.txt"
    else
      printf 'absent %s\n' "$f" >> "$SAFETY_DIR/zl-talking-files.txt"
    fi
  done
  snapshot_other_components > "$SAFETY_DIR/other-components.txt" || true
  log "修改前已备份当前 zl-talking 文件：$SAFETY_DIR"
  return 0
}

# ── 文件替换 / 清理 ─────────────────────────────────────────────────────────
clear_pycache() {
  local f dirs=()
  for f in "${TALK_FILES[@]}"; do
    dirs+=("$ROOT/zl-talking/$(dirname "$f")")
  done
  local d
  for d in "${dirs[@]}"; do
    rm -rf "$d/__pycache__" 2>/dev/null || true
  done
}

apply_files_from() {
  local src="$1" f tmp
  for f in "${TALK_FILES[@]}"; do
    [ -f "$src/zl-talking/$f" ] || { warn "缺少恢复源：$src/zl-talking/$f"; return 1; }
    mkdir -p "$ROOT/zl-talking/$(dirname "$f")" || { warn "创建目录失败：zl-talking/$(dirname "$f")"; return 1; }
    tmp="$ROOT/zl-talking/$f.rollback.$$"
    cp -a "$src/zl-talking/$f" "$tmp" || { warn "复制 $f 失败"; rm -f "$tmp"; return 1; }
    mv "$tmp" "$ROOT/zl-talking/$f" || { warn "替换 $f 失败"; rm -f "$tmp"; return 1; }
  done
  clear_pycache
  return 0
}

verify_files_match() {
  local src="$1" f
  for f in "${TALK_FILES[@]}"; do
    cmp -s "$src/zl-talking/$f" "$ROOT/zl-talking/$f" || { warn "恢复后 zl-talking/$f 与 $src 不一致"; return 1; }
  done
  return 0
}

py_compile_files() {
  local f
  for f in "${TALK_FILES[@]}"; do
    "$PY" -m py_compile "$ROOT/zl-talking/$f" || { warn "py_compile 失败：zl-talking/$f"; return 1; }
  done
  return 0
}

talk_running() {
  local pf="$ROOT/runtime/run/zl-talking.pid" pid
  if [ -f "$pf" ]; then
    pid="$(cat "$pf" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  ps -eo args= 2>/dev/null | grep -q "[r]un_talking.sh.*app.py" && return 0
  return 1
}

stop_talk() {
  [ "$NO_RESTART" = "1" ] && return 0
  bash "$OPS" stop zl-talking >/dev/null 2>&1 || true
}

start_talk() {
  [ "$NO_RESTART" = "1" ] && { log "已指定 --no-restart，跳过服务重启"; return 0; }
  bash "$OPS" start zl-talking || return 1
  return 0
}

log_size() {
  local lf="$ROOT/logs/zl-talking/zl-talking.log"
  [ -f "$lf" ] && stat -c %s "$lf" 2>/dev/null || echo 0
}

check_new_log() {
  local before="$1" lf="$ROOT/logs/zl-talking/zl-talking.log"
  [ -f "$lf" ] || return 0
  local new
  new="$("$PY" - "$lf" "$before" <<'PY'
import sys
path, off = sys.argv[1], int(sys.argv[2] or 0)
with open(path, 'rb') as f:
    f.seek(off)
    data = f.read().decode('utf-8', 'replace')
print(data[-200000:])
PY
)"
  if printf '%s' "$new" | grep -Eq "Traceback|ImportError|ModuleNotFoundError"; then
    warn "zl-talking 新日志中出现异常："
    printf '%s' "$new" | grep -E "Traceback|ImportError|ModuleNotFoundError" | tail -n 5 | sed 's/^/    /' >&2
    return 1
  fi
  return 0
}

verify_other_unchanged() {
  local before="$SAFETY_DIR/other-components.txt" f want now
  [ -f "$before" ] || return 0
  for key in dist_index jar; do
    want="$(awk -F= -v k="$key" '$1 == k {print $2}' "$before" | tail -n 1)"
    [ -n "$want" ] || continue
    if [ "$key" = "dist_index" ]; then
      [ -f "$DIST/index.html" ] || { warn "回滚后 web-dist/index.html 丢失"; return 1; }
      now="$(sha_of "$DIST/index.html")"
    else
      [ -f "$JAR" ] || { warn "回滚后 zl-admin.jar 丢失"; return 1; }
      now="$(sha_of "$JAR")"
    fi
    [ "$now" = "$want" ] || { warn "回滚过程意外改动了 $key（$want -> $now）"; return 1; }
  done
  return 0
}

verify_after_apply() {
  verify_files_match "$BACKUP_DIR" || return 1
  py_compile_files || return 1
  if [ "$NO_RESTART" != "1" ]; then
    talk_running || { warn "zl-talking 进程未运行"; return 1; }
  fi
  verify_other_unchanged || return 1
  return 0
}

auto_recover() {
  warn "回滚失败，尝试恢复修改前的 zl-talking 文件：$SAFETY_DIR"
  if [ -z "$SAFETY_DIR" ] || [ ! -d "$SAFETY_DIR/zl-talking" ]; then
    warn "安全备份不存在，无法自动恢复；请人工检查：$BACKUP_DIR"
    return 1
  fi
  stop_talk || true
  apply_files_from "$SAFETY_DIR" || { warn "自动恢复复制失败，请人工从 $SAFETY_DIR 恢复"; return 1; }
  if [ "$NO_RESTART" != "1" ]; then
    bash "$OPS" start zl-talking >/dev/null 2>&1 || { warn "自动恢复后 zl-talking 启动失败，请人工处理：$SAFETY_DIR"; return 1; }
  fi
  verify_files_match "$SAFETY_DIR" || { warn "自动恢复后文件校验失败，请人工处理：$SAFETY_DIR"; return 1; }
  log "已自动恢复修改前的 zl-talking 文件：$SAFETY_DIR"
  return 0
}

# ── main ───────────────────────────────────────────────────────────────────
preflight_commands
resolve_root
log "安装根：$ROOT"
resolve_backup

if [ "$DRY" = "1" ]; then
  log "dry-run：将从 $BACKUP_DIR 恢复以下 zl-talking 文件（保留 web-dist / zl-admin.jar / runtime/conf）："
  for f in "${TALK_FILES[@]}"; do
    log "  $f  (backup sha=$(sha_of "$BACKUP_DIR/zl-talking/$f"))"
  done
  if [ "$NO_RESTART" = "1" ]; then
    log "  --no-restart：不启停 zl-talking"
  else
    log "  停 zl-talking -> 替换 5 文件并清理 __pycache__ -> 启动 zl-talking -> 校验文件/py_compile/进程/日志"
  fi
  log "  dry-run 未修改任何文件，未启停服务"
  exit 0
fi

if [ "$ASSUME_YES" != "1" ]; then
  printf '[rollback] 确认只回滚 zl-talking（%s）到 %s？[y/N] ' "$PKG_ID" "$BACKUP_DIR"
  read -r ans
  case "$ans" in y|Y|yes|YES) ;; *) log "已取消"; exit 0 ;; esac
fi

safety_backup || die "备份当前 zl-talking 文件失败，未做任何改动"

log_before="$(log_size)"
stop_talk
if ! apply_files_from "$BACKUP_DIR"; then
  warn "替换 zl-talking 文件失败"
  auto_recover || exit 1
  exit 1
fi

if ! start_talk; then
  warn "启动 zl-talking 失败"
  auto_recover || exit 1
  exit 1
fi

if ! check_new_log "$log_before"; then
  auto_recover || exit 1
  exit 1
fi

if ! verify_after_apply; then
  auto_recover || exit 1
  exit 1
fi

log "回滚校验通过：zl-talking 已恢复到 ${PKG_ID} 安装前版本"
log "恢复来源：$BACKUP_DIR"
log "修改前安全备份：$SAFETY_DIR"
log "未改动 web-dist / zl-admin.jar / runtime/conf / 数据库 / 形象 / 模型"
exit 0
