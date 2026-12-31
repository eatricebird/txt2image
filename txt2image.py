#!/usr/bin/env python3
"""txt2image —— 调用智谱 GLM-Image 模型文生图，并把生成的图片下载到本地。

用法：
    python txt2image.py                # 按 config.toml / prompts.toml 批量生图
    python txt2image.py --dry-run      # 只校验配置并打印计划，不调用接口、不花钱
    python txt2image.py --only cat     # 只运行 name 或输出文件名匹配 cat 的条目

配置说明见 README.md。
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import json
import logging
import os
import re
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

try:
    import httpx
    from zai import ZhipuAiClient
    from zai.core import APIStatusError, APITimeoutError, ZaiError
except ImportError:
    sys.stderr.write("缺少依赖：请先运行  pip install -r requirements.txt\n")
    raise SystemExit(2) from None

USER_AGENT = "txt2image/1.0"

# --------------------------------------------------------------------------- #
# 模型规则与常量
# --------------------------------------------------------------------------- #

MODELS: dict[str, dict] = {
    "glm-image": dict(multiple=32, max_pixels=2 ** 22, lo=512, hi=2048,
                      max_prompt=1000, qualities=("hd",)),
    "cogview-4-250304": dict(multiple=16, max_pixels=2 ** 21, lo=512, hi=2048,
                             max_prompt=None, qualities=("hd", "standard")),
    "cogview-4": dict(multiple=16, max_pixels=2 ** 21, lo=512, hi=2048,
                      max_prompt=None, qualities=("hd", "standard")),
    "cogview-3-flash": dict(multiple=16, max_pixels=2 ** 21, lo=512, hi=2048,
                            max_prompt=None, qualities=("hd", "standard")),
}

AUTH_CODES = {"1000", "1001", "1003", "1005"}
QUOTA_CODES = {"1113", "1308", "1310", "1316", "1317", "1318", "1319", "1320", "1321"}

CONFIG_KEYS = {"key_file", "prompts_file", "output_dir", "model", "size", "quality",
               "watermark_enabled", "overwrite", "timeout_seconds", "retries", "proxy"}
PROMPT_ENTRY_KEYS = {"name", "prompt", "prompt_file", "output", "size"}

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
FMT_EXT = {"png": ".png", "jpeg": ".jpg", "webp": ".webp", "gif": ".gif",
           "bmp": ".bmp", "tiff": ".tif"}
ILLEGAL_RE = re.compile(r'[<>:"|?*\x00-\x1f]')
SIZE_RE = re.compile(r"^(\d+)x(\d+)$")
KEY_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*[=:]\s*(.+)$")
KEY_CHAR_RE = re.compile(r"^[\x21-\x7e]+$")
PLACEHOLDER_MARKERS = ("YOUR_API_KEY", "PASTE_", "在此填入", "你的密钥")

LOG = logging.getLogger("txt2image")


# --------------------------------------------------------------------------- #
# 异常与数据结构
# --------------------------------------------------------------------------- #

class ConfigError(Exception):
    """配置/校验错误 → 退出码 2。"""


class ApiError(Exception):
    def __init__(self, message: str, *, status: int | None = None,
                 code: str | None = None, fatal: bool = False):
        super().__init__(message)
        self.status = status
        self.code = code
        self.fatal = fatal


class DownloadError(Exception):
    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class Config:
    key_file: Path
    prompts_file: Path
    output_dir: Path
    base_dir: Path
    model: str
    size: tuple[int, int]
    quality: str
    watermark_enabled: bool
    overwrite: bool
    retries: int
    timeout: int
    proxy: str | None


@dataclass(frozen=True)
class ImageTask:
    index: int
    name: str | None
    prompt: str
    output: Path
    size: tuple[int, int]
    model: str
    source: str

    @property
    def label(self) -> str:
        return f"[#{self.index} {self.name}]" if self.name else f"[#{self.index}]"


@dataclass
class TaskResult:
    task: ImageTask
    status: str  # ok | skipped | failed | cancelled
    detail: str = ""
    saved_to: Path | None = None
    fmt: str | None = None
    nbytes: int = 0
    elapsed: float = 0.0
    fatal: bool = False


# --------------------------------------------------------------------------- #
# 纯函数（校验/解析）
# --------------------------------------------------------------------------- #

def normalize_size(s: str) -> tuple[int, int]:
    """把 '1280x1280' / '1280×1280' / '1280X1280' / '1280*1280' 归一为 (w, h)。"""
    if not isinstance(s, str):
        raise ConfigError(f"分辨率必须是字符串，收到 {type(s).__name__}")
    t = s.strip().replace("×", "x").replace("X", "x").replace("*", "x")
    m = SIZE_RE.match(t)
    if not m:
        raise ConfigError(f"分辨率格式不合法：{s!r}（应为 宽x高，如 1280x1280）")
    return int(m.group(1)), int(m.group(2))


def validate_size(model: str, w: int, h: int) -> list[str]:
    """硬性规则（倍数、像素上限）抛 ConfigError；推荐范围之外返回警告文本。"""
    rules = MODELS[model]
    mult = rules["multiple"]
    if w % mult or h % mult:
        raise ConfigError(
            f"分辨率 {w}x{h} 不合法：{model} 要求宽和高均为 {mult} 的整数倍")
    if w * h > rules["max_pixels"]:
        raise ConfigError(
            f"分辨率 {w}x{h} 不合法：像素总数 {w * h} 超过 {model} 上限 {rules['max_pixels']}")
    warnings: list[str] = []
    if not (rules["lo"] <= w <= rules["hi"] and rules["lo"] <= h <= rules["hi"]):
        warnings.append(
            f"分辨率 {w}x{h} 超出推荐范围 {rules['lo']}–{rules['hi']}，接口可能拒绝该参数")
    return warnings


def validate_prompt(model: str, text: str, source: str) -> str:
    """去除首尾空白后校验长度限制，返回清洗后的提示词。"""
    t = text.strip()
    if not t:
        raise ConfigError(f"{source}：提示词为空")
    limit = MODELS[model]["max_prompt"]
    if limit and len(t) > limit:
        raise ConfigError(f"{source}：提示词 {len(t)} 字符，超过 {model} 上限 {limit} 字符")
    return t


def sanitize_output_path(output: str, output_dir: Path,
                         source: str) -> tuple[Path, list[str]]:
    """校验并解析输出路径，返回 (绝对路径, 警告列表)。"""
    warnings: list[str] = []
    if not isinstance(output, str) or not output.strip():
        raise ConfigError(f"{source}：output 不能为空")
    p = Path(output.strip())
    if not p.is_absolute() and (p.drive or p.anchor):
        raise ConfigError(
            f"{source}：output {output!r} 是驱动器相对/根相对路径，"
            "请用纯相对路径（如 posters/x.png）或完整绝对路径")
    comps = list(p.parts)
    if p.anchor and comps and comps[0] == p.anchor:
        comps = comps[1:]
    isreserved = getattr(os.path, "isreserved", None)
    for comp in comps:
        if comp == "..":
            raise ConfigError(f"{source}：output 不允许包含 ..（{output!r}）")
        if any(ord(c) < 32 for c in comp):
            raise ConfigError(
                f"{source}：output 含换行或控制字符 {output!r} —— "
                '是否在 TOML 双引号字符串里写了 Windows 路径（如 "C:\\new\\cat.png"，'
                "\\n 会变成换行）？请改用单引号字符串 'C:\\dir\\x.png' 或正斜杠")
        bad = ILLEGAL_RE.search(comp)
        if bad:
            raise ConfigError(
                f"{source}：output 含 Windows 不允许的字符 {bad.group(0)!r}：{output!r}")
        if comp != comp.rstrip(" ."):
            raise ConfigError(
                f"{source}：output 的路径段 {comp!r} 以点或空格结尾"
                f"（Windows 会静默剥掉它们）：{output!r}")
        if isreserved is not None and isreserved(comp):
            raise ConfigError(f"{source}：output 使用了 Windows 保留名 {comp!r}：{output!r}")
    full = p if p.is_absolute() else output_dir / p
    if full.suffix == "":
        full = full.with_suffix(".png")
    elif full.suffix.lower() not in ALLOWED_EXTS:
        raise ConfigError(
            f"{source}：output 扩展名 {full.suffix!r} 不支持，"
            f"允许：{', '.join(sorted(ALLOWED_EXTS))}")
    if len(str(full)) > 240:
        warnings.append(f"输出路径过长（{len(str(full))} 字符），"
                        f"Windows 默认上限 260，可能保存失败：{full}")
    return full, warnings


def detect_image_format(head: bytes) -> str | None:
    """根据文件头魔数判断图片格式。"""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"GIF87a") or head.startswith(b"GIF89a"):
        return "gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"BM"):
        return "bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    return None


def extract_api_error(e: APIStatusError) -> tuple[int | None, str | None, str]:
    """从 SDK 异常中提取 (HTTP 状态码, 业务错误码, 消息)。"""
    status = getattr(e, "status_code", None)
    response = getattr(e, "response", None)
    text = ""
    if response is not None:
        try:
            text = response.text or ""
        except Exception:
            text = ""
    code: str | None = None
    message = ""
    if text:
        try:
            obj = json.loads(text)
            err = obj.get("error") if isinstance(obj, dict) else None
            if isinstance(err, dict):
                code = str(err["code"]) if err.get("code") is not None else None
                message = str(err.get("message") or "")
        except ValueError:
            message = ""
    if not message:
        message = (str(e) or text or "")[:200]
    return status, code, message


def describe_api_error(status: int | None, code: str | None,
                       message: str) -> ApiError:
    """按状态码/业务码给出中文处置建议，并标记账号级（fatal）错误。"""
    code_s = str(code) if code is not None else ""
    prefix = f"HTTP {status}" + (f" [{code}]" if code else "")
    base = message or "（接口未返回错误详情）"
    if status == 401 or code_s in AUTH_CODES:
        return ApiError(f"{prefix} {base} —— 鉴权失败：请检查 api_key.txt 中的密钥"
                        "是否正确、完整、未过期", status=status, code=code, fatal=True)
    if status == 403 or code_s == "1220":
        return ApiError(f"{prefix} {base} —— 账号无权限访问该模型",
                        status=status, code=code, fatal=True)
    if status == 429 and code_s in QUOTA_CODES:
        return ApiError(f"{prefix} {base} —— 余额不足或配额已用尽，请检查账户",
                        status=status, code=code, fatal=True)
    if status == 429:
        return ApiError(f"{prefix} {base} —— 限流或模型繁忙（SDK 已自动重试仍失败）："
                        "请稍后再试或降低 --workers", status=status, code=code)
    if code_s == "1261":
        return ApiError(f"{prefix} {base} —— 提示词超长（glm-image 最长 1000 字符）",
                        status=status, code=code)
    if code_s == "1301":
        return ApiError(f"{prefix} {base} —— 提示词触发内容安全审核，请调整措辞",
                        status=status, code=code)
    if code_s == "1211":
        return ApiError(f"{prefix} {base} —— 模型名不存在，请检查 config.toml 的 model",
                        status=status, code=code)
    if code_s in {"1210", "1214"}:
        return ApiError(f"{prefix} {base} —— 参数错误：请检查 size / quality 是否符合模型规则",
                        status=status, code=code)
    if status == 407:
        return ApiError(f"{prefix} {base} —— 代理要求认证，请检查 proxy 配置",
                        status=status, code=code)
    if status is not None and status >= 500:
        return ApiError(f"{prefix} {base} —— 服务端错误（SDK 已自动重试）",
                        status=status, code=code)
    return ApiError(f"{prefix} {base}", status=status, code=code)


# --------------------------------------------------------------------------- #
# TOML / 配置 / 密钥加载
# --------------------------------------------------------------------------- #

def read_toml(path: Path) -> dict:
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise ConfigError(f"无法读取 {path}：{e.strerror or e}") from None
    try:
        text = raw.decode("utf-8-sig")  # 容忍记事本写入的 BOM（tomllib 自身会报错）
    except UnicodeDecodeError:
        raise ConfigError(f"{path} 不是 UTF-8 编码，请另存为 UTF-8") from None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} TOML 解析错误：{e}") from None


def check_unknown_keys(d: dict, allowed: set[str], where: str) -> None:
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise ConfigError(
            f"{where}：未知配置项 {', '.join(unknown)}"
            f"（允许：{', '.join(sorted(allowed))}）")


def load_config(path: Path) -> Config:
    data = read_toml(path)
    check_unknown_keys(data, CONFIG_KEYS, str(path))
    base_dir = path.resolve().parent

    def _resolve(key: str, default: str) -> Path:
        v = data.get(key, default)
        if not isinstance(v, str) or not v.strip():
            raise ConfigError(f"{path}：{key} 必须是非空字符串")
        p = Path(v.strip())
        return p if p.is_absolute() else (base_dir / p).resolve()

    key_file = _resolve("key_file", "api_key.txt")
    prompts_file = _resolve("prompts_file", "prompts.toml")
    output_dir = _resolve("output_dir", "output")

    model = data.get("model", "glm-image")
    if not isinstance(model, str) or model not in MODELS:
        raise ConfigError(f"{path}：model 必须是 {' / '.join(MODELS)} 之一，收到 {model!r}")

    size_spec = data.get("size", "1280x1280")
    try:
        w, h = normalize_size(size_spec)
        validate_size(model, w, h)
    except ConfigError as e:
        raise ConfigError(f"{path}：{e}") from None

    quality = data.get("quality", "hd")
    if not isinstance(quality, str) or quality.lower() not in MODELS[model]["qualities"]:
        raise ConfigError(
            f"{path}：quality 对模型 {model} 只能是 "
            f"{'/'.join(MODELS[model]['qualities'])}，收到 {quality!r}")
    quality = quality.lower()

    watermark_enabled = data.get("watermark_enabled", True)
    if not isinstance(watermark_enabled, bool):
        raise ConfigError(f"{path}：watermark_enabled 必须是 true/false")

    overwrite = data.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ConfigError(f"{path}：overwrite 必须是 true/false")

    timeout = data.get("timeout_seconds", 180)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 10 <= timeout <= 600:
        raise ConfigError(f"{path}：timeout_seconds 必须是 10–600 的整数")

    retries = data.get("retries", 3)
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 10:
        raise ConfigError(f"{path}：retries 必须是 0–10 的整数")

    proxy = data.get("proxy", None)
    if proxy is not None:
        if not isinstance(proxy, str) or not proxy.strip():
            raise ConfigError(f"{path}：proxy 必须是非空字符串或直接省略")
        proxy = proxy.strip()

    return Config(key_file=key_file, prompts_file=prompts_file, output_dir=output_dir,
                  base_dir=base_dir, model=model, size=(w, h), quality=quality,
                  watermark_enabled=watermark_enabled, overwrite=overwrite,
                  retries=retries, timeout=timeout, proxy=proxy)


def load_prompts(path: Path, cfg: Config) -> tuple[list[ImageTask], list[str]]:
    """解析 prompts.toml，返回 (任务列表, 警告列表)。"""
    data = read_toml(path)
    entries = data.get("image")
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{path}：没有找到任何 [[image]] 条目，请至少添加一条")
    tasks: list[ImageTask] = []
    warnings: list[str] = []
    seen_outputs: dict[str, int] = {}
    seen_names: dict[str, int] = {}
    for i, entry in enumerate(entries, 1):
        source = f"{path.name} 第 {i} 条 [image]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{source}：条目必须写成 [[image]] 表")
        check_unknown_keys(entry, PROMPT_ENTRY_KEYS, source)

        has_prompt = isinstance(entry.get("prompt"), str) and entry.get("prompt").strip()
        has_pfile = isinstance(entry.get("prompt_file"), str) and entry.get("prompt_file").strip()
        if has_prompt and has_pfile:
            raise ConfigError(f"{source}：prompt 与 prompt_file 只能二选一")
        if has_prompt:
            raw_prompt = entry["prompt"]
        elif has_pfile:
            pf = Path(entry["prompt_file"])
            if not pf.is_absolute():
                pf = path.resolve().parent / pf
            try:
                raw_prompt = pf.read_text(encoding="utf-8-sig")
            except OSError as e:
                raise ConfigError(
                    f"{source}：无法读取 prompt_file {pf}：{e.strerror or e}") from None
            except UnicodeDecodeError:
                raise ConfigError(f"{source}：prompt_file {pf} 不是 UTF-8 编码") from None
        else:
            raise ConfigError(f"{source}：缺少提示词，请填写 prompt 或 prompt_file")
        prompt = validate_prompt(cfg.model, raw_prompt, source)

        out_raw = entry.get("output")
        if out_raw is None:
            raise ConfigError(f"{source}：缺少 output（输出路径/文件名）")
        out_path, path_warns = sanitize_output_path(out_raw, cfg.output_dir, source)
        warnings.extend(path_warns)
        out_key = str(out_path).lower()
        if out_key in seen_outputs:
            raise ConfigError(
                f"{source}：output {out_raw!r} 与第 {seen_outputs[out_key]} 条重复")
        seen_outputs[out_key] = i

        name = entry.get("name")
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise ConfigError(f"{source}：name 若填写必须是非空字符串")
            name = name.strip()
            if name.lower() in seen_names:
                raise ConfigError(
                    f"{source}：name {name!r} 与第 {seen_names[name.lower()]} 条重复，"
                    "--only 将无法区分，请改名")
            seen_names[name.lower()] = i

        size_spec = entry.get("size")
        try:
            if size_spec is None:
                w, h = cfg.size
            else:
                if not isinstance(size_spec, str):
                    raise ConfigError("size 必须是字符串")
                w, h = normalize_size(size_spec)
            size_warns = validate_size(cfg.model, w, h)
        except ConfigError as e:
            raise ConfigError(f"{source}：{e}") from None
        warnings.extend(f"{source}：{m}" for m in size_warns)

        tasks.append(ImageTask(index=i, name=name, prompt=prompt, output=out_path,
                               size=(w, h), model=cfg.model, source=source))
    return tasks, warnings


def load_api_key(path: Path) -> str:
    """从密钥文件读取 API Key：容忍 BOM/CRLF/引号/KEY=value 格式，拒绝占位内容。"""
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise ConfigError(f"无法读取密钥文件 {path}：{e.strerror or e}") from None
    text = None
    for enc in ("utf-8-sig", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ConfigError(f"密钥文件 {path} 不是 UTF-8/GBK 文本，无法读取")
    key = ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = KEY_LINE_RE.match(line)
        candidate = m.group(1) if m else line
        key = candidate.strip().strip("\"'").strip()
        break
    if not key:
        raise ConfigError(f"密钥文件 {path} 为空，请填入 API Key")
    if not KEY_CHAR_RE.match(key) or any(mk.upper() in key.upper()
                                         for mk in PLACEHOLDER_MARKERS):
        raise ConfigError(
            f"{path} 仍是占位内容或格式不正确，请填入真实的智谱 API Key"
            "（获取地址：https://bigmodel.cn/usercenter/proj-mgmt/apikeys）")
    if "." not in key:
        LOG.warning("密钥格式看起来不像智谱 API Key（通常形如 id.secret），仍将继续")
    return key


# --------------------------------------------------------------------------- #
# 运行环境设置
# --------------------------------------------------------------------------- #

def setup_stdio() -> None:
    """输出重定向到管道/文件时 Python 默认用 ANSI 代码页（GBK），统一改为 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        stream=sys.stdout, force=True,
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S",
    )


# --------------------------------------------------------------------------- #
# 生图（zai-sdk）
# --------------------------------------------------------------------------- #

def build_client(cfg: Config, key: str) -> tuple[ZhipuAiClient, httpx.Client | None]:
    """创建 SDK 客户端；返回 (client, 自建的 httpx.Client 或 None) 以便结束时关闭。"""
    owned: httpx.Client | None = None
    http_client = None
    if cfg.proxy:
        owned = httpx.Client(proxy=cfg.proxy, timeout=cfg.timeout)
        http_client = owned
    client = ZhipuAiClient(
        api_key=key, max_retries=cfg.retries,
        timeout=httpx.Timeout(cfg.timeout, connect=8.0),
        http_client=http_client,
    )
    return client, owned


def generate_image(client: ZhipuAiClient, task: ImageTask, cfg: Config) -> str:
    """调用生图接口，返回图片 URL；失败抛 ApiError。"""
    w, h = task.size
    try:
        resp = client.images.generations(
            prompt=task.prompt, model=task.model, size=f"{w}x{h}",
            quality=cfg.quality, watermark_enabled=cfg.watermark_enabled,
        )
    except APITimeoutError as e:
        raise ApiError(f"请求超时（超过 {cfg.timeout} 秒）——"
                       "可调大 config.toml 的 timeout_seconds 后重试") from e
    except APIStatusError as e:
        status, code, message = extract_api_error(e)
        raise describe_api_error(status, code, message) from e
    except ZaiError as e:  # 连接错误、响应校验失败等（APIConnectionError 未公开导出）
        raise ApiError(f"网络/SDK 错误：{e}") from e
    data = getattr(resp, "data", None) or []
    url = data[0].url if data and getattr(data[0], "url", None) else None
    if not url:
        raise ApiError("接口返回成功但未包含图片 URL（data 为空）")
    cf = (getattr(resp, "model_extra", None) or {}).get("content_filter")
    if cf:
        try:
            severe = any(isinstance(item, dict) and item.get("level") == 0 for item in cf)
        except Exception:
            severe = False
        LOG.warning("%s 内容安全标记：%s%s", task.label,
                    json.dumps(cf, ensure_ascii=False),
                    "（命中严重级别，图片可能被拦截）" if severe else "")
    return url


# --------------------------------------------------------------------------- #
# 下载与落盘（httpx；下载重试免费，与生图重试分离）
# --------------------------------------------------------------------------- #

def _download_once(url: str, part: Path, cfg: Config) -> tuple[int, str]:
    with httpx.Client(timeout=cfg.timeout, follow_redirects=True, proxy=cfg.proxy,
                      headers={"User-Agent": USER_AGENT}) as dl:
        with dl.stream("GET", url) as resp:
            if resp.status_code >= 400:
                raise DownloadError(f"下载失败：HTTP {resp.status_code}",
                                    retryable=resp.status_code >= 500)
            total = 0
            head = b""
            fmt: str | None = None
            try:
                part.parent.mkdir(parents=True, exist_ok=True)
                with open(part, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=64 * 1024):
                        if not head:
                            head = chunk[:16]
                            fmt = detect_image_format(head)
                        f.write(chunk)
                        total += len(chunk)
            except OSError as e:
                raise DownloadError(f"写入文件失败：{part}（{e}）") from e
    if total == 0:
        raise DownloadError("下载内容为空")
    if fmt is None:
        raise DownloadError(f"下载到的内容不是可识别的图片（前 16 字节：{head!r}）")
    return total, fmt


def download_image(url: str, dest: Path, cfg: Config, retries: int = 3) -> tuple[int, str]:
    """下载图片到 dest 同名 .part 文件，返回 (字节数, 格式)。失败不留 .part。"""
    part = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return _download_once(url, part, cfg)
        except DownloadError as e:
            last_err = e
            part.unlink(missing_ok=True)
            if not e.retryable or attempt == retries:
                raise
        except httpx.TransportError as e:
            last_err = e
            part.unlink(missing_ok=True)
            if attempt == retries:
                raise DownloadError(f"下载失败（已重试 {retries} 次）：{e}") from e
        LOG.warning("下载失败（%s），%d 秒后重试（第 %d/%d 次）",
                    last_err, attempt, attempt + 1, retries)
        time.sleep(attempt)  # 1s, 2s, 3s
    raise DownloadError(f"下载失败：{last_err}")  # 理论上不可达


def _load_pillow():
    try:
        from PIL import Image
        return Image
    except ImportError:
        return None


def _replace_with_retry(part: Path, dest: Path, attempts: int = 3) -> None:
    """os.replace；短暂重试以避开 Defender/索引器对刚写入文件的占用。"""
    for i in range(attempts):
        try:
            os.replace(part, dest)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.3)


def _rename_fallback(part: Path, dest: Path, fmt: str, overwrite: bool,
                     label: str) -> Path:
    """未安装 Pillow 或转换失败时，按真实格式改扩展名保存。"""
    actual = dest.with_suffix(FMT_EXT[fmt])
    if not overwrite and actual.exists():
        raise DownloadError(
            f"实际保存路径 {actual} 已存在（未开启 overwrite），"
            "且无法转换到目标格式；可开启 --overwrite 或安装 pillow")
    try:
        _replace_with_retry(part, actual)
    except PermissionError:
        raise DownloadError(f"目标文件被占用或无权限：{actual}") from None
    LOG.warning("%s 未安装 Pillow，无法转换为 %s，已保存为 %s",
                label, dest.suffix or "(无扩展名)", actual)
    return actual


def finalize_image(part: Path, dest: Path, fmt: str, overwrite: bool,
                   label: str) -> Path:
    """把 .part 文件落到最终路径；扩展名与实际格式不符时用 Pillow 转换。"""
    ext = FMT_EXT[fmt]
    dest_ext = dest.suffix.lower()
    matches = (dest_ext == ext
               or (fmt == "jpeg" and dest_ext in (".jpg", ".jpeg"))
               or (fmt == "tiff" and dest_ext in (".tif", ".tiff")))
    if matches:
        try:
            _replace_with_retry(part, dest)
        except PermissionError:
            raise DownloadError(
                f"目标文件被占用或无权限：{dest}"
                "（请关闭正在查看该图片的程序后重试）") from None
        return dest
    Image = _load_pillow()
    if Image is None:
        return _rename_fallback(part, dest, fmt, overwrite, label)
    try:
        img = Image.open(part)
        try:
            if dest_ext in (".jpg", ".jpeg") and img.mode != "RGB":
                converted = img.convert("RGB")
                converted.save(dest, "JPEG", quality=95)
                converted.close()
            else:
                img.save(dest)
        finally:
            img.close()
    except (KeyError, ValueError, OSError):
        return _rename_fallback(part, dest, fmt, overwrite, label)
    part.unlink(missing_ok=True)
    LOG.warning("%s 服务器返回 %s，但目标扩展名为 %s，已用 Pillow 转换保存",
                label, fmt.upper(), dest_ext or "(无扩展名)")
    return dest


# --------------------------------------------------------------------------- #
# 任务执行
# --------------------------------------------------------------------------- #

def run_task(task: ImageTask, cfg: Config, client: ZhipuAiClient) -> TaskResult:
    started = time.monotonic()

    def fail(detail: str, *, fatal: bool = False) -> TaskResult:
        return TaskResult(task=task, status="failed", detail=detail, fatal=fatal,
                          elapsed=time.monotonic() - started)

    dest = task.output
    if dest.is_dir():
        return fail(f"输出路径是一个目录：{dest}")
    if not cfg.overwrite and dest.exists():
        return TaskResult(task=task, status="skipped", detail="已存在",
                          elapsed=time.monotonic() - started)
    w, h = task.size
    LOG.info("%s 开始生成（%dx%d，%s）", task.label, w, h, task.model)
    url: str | None = None
    try:
        url = generate_image(client, task, cfg)
        nbytes, fmt = download_image(url, dest, cfg)
        part = dest.with_name(dest.name + ".part")
        saved = finalize_image(part, dest, fmt, cfg.overwrite, task.label)
        return TaskResult(task=task, status="ok", saved_to=saved, fmt=fmt,
                          nbytes=nbytes, elapsed=time.monotonic() - started)
    except ApiError as e:
        return fail(str(e), fatal=e.fatal)
    except (DownloadError, OSError) as e:
        msg = str(e)
        if url:
            msg += f"；图片链接（30 天内有效，可手动下载）：{url}"
        return fail(msg)


def _log_result(done: int, total: int, res: TaskResult) -> None:
    label = res.task.label
    if res.status == "ok":
        LOG.info("[%d/%d] %s 完成：%s（%s，%.0f KB，%.0f 秒）", done, total, label,
                 res.saved_to, (res.fmt or "?").upper(), res.nbytes / 1024, res.elapsed)
    elif res.status == "skipped":
        LOG.info("[%d/%d] %s 跳过：已存在（--overwrite 可覆盖）", done, total, label)
    elif res.status == "cancelled":
        LOG.warning("[%d/%d] %s 已取消：%s", done, total, label, res.detail)
    else:
        LOG.error("[%d/%d] %s 失败：%s", done, total, label, res.detail)


def run_all(tasks: list[ImageTask], cfg: Config, client: ZhipuAiClient,
            workers: int) -> list[TaskResult]:
    results: list[TaskResult] = []
    total = len(tasks)
    executor = ThreadPoolExecutor(max_workers=max(1, min(workers, total)),
                                  thread_name_prefix="task")
    futures = {executor.submit(run_task, t, cfg, client): t for t in tasks}
    fatal_hit = False
    done = 0
    try:
        for fut in as_completed(futures):
            task = futures[fut]
            if fut.cancelled():
                res = TaskResult(task=task, status="cancelled", detail="因账号级错误被取消")
            else:
                try:
                    res = fut.result()
                except Exception as e:  # worker 内部意外崩溃
                    res = TaskResult(task=task, status="failed", detail=f"内部错误：{e!r}")
            results.append(res)
            done += 1
            _log_result(done, total, res)
            if res.fatal and not fatal_hit:
                fatal_hit = True
                n_cancelled = sum(1 for f2 in futures if f2.cancel())
                if n_cancelled:
                    LOG.warning("账号级错误（鉴权/配额），已取消 %d 个未开始的任务",
                                n_cancelled)
    except KeyboardInterrupt:
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    executor.shutdown(wait=True)
    return results


def summarize(results: list[TaskResult], cfg: Config, started: float) -> int:
    ok = sum(r.status == "ok" for r in results)
    skipped = sum(r.status == "skipped" for r in results)
    failed = sum(r.status == "failed" for r in results)
    cancelled = sum(r.status == "cancelled" for r in results)
    elapsed = time.monotonic() - started
    LOG.info("结束：%d 成功 / %d 跳过 / %d 失败 / %d 取消，用时 %.0f 秒",
             ok, skipped, failed, cancelled, elapsed)
    for r in results:
        if r.status == "failed":
            LOG.error("%s 失败：%s", r.task.label, r.detail)
    if ok and cfg.model == "glm-image":
        LOG.info("本次消耗约 %.1f 元（按 glm-image 0.1 元/张估算）", ok * 0.1)
    return 1 if failed else 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def filter_only(tasks: list[ImageTask], terms: list[str]) -> tuple[list[ImageTask], list[str]]:
    """按 name / 输出文件名 / 主文件名匹配 --only 条目；未命中给出建议。"""
    errors: list[str] = []
    matched: set[int] = set()
    for term in terms:
        tl = term.strip().lower()
        hits = [t for t in tasks
                if (t.name and t.name.lower() == tl)
                or t.output.name.lower() == tl
                or t.output.stem.lower() == tl]
        if hits:
            matched.update(id(t) for t in hits)
            continue
        candidates = [t.name for t in tasks if t.name] + [t.output.name for t in tasks]
        close = difflib.get_close_matches(term, candidates, n=3, cutoff=0.5)
        if close:
            errors.append(f"--only {term!r} 没有匹配的条目（你是否想写：{'、'.join(close)}？）")
        else:
            errors.append(f"--only {term!r} 没有匹配的条目（可用：{'、'.join(candidates)}）")
    return [t for t in tasks if id(t) in matched], errors


def _dry_run(tasks: list[ImageTask]) -> int:
    LOG.info("dry-run：以下为将要执行的任务（不会调用接口、不产生费用）")
    for t in tasks:
        w, h = t.size
        skip = "  [已存在，将跳过（--overwrite 可覆盖）]" if t.output.exists() else ""
        LOG.info("%s %dx%d %s → %s%s", t.label, w, h, t.model, t.output, skip)
        snippet = t.prompt if len(t.prompt) <= 60 else t.prompt[:60] + "…"
        LOG.info("    提示词 %d 字：%s", len(t.prompt), snippet.replace("\n", " "))
    LOG.info("校验通过，共 %d 个任务。去掉 --dry-run 即正式运行。", len(tasks))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="txt2image",
        description="调用智谱 GLM-Image 模型文生图并下载到本地"
                    "（配置见 config.toml / prompts.toml）")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("config.toml"),
                        help="配置文件路径（默认：脚本同目录 config.toml）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只校验配置并打印计划，不调用接口、不花钱")
    parser.add_argument("--only", action="append", metavar="NAME",
                        help="只运行匹配的条目（按 name 或输出文件名匹配），可重复")
    parser.add_argument("--workers", type=int, default=1,
                        help="并发数（默认 1；建议不超过 3，避免触发限流）")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=None,
                        help="输出文件已存在时是否覆盖（默认取 config.toml 的 overwrite）")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_stdio()
    args = build_arg_parser().parse_args(argv)
    setup_logging(args.verbose)
    started = time.monotonic()

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        LOG.error("%s", e)
        return 2
    if args.overwrite is not None:
        cfg = dataclasses.replace(cfg, overwrite=args.overwrite)
    if not 1 <= args.workers <= 16:
        LOG.error("--workers 取值范围 1–16，收到 %d", args.workers)
        return 2

    try:
        key = load_api_key(cfg.key_file)
    except ConfigError as e:
        if args.dry_run:
            LOG.warning("[dry-run] %s；正式运行前必须修正", e)
            key = None
        else:
            LOG.error("%s", e)
            return 2
    else:
        LOG.info("已从 %s 读取密钥（%d 字符）", cfg.key_file.name, len(key))

    try:
        tasks, warnings = load_prompts(cfg.prompts_file, cfg)
    except ConfigError as e:
        LOG.error("%s", e)
        return 2
    for wmsg in warnings:
        LOG.warning("%s", wmsg)

    if args.only:
        tasks, errors = filter_only(tasks, args.only)
        if errors:
            for msg in errors:
                LOG.error("%s", msg)
            return 2

    LOG.info("共 %d 个任务，模型 %s，默认 %dx%d，输出目录 %s，workers=%d，overwrite=%s",
             len(tasks), cfg.model, cfg.size[0], cfg.size[1], cfg.output_dir,
             args.workers, cfg.overwrite)

    if args.dry_run:
        return _dry_run(tasks)

    if key is None:  # 不会发生（上方已拦截），仅作保护
        return 2
    client, owned_http = build_client(cfg, key)
    try:
        results = run_all(tasks, cfg, client, args.workers)
    except KeyboardInterrupt:
        LOG.warning("用户中断：未开始的任务已取消，正在进行的请求可能仍在收尾")
        return 130
    finally:
        for closer in (client, owned_http):
            if closer is not None:
                try:
                    closer.close()
                except Exception:
                    pass
    return summarize(results, cfg, started)


if __name__ == "__main__":
    sys.exit(main())
