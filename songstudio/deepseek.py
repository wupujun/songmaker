"""写歌词的另一个选择：DeepSeek 官方接口。只在用户选了它以后才联网，发出去的只有主题和歌词。

密钥由用户在本机网页里填写，存在 data/（不提交），不进日志，也不会显示出来。不依赖 torch。
接口：https://api-docs.deepseek.com/api/create-chat-completion
"""
import json
import os
import socket
import urllib.error
import urllib.request

from .config import DATA_DIR

URL = "https://api.deepseek.com/chat/completions"
MODELS = {"deepseek-flash": "deepseek-flash（便宜、快）", "deepseek-v4-pro": "deepseek-v4-pro（更强、更贵）"}
FOLDER = DATA_DIR / "settings"
TIMEOUT = 90
WHY = {400: "请求格式不对", 401: "密钥不对，请重新填写", 402: "账户余额不足，请到 DeepSeek 网站充值", 422: "请求参数不对",
       429: "请求太频繁，请稍后再试", 500: "DeepSeek 服务器出错，请稍后再试", 503: "DeepSeek 服务器繁忙，请稍后再试", 504: "DeepSeek 处理超时，请稍后再试"}


def choice():
    """{writer: "local" | "deepseek", model}。没选过就是本地模型。"""
    try:
        data = json.loads((FOLDER / "writer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return dict(writer="deepseek" if data.get("writer") == "deepseek" else "local",
                model=data["model"] if data.get("model") in MODELS else next(iter(MODELS)))


def choose(**fields):
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "writer.json").write_text(json.dumps(choice() | fields), encoding="utf-8")


def chosen():
    return choice()["writer"] == "deepseek"


def _key():
    try:
        return (FOLDER / "deepseek.key").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def ready():
    return bool(_key())


def save_key(text):
    """空的就是删除。"""
    text, file = "".join((text or "").split()), FOLDER / "deepseek.key"
    if text and not (text.isascii() and 10 <= len(text) <= 200):
        raise ValueError("这不像是 DeepSeek 的密钥，没有保存。")
    file.unlink(missing_ok=True)
    if text:
        FOLDER.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            f.write(text)


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):  # the key never follows to another address
        return None


def _post(body):
    key = _key()
    if not key:
        raise RuntimeError("还没有填 DeepSeek 密钥。请在「写歌词用」下面填好，或改选本地模型。")
    request = urllib.request.Request(URL, json.dumps(body, ensure_ascii=False).encode(), {
        "Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.build_opener(_Stay).open(request, timeout=TIMEOUT) as answer:
            return json.loads(answer.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"DeepSeek 没有写成：{WHY.get(exc.code, '出错了')}（{exc.code}）。") from None
    except (TimeoutError, socket.timeout):
        raise RuntimeError(f"DeepSeek 超过 {TIMEOUT} 秒没有回应，请稍后再试，或改选本地模型。") from None
    except (urllib.error.URLError, OSError) as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise RuntimeError("DeepSeek 连接超时，请稍后再试，或改选本地模型。") from None
        raise RuntimeError("连不上 DeepSeek，请检查网络，或改选本地模型。") from None
    except ValueError:
        raise RuntimeError("DeepSeek 的回答不完整，请再试一次。") from None


def chat(system, user, model=None, temperature=1.0):
    """回答的正文（JSON 文字）。官方说明偶尔会返回空白，所以空白时再问一次。"""
    body = dict(model=choice()["model"], stream=False, temperature=temperature, max_tokens=8000, thinking=dict(type="disabled"),
                response_format=dict(type="json_object"),
                messages=[dict(role="system", content=system), dict(role="user", content=user + "\n\n（请输出 JSON。）")])
    for _ in range(2):
        try:
            first = _post(body)["choices"][0]
            text = (first["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            continue
        if first.get("finish_reason") == "length":
            raise RuntimeError("DeepSeek 写得太长被截断了，请再试一次。")
        if text:
            return text
    raise RuntimeError("DeepSeek 两次都返回空白，请再试一次，或改选本地模型。")
