# server.py
import asyncio
import json
import pathlib
from typing import Any, Dict, AsyncGenerator

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# --- 读取 TOML ---
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # pip install tomli

BASE_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CONFIG_PATH = BASE_DIR / "chat_config.toml"

def load_profiles(cfg_path: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    if not cfg_path.exists():
        raise FileNotFoundError(f"未找到配置文件：{cfg_path}")
    with open(cfg_path, "rb") as f:
        data = tomllib.load(f)
    profiles = data.get("profiles", {})
    if not profiles:
        raise ValueError("配置文件需包含 [profiles.xxx] 节。")
    return profiles

PROFILES = load_profiles(CONFIG_PATH)

def get_profile(name: str) -> Dict[str, Any]:
    if name not in PROFILES:
        raise HTTPException(400, f"配置档不存在：{name}")
    return PROFILES[name]

def build_chat_url(api_base: str) -> str:
    api_base = api_base.rstrip("/")
    # DeerAPI 标准：/v1/chat/completions
    if api_base.endswith("/chat/completions"):
        return api_base
    return api_base + "/chat/completions"

app = FastAPI(title="Browser Chat · DeerAPI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境改为你的前端域名
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health():
    return {"ok": True}

@app.post("/api/chat")
async def chat_once(payload: Dict[str, Any]):
    prof = get_profile(payload.get("profile", "default"))
    api_base, api_key = prof.get("api_base", ""), prof.get("api_key", "")
    model = payload.get("model", prof.get("model", "gpt-4o"))
    timeout = float(prof.get("timeout", 120))
    messages = payload.get("messages", [])
    temperature = payload.get("temperature", 0.2)
    if not api_base or not api_key:
        raise HTTPException(400, "配置不完整：api_base 或 api_key 缺失")

    url = build_chat_url(api_base)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {"model": model, "messages": messages, "stream": False, "temperature": temperature}
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(url, headers=headers, json=body)
        if r.status_code >= 400:
            raise HTTPException(r.status_code, r.text)
        return JSONResponse(r.json())

@app.post("/api/chat-stream")
async def chat_stream(payload: Dict[str, Any]):
    prof = get_profile(payload.get("profile", "default"))
    api_base, api_key = prof.get("api_base", ""), prof.get("api_key", "")
    model = payload.get("model", prof.get("model", "gpt-4o"))
    timeout = float(prof.get("timeout", 120))
    messages = payload.get("messages", [])
    temperature = payload.get("temperature", 0.2)
    if not api_base or not api_key:
        raise HTTPException(400, "配置不完整：api_base 或 api_key 缺失")

    url = build_chat_url(api_base)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {"model": model, "messages": messages, "stream": True, "temperature": temperature}

    def extract_text(obj: Dict[str, Any]) -> str:
        """
        兼容不同“OpenAI 兼容”实现：
          - choices[0].delta.content -> str
          - choices[0].delta.content -> list[{text|text.value}]
          - choices[0].message.content -> str
          - choices[0].text -> str
        """
        try:
            c0 = (obj.get("choices") or [{}])[0]
            delta = c0.get("delta") or {}
            if isinstance(delta.get("content"), str):
                return delta["content"]
            if isinstance(delta.get("content"), list):
                buf = []
                for part in delta["content"]:
                    if not isinstance(part, dict):
                        continue
                    if isinstance(part.get("text"), dict) and "value" in part["text"]:
                        buf.append(part["text"]["value"])
                    elif isinstance(part.get("text"), str):
                        buf.append(part["text"])
                return "".join(buf)
            if isinstance(c0.get("message"), dict):
                mc = c0["message"].get("content")
                if isinstance(mc, str):
                    return mc
            if isinstance(c0.get("text"), str):
                return c0["text"]
        except Exception:
            pass
        return ""

    async def event_gen() -> AsyncGenerator[bytes, None]:
        yielded = False
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, headers=headers, json=body) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            if not yielded:
                                yield b"data: {\"__empty__\": true}\n\n"
                            yield b"data: [DONE]\n\n"
                            break
                        try:
                            obj = json.loads(data)
                            seg = extract_text(obj)
                            if seg:
                                yielded = True
                                chunk = json.dumps({"content": seg}, ensure_ascii=False)
                                yield f"data: {chunk}\n\n".encode("utf-8")
                        except Exception:
                            pass
            await asyncio.sleep(0.01)
        except httpx.HTTPStatusError as e:
            err = json.dumps({"error": f"upstream {e.response.status_code}", "detail": e.response.text}, ensure_ascii=False)
            yield f"data: {err}\n\n".encode("utf-8")
        except Exception as e:
            err = json.dumps({"error": str(e)}, ensure_ascii=False)
            yield f"data: {err}\n\n".encode("utf-8")

    return StreamingResponse(event_gen(), media_type="text/event-stream")

# ---- 静态资源与首页 ----
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ---- 直接运行启动（内置 uvicorn）----
if __name__ == "__main__":
    import os
    import uvicorn
    import threading, webbrowser, time
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8003"))
    threading.Thread(target=lambda: (time.sleep(0.8), webbrowser.open(f"http://{host}:{port}"))).start()
    # 注意：reload 仅在开发期使用，且需要传入“模块路径:app”形式
    reload_flag = os.getenv("RELOAD", "true").lower() == "true"
    uvicorn.run("server:app", host=host, port=port, reload=reload_flag, log_level="info")
