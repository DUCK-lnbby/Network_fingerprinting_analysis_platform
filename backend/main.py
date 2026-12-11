from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import router
from .config import WEB_DIR

app = FastAPI(title="Tor 流量指纹鲁棒性评估台", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.middleware("http")
async def no_store_static(request, call_next):
    # 开发期避免浏览器复用旧的 js/css，改完前端刷新即生效
    response = await call_next(request)
    path = request.url.path
    if path in ("/", "/analysis") or path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/analysis")
def analysis() -> FileResponse:
    """同类流量分析页：按类别标签聚合同类样本的表现。"""
    return FileResponse(str(WEB_DIR / "analysis.html"))


@app.get("/open-world")
def open_world() -> FileResponse:
    """开放世界评测配置页。"""
    return FileResponse(str(WEB_DIR / "open_world.html"))


@app.get("/favicon.ico")
def favicon() -> FileResponse:
    return FileResponse(str(WEB_DIR / "favicon.svg"), media_type="image/svg+xml")
