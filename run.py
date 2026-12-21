"""Start a local workbench. Bind the socket before advertising the URL."""

import argparse
import os
import socket
import sys
from pathlib import Path

HOST = "127.0.0.1"
ROOT = Path(__file__).resolve().parent


def bind(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((HOST, 8765 if port is None else port))
    except OSError:
        if port is not None:
            sock.close()
            raise
        sock.bind((HOST, 0))
    return sock


def open_page(url):
    try:
        if sys.platform == "win32":
            os.startfile("microsoft-edge:" + url)
        else:
            import webbrowser

            webbrowser.open(url)
    except OSError:
        print("浏览器未启动，请复制上面的网址在浏览器中打开。")


def main():
    p = argparse.ArgumentParser(description="本机电商工单分流台")
    p.add_argument("--port", type=int, help="默认 8765，已占用时自动选择其他端口")
    p.add_argument("--no-browser", action="store_true", help="只启动服务")
    args = p.parse_args()
    if args.port is not None and not 0 <= args.port <= 65535:
        p.error("端口范围应为 0 至 65535")
    folder = Path(os.getenv("ROUTER_BUNDLE", ROOT / "runs/bundle"))
    if not (folder / "policy.json").is_file():
        p.exit(
            1,
            "缺少模型包。请按 README 生成 runs/bundle，或用 python -m experiments.verify 核对公开报告。\n",
        )
    try:
        import uvicorn

        from router.app import create_app

        app = create_app()
    except ImportError as err:
        p.exit(1, f"依赖缺失，请执行 python -m pip install -r requirements.txt\n{err}\n")
    except (OSError, ValueError, KeyError) as err:
        p.exit(1, f"无法载入模型或本地队列，请检查路径与版本。\n{err}\n")
    try:
        sock = bind(args.port)
    except OSError as err:
        p.exit(1, f"端口不可用，试试 --port 0。\n{err}\n")
    url = f"http://{HOST}:{sock.getsockname()[1]}/"

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                print(
                    f"\n工单分流台已启动  {url}\n保持此窗口打开，按 Ctrl+C 停止服务。\n", flush=True
                )
                if not args.no_browser:
                    open_page(url)

    with sock:
        config = uvicorn.Config(
            app, host=HOST, access_log=False, proxy_headers=False, log_level="warning"
        )
        LocalServer(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
