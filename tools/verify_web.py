"""
웹 버전(web/motiontrace.js)이 Python 처리와 같은 결과를 내는지 확인 (개발용)

  python tools/verify_web.py            # 헤드리스 Chrome 으로 tools/verify_web.html 실행 → 결과 출력·저장
  python tools/verify_web.py --frames 120

준비: data/cdnet/highway_clip/frames/0001.png …  (video.mp4 를 ffmpeg 로 풀어 둔 것)
결과: docs/experiments/YYYYMMDD-verify-web.json  (Python 결과는 python -m motiontrace.run 또는 build_site 로 비교)
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME_CANDIDATES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                     r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                     r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
result = {}


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):   # 검증 페이지가 결과를 보내는 곳
        if self.path == "/result":
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            result.update(json.loads(body))
            self.send_response(204)
            self.end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--timeout", type=int, default=900, help="초")
    a = ap.parse_args()
    if not os.path.exists(os.path.join(ROOT, "data", "cdnet", "highway_clip", "frames", "0001.png")):
        sys.exit("data/cdnet/highway_clip/frames/ 가 없습니다 (video.mp4 를 PNG 로 풀어 두세요)")
    chrome = next((c for c in CHROME_CANDIDATES if os.path.exists(c)), None) or shutil.which("chrome")
    if not chrome:
        sys.exit("Chrome/Edge 를 찾지 못함")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=ROOT))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/tools/verify_web.html?frames={a.frames}"
    profile = tempfile.mkdtemp(prefix="mt-verify-")
    proc = subprocess.Popen([chrome, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                             "--no-first-run", "--remote-debugging-port=0", url],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    try:
        while not result and time.time() - t0 < a.timeout:
            time.sleep(1)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv.shutdown()
        shutil.rmtree(profile, ignore_errors=True)
    if not result:
        sys.exit(f"{a.timeout}초 안에 결과가 오지 않음")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if "error" not in result and a.frames == 600:
        d = os.path.join(ROOT, "docs", "experiments")
        base = os.path.join(d, f"{datetime.date.today():%Y%m%d}-verify-web")
        dst, n = base + ".json", 2
        while os.path.exists(dst):
            dst, n = f"{base}-{n}.json", n + 1
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("저장:", os.path.relpath(dst, ROOT))


if __name__ == "__main__":
    main()
