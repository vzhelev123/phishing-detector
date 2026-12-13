"""
Слой 2 — URL Sandbox.

Режимът се избира автоматично (--sandbox auto), от най-изолирания към най-простия:
  1. docker  — Chromium в ефимерен Docker контейнер (ако Docker е инсталиран и пуснат;
               образът се изгражда автоматично при първото пускане);
  2. local   — същият Chromium анализ директно на компютъра, без Docker, с максимални защити
               (Chromium sandbox ON, без сваляния, блокирана локална мрежа, временен профил,
               отделен процес с ниско ниво на приоритет и твърд таймаут);
  3. static  — статичен анализ на URL адреса, без да се отваря.
"""
import hashlib
import importlib.util
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlparse

from src.domain_checker import split_domain_parts

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rb.gy", "shorturl.at", "tiny.cc",
}

RISKY_TLDS = {
    "xyz", "top", "club", "online", "site", "website", "icu", "vip", "work",
    "click", "link", "info", "biz", "tk", "ml", "ga", "cf", "gq", "buzz", "loan",
    "ru", "cn", "su", "pw", "cc", "ws",
}

DANGEROUS_EXTS = (".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar", ".msi", ".iso", ".zip", ".rar")

DOCKER_IMAGE = "phishing-url-sandbox:latest"
DOCKER_DIR = Path(__file__).resolve().parent.parent / "docker"
SANDBOX_SCRIPT = DOCKER_DIR / "sandbox_inspect.py"
SANDBOX_MODES = ("auto", "docker", "local", "static")

URL_TIMEOUT_SEC = 45
_IS_WINDOWS = os.name == "nt"


# --------------------------------------------------------------------------- helpers

def _run_killable(cmd: list[str], timeout: int, **kwargs) -> tuple[int, str, str] | None:
    """Пуска процес в собствена група; при таймаут убива цялото дърво (вкл. Chromium). None = таймаут."""
    popen_kwargs = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if _IS_WINDOWS:
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    else:
        popen_kwargs["start_new_session"] = True
    popen_kwargs.update(kwargs)
    proc = subprocess.Popen(cmd, **popen_kwargs)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out or "", err or ""
    except subprocess.TimeoutExpired:
        if _IS_WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            import signal
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
        proc.communicate()
        return None


def _last_json_line(text: str) -> dict | None:
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


def _url_meta(url: str) -> dict:
    try:
        host = (urlparse(url if "://" in url else "http://" + url).hostname or "").lower()
    except ValueError:
        host = ""
    sub_str, _, suf_str, reg_dom = split_domain_parts(host)
    tld = suf_str.split(".")[-1].lower() if suf_str else ""
    return {
        "url_length": len(url),
        "is_ip_url": int(bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", host))),
        "is_shortener": int(reg_dom in SHORTENERS),
        "is_risky_tld": int(tld in RISKY_TLDS),
        "has_at_symbol": int("@" in url),
        "num_subdomains": len(sub_str.split(".")) if sub_str else 0,
    }


def _is_private_ip(host: str) -> bool:
    try:
        return not ipaddress.ip_address(host.strip("[]")).is_global
    except ValueError:
        return host in ("localhost",) or host.endswith(".localhost")


# --------------------------------------------------------------------------- availability

def docker_daemon_running() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        proc = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        return proc.returncode == 0
    except Exception:
        return False


def _sandbox_files_hash() -> str:
    """Хеш на Dockerfile + sandbox скрипта: ако се променят, образът се преизгражда автоматично."""
    h = hashlib.sha256()
    for f in (DOCKER_DIR / "Dockerfile", SANDBOX_SCRIPT):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def docker_sandbox_available(image_name: str = DOCKER_IMAGE) -> bool:
    """True, ако образът съществува и е изграден от текущата версия на sandbox файловете."""
    if not shutil.which("docker"):
        return False
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", '{{ index .Config.Labels "sandbox_hash" }}', image_name],
            capture_output=True, text=True, timeout=10,
        )
        return proc.returncode == 0 and proc.stdout.strip() == _sandbox_files_hash()
    except Exception:
        return False


def ensure_docker_image(image_name: str = DOCKER_IMAGE) -> bool:
    """Ако Docker работи, но образът липсва — изгражда го веднъж автоматично."""
    if docker_sandbox_available(image_name):
        return True
    if not docker_daemon_running():
        return False
    print(f"[Sandbox] Docker е открит. Изграждане/обновяване на образа '{image_name}' (2-5 мин. първия път)...")
    try:
        proc = subprocess.run(
            ["docker", "build", "--label", f"sandbox_hash={_sandbox_files_hash()}", "-t", image_name, str(DOCKER_DIR)],
            timeout=1200,
        )
    except Exception as e:
        print(f"[Sandbox] Изграждането на Docker образа не успя: {e}")
        return False
    if proc.returncode != 0:
        print("[Sandbox] Изграждането на Docker образа не успя.")
        return False
    return docker_sandbox_available(image_name)


def _chromium_installed() -> bool:
    code = (
        "import os,sys\n"
        "from playwright.sync_api import sync_playwright\n"
        "with sync_playwright() as p:\n"
        "    sys.exit(0 if os.path.exists(p.chromium.executable_path) else 1)\n"
    )
    res = _run_killable([sys.executable, "-c", code], timeout=60)
    return bool(res and res[0] == 0)


def local_sandbox_available(auto_install: bool = True) -> bool:
    """Playwright + Chromium на самия компютър. При нужда сваля Chromium автоматично (веднъж, ~150 MB)."""
    if importlib.util.find_spec("playwright") is None:
        print("[Sandbox] Пакетът 'playwright' не е инсталиран (pip install -r requirements.txt).")
        return False
    if _chromium_installed():
        return True
    if not auto_install:
        return False
    print("[Sandbox] Еднократно изтегляне на Chromium за локалния sandbox (~150 MB)...")
    try:
        proc = subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], timeout=1200)
    except Exception as e:
        print(f"[Sandbox] Неуспешно изтегляне на Chromium: {e}")
        return False
    return proc.returncode == 0 and _chromium_installed()


def select_sandbox_mode(preference: str = "auto") -> str:
    """Връща 'docker', 'local' или 'static' според наличното и желанието на потребителя."""
    pref = (preference or "auto").lower()
    if pref == "static":
        return "static"
    if pref in ("auto", "docker"):
        if ensure_docker_image():
            return "docker"
        if pref == "docker":
            print("[Sandbox] Docker не е наличен/пуснат -> преминава се към локален sandbox.")
    if local_sandbox_available():
        return "local"
    print("[Sandbox] Нито Docker, нито локален Chromium са налични -> статичен URL анализ.")
    return "static"


# --------------------------------------------------------------------------- analysers

def static_url_fallback(url: str) -> dict:
    try:
        parsed = urlparse(url if url.startswith(("http://", "https://")) else "http://" + url)
        host = (parsed.hostname or "").lower()
        path_q = (parsed.path + "?" + parsed.query).lower()
        scheme = parsed.scheme
        path_l = parsed.path.lower()
    except ValueError:
        host, path_q, scheme, path_l = "", "", "http", ""

    sub_str, _, suf_str, reg_dom = split_domain_parts(host)
    tld = suf_str.split(".")[-1].lower() if suf_str else ""

    is_ip = bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", host))
    is_shortener = reg_dom in SHORTENERS
    is_risky_tld = tld in RISKY_TLDS
    has_at_symbol = "@" in url
    num_subdomains = len(sub_str.split(".")) if sub_str else 0
    has_login_path = any(k in path_q for k in ("login", "signin", "verify", "secure", "account", "update", "wallet", "auth", "webscr"))
    triggers_dl = any(path_l.endswith(e) for e in DANGEROUS_EXTS)

    return {
        "input_url": url,
        "final_url": url,
        "mode": "static_fallback",
        "reachable": True,
        "http_status": 200,
        "redirect_count": 1 if is_shortener else 0,
        "redirect_chain": [url],
        # Статичният анализ не следва пренасочвания -> не знаем дали домейнът се сменя (съкратителят се оценява отделно)
        "domain_changed": False,
        "https_final": scheme == "https",
        "has_password_input": has_login_path and (is_risky_tld or is_ip or num_subdomains >= 2 or has_at_symbol),
        "num_input_fields": 2 if has_login_path else 0,
        "external_form_action": False,
        "triggers_download": triggers_dl,
        "download_filename": path_l.split("/")[-1] if triggers_dl else "",
        "suspicious_page_keywords": int(has_login_path),
        "blocked_private_target": _is_private_ip(host) if host else False,
        "url_length": len(url),
        "is_ip_url": int(is_ip),
        "is_shortener": int(is_shortener),
        "is_risky_tld": int(is_risky_tld),
        "has_at_symbol": int(has_at_symbol),
        "num_subdomains": num_subdomains,
    }


def run_url_in_docker_sandbox(url: str, image_name: str = DOCKER_IMAGE) -> dict | None:
    name = f"phish-sbx-{uuid.uuid4().hex[:12]}"
    cmd = [
        "docker", "run", "--rm", "--name", name,
        "--memory=1g", "--cpus=1.0", "--pids-limit=512", "--shm-size=256m",
        "--security-opt=no-new-privileges",
        image_name, url,
    ]
    res = _run_killable(cmd, timeout=URL_TIMEOUT_SEC)
    if res is None:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"    [Docker] Таймаут при проверка на {url}")
        return None
    rc, out, err = res
    data = _last_json_line(out)
    if rc == 0 and data:
        data["mode"] = "docker_sandbox"
        data.update(_url_meta(url))
        return data
    print(f"    [Docker] rc={rc} | {err.strip()[:220]}")
    return None


def run_url_in_local_sandbox(url: str) -> dict | None:
    # Детето не получава IMAP паролите и други тайни от средата
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("IMAP_",))}
    with tempfile.TemporaryDirectory(prefix="phish_sbx_") as tmp:
        res = _run_killable([sys.executable, "-I", str(SANDBOX_SCRIPT), "--local", url],
                            timeout=URL_TIMEOUT_SEC, cwd=tmp, env=env)
    if res is None:
        print(f"    [Local sandbox] Таймаут при проверка на {url}")
        return None
    rc, out, err = res
    data = _last_json_line(out)
    if rc == 0 and data:
        data["mode"] = "local_sandbox"
        data.update(_url_meta(url))
        return data
    detail = (data or {}).get("fatal_error") or err.strip()[:220]
    print(f"    [Local sandbox] rc={rc} | {detail}")
    return None


def inspect_email_links(links: list[dict], mode: str = "static", max_links: int = 3) -> list[dict]:
    """mode: 'docker' | 'local' | 'static' (от select_sandbox_mode). При грешка -> статичен анализ за този линк."""
    reports = []
    seen = set()
    for item in links:
        u = item.get("href", "").strip()
        if not u or u in seen:
            continue
        seen.add(u)
        rep = None
        if mode == "docker":
            rep = run_url_in_docker_sandbox(u)
        elif mode == "local":
            rep = run_url_in_local_sandbox(u)
        if rep is None:
            rep = static_url_fallback(u)
        reports.append(rep)
        if len(reports) >= max_links:
            break
    return reports
