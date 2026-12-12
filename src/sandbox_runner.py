import json
import re
import shutil
import subprocess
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


def docker_sandbox_available(image_name: str = "phishing-url-sandbox:latest") -> bool:
    if not shutil.which("docker"):
        return False
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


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
        "domain_changed": is_shortener,
        "https_final": scheme == "https",
        "has_password_input": has_login_path and (is_risky_tld or is_ip or num_subdomains >= 2 or has_at_symbol),
        "num_input_fields": 2 if has_login_path else 0,
        "external_form_action": False,
        "triggers_download": triggers_dl,
        "download_filename": path_l.split("/")[-1] if triggers_dl else "",
        "suspicious_page_keywords": int(has_login_path),
        "url_length": len(url),
        "is_ip_url": int(is_ip),
        "is_shortener": int(is_shortener),
        "is_risky_tld": int(is_risky_tld),
        "has_at_symbol": int(has_at_symbol),
        "num_subdomains": num_subdomains,
    }


def run_url_in_docker_sandbox(url: str, image_name: str = "phishing-url-sandbox:latest") -> dict:
    if not docker_sandbox_available(image_name):
        return static_url_fallback(url)

    cmd = [
        "docker", "run", "--rm",
        "--memory=1g",
        "--cpus=1.0",
        "--pids-limit=512",
        "--shm-size=256m",
        "--security-opt=no-new-privileges",
        image_name,
        url,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=35,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            data["mode"] = "docker_sandbox"
            try:
                parsed = urlparse(url)
                host = (parsed.hostname or "").lower()
            except ValueError:
                host = ""
            sub_str, _, suf_str, reg_dom = split_domain_parts(host)
            tld = suf_str.split(".")[-1].lower() if suf_str else ""
            data["url_length"] = len(url)
            data["is_ip_url"] = int(bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", host)))
            data["is_shortener"] = int(reg_dom in SHORTENERS)
            data["is_risky_tld"] = int(tld in RISKY_TLDS)
            data["has_at_symbol"] = int("@" in url)
            data["num_subdomains"] = len(sub_str.split(".")) if sub_str else 0
            return data
        else:
            print(f"    [Docker debug] rc={proc.returncode} | err={proc.stderr.strip()[:220]}")
    except Exception as e:
        print(f"    [Docker debug] exception={e}")

    return static_url_fallback(url)


def inspect_email_links(links: list[dict], use_docker: bool = True, max_links: int = 3) -> list[dict]:
    reports = []
    seen = set()
    for item in links:
        u = item.get("href", "").strip()
        if not u or u in seen:
            continue
        seen.add(u)
        if use_docker:
            rep = run_url_in_docker_sandbox(u)
        else:
            rep = static_url_fallback(u)
        reports.append(rep)
        if len(reports) >= max_links:
            break
    return reports
