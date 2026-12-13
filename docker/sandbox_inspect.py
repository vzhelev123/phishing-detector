"""
URL sandbox: отваря линк в невидим (headless) Chromium и докладва какво прави страницата.

Работи по два начина:
  * в Docker контейнер (по подразбиране):   python3 sandbox_inspect.py <URL>
  * локално, без Docker:                     python sandbox_inspect.py --local <URL>

Защити и в двата режима:
  - нов временен профил без бисквитки/история, изтрива се след проверката;
  - блокирани заявки към localhost / вътрешната мрежа (рутер, NAS, принтери...);
  - блокирани service workers, изскачащи прозорци и всички не-HTTP(S) схеми;
  - ограничение във времето.
Допълнително в локален режим:
  - вградената защита (sandbox) на Chromium е ВКЛЮЧЕНА;
  - свалянията са забранени — нищо не се записва на диска.
Резултатът се отпечатва като един ред JSON на stdout.
"""
import argparse
import ipaddress
import json
import socket
import sys
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

SUSPICIOUS_EXTS = (".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar", ".msi", ".iso", ".img", ".zip", ".rar")
SENSITIVE_KEYWORDS = ("password", "passcode", "pin", "ssn", "credit card", "cvv", "verify your account", "login", "sign in", "wallet", "seed phrase")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"

_host_cache: dict[str, bool] = {}


def _is_public_host(host: str) -> bool:
    """True, ако хостът сочи само към публични интернет адреси (не localhost / LAN / link-local)."""
    host = (host or "").strip("[]").lower()
    if not host:
        return False
    if host in _host_cache:
        return _host_cache[host]
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan", ".home")):
        _host_cache[host] = False
        return False
    try:
        ok = ipaddress.ip_address(host).is_global
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None)
            addrs = {info[4][0].split("%")[0] for info in infos}
            ok = all(ipaddress.ip_address(a).is_global for a in addrs)
        except (socket.gaierror, UnicodeError, ValueError):
            # Не се резолвва -> браузърът така или иначе няма да стигне до никъде
            ok = True
    _host_cache[host] = ok
    return ok


def inspect_url(target_url: str, local_mode: bool = False, timeout_ms: int = 12000) -> dict:
    result = {
        "input_url": target_url,
        "final_url": target_url,
        "reachable": False,
        "http_status": 0,
        "redirect_count": 0,
        "redirect_chain": [],
        "domain_changed": False,
        "https_final": False,
        "has_password_input": False,
        "num_input_fields": 0,
        "external_form_action": False,
        "triggers_download": False,
        "download_filename": "",
        "suspicious_page_keywords": 0,
        "page_title": "",
        "blocked_private_target": False,
        "blocked_requests": 0,
        "error": "",
    }

    if not target_url.lower().startswith(("http://", "https://")):
        if "://" in target_url:
            result["error"] = "Отказано: позволени са само http:// и https:// линкове"
            return result
        target_url = "http://" + target_url

    orig_host = (urlparse(target_url).hostname or "").lower()
    if not _is_public_host(orig_host):
        result["blocked_private_target"] = True
        result["error"] = f"Отказано: линкът сочи към локален/вътрешен адрес ({orig_host})"
        return result

    launch_args = ["--disable-gpu", "--disable-extensions", "--no-first-run", "--disable-sync", "--mute-audio"]
    if local_mode:
        # Локално: оставяме вградената защита на Chromium включена
        launch_kwargs = {"headless": True, "chromium_sandbox": True, "args": launch_args}
    else:
        # В контейнера Chromium sandbox-ът не може да тръгне без допълнителни права; изолацията е от Docker
        launch_kwargs = {"headless": True, "args": launch_args + ["--no-sandbox", "--disable-dev-shm-usage"]}

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            accept_downloads=not local_mode,  # локално: свалянията са забранени, нищо не стига до диска
            ignore_https_errors=True,
            service_workers="block",
            user_agent=USER_AGENT,
        )
        page = context.new_page()
        redirects: list[str] = []

        def guard(route):
            req_url = route.request.url
            scheme = urlparse(req_url).scheme.lower()
            host = (urlparse(req_url).hostname or "").lower()
            if scheme not in ("http", "https") or not _is_public_host(host):
                result["blocked_requests"] += 1
                route.abort("blockedbyclient")
            else:
                route.continue_()

        def on_request(req):
            if req.is_navigation_request() and req.frame == page.main_frame:
                redirects.append(req.url)

        def on_download(dl):
            result["triggers_download"] = True
            result["download_filename"] = dl.suggested_filename or "unknown_file"
            try:
                dl.cancel()
            except Exception:
                pass

        def on_new_page(new_page):
            if new_page is not page:
                try:
                    new_page.close()
                except Exception:
                    pass

        context.route("**/*", guard)
        context.on("page", on_new_page)
        page.on("request", on_request)
        page.on("download", on_download)

        try:
            resp = page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(1200)
            result["reachable"] = True
            result["http_status"] = resp.status if resp else 0
            result["final_url"] = page.url
            result["redirect_chain"] = redirects
            result["redirect_count"] = max(0, len(redirects) - 1)

            final_parsed = urlparse(page.url)
            final_host = (final_parsed.hostname or "").lower()
            result["domain_changed"] = bool(orig_host and final_host and orig_host != final_host)
            result["https_final"] = final_parsed.scheme == "https"
            result["page_title"] = (page.title() or "")[:120]

            dom_info = page.evaluate("""() => {
                const inputs = Array.from(document.querySelectorAll('input'));
                const pwInputs = inputs.filter(i => (i.type || '').toLowerCase() === 'password');
                const forms = Array.from(document.querySelectorAll('form'));
                const actions = forms.map(f => f.getAttribute('action') || '');
                const bodyText = (document.body ? document.body.innerText : '').toLowerCase().slice(0, 6000);
                return {
                    numInputs: inputs.length,
                    hasPw: pwInputs.length > 0,
                    actions: actions,
                    bodyText: bodyText
                };
            }""")

            result["num_input_fields"] = int(dom_info["numInputs"])
            result["has_password_input"] = bool(dom_info["hasPw"])

            for act in dom_info["actions"]:
                if act.startswith(("http://", "https://")):
                    act_host = (urlparse(act).hostname or "").lower()
                    if act_host and final_host and act_host != final_host:
                        result["external_form_action"] = True

            body_text = dom_info["bodyText"]
            result["suspicious_page_keywords"] = sum(1 for kw in SENSITIVE_KEYWORDS if kw in body_text)

            if any(page.url.lower().split("?")[0].endswith(ext) for ext in SUSPICIOUS_EXTS):
                result["triggers_download"] = True
                if not result["download_filename"]:
                    result["download_filename"] = page.url.split("?")[0].rstrip("/").split("/")[-1]

        except Exception as e:
            result["error"] = str(e)[:200]
            result["redirect_chain"] = redirects
            # Навигация, която завършва със сваляне, хвърля грешка "Download is starting"
            if "download" in str(e).lower():
                result["triggers_download"] = True
                result["reachable"] = True
            if any(target_url.lower().split("?")[0].endswith(ext) for ext in SUSPICIOUS_EXTS):
                result["triggers_download"] = True
                if not result["download_filename"]:
                    result["download_filename"] = target_url.split("?")[0].rstrip("/").split("/")[-1]
        finally:
            context.close()
            browser.close()

    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Headless URL sandbox")
    ap.add_argument("url")
    ap.add_argument("--local", action="store_true", help="Локален режим без Docker (Chromium sandbox ON, без сваляния)")
    args = ap.parse_args()
    try:
        out = inspect_url(args.url, local_mode=args.local)
    except Exception as e:  # напр. Chromium не може да стартира
        out = {"input_url": args.url, "fatal_error": str(e)[:300]}
        print(json.dumps(out, ensure_ascii=True))
        sys.exit(2)
    print(json.dumps(out, ensure_ascii=True))
