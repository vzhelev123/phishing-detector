import json
import sys
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright

SUSPICIOUS_EXTS = (".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar", ".msi", ".iso", ".img", ".zip", ".rar")
SENSITIVE_KEYWORDS = ("password", "passcode", "pin", "ssn", "credit card", "cvv", "verify your account", "login", "sign in", "wallet", "seed phrase")


def inspect_url(target_url: str, timeout_ms: int = 12000) -> dict:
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
        "error": "",
    }

    if not target_url.startswith(("http://", "https://")):
        target_url = "http://" + target_url

    orig_host = (urlparse(target_url).hostname or "").lower()

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        context = browser.new_context(
            accept_downloads=True,
            ignore_https_errors=True,
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
        )
        page = context.new_page()

        redirects = []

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

        except Exception as e:
            result["error"] = str(e)[:200]
            if any(target_url.lower().split("?")[0].endswith(ext) for ext in SUSPICIOUS_EXTS):
                result["triggers_download"] = True
        finally:
            context.close()
            browser.close()

    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Missing URL argument"}))
        sys.exit(1)
    out = inspect_url(sys.argv[1])
    print(json.dumps(out, ensure_ascii=False))
