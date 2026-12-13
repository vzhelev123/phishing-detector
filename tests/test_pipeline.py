"""
Автоматични тестове. Работят без интернет, без Docker и без да отварят линкове:
    pytest
"""
import importlib.util
import os
from pathlib import Path

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from src.domain_checker import check_domain_and_headers, detect_brand_spoof
from src.email_parser import parse_eml_file
from src.feature_extractor import FEATURE_COLUMNS, extract_feature_vector_from_parsed
from src import sandbox_runner

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_emails"


def _load_sandbox_inspect():
    spec = importlib.util.spec_from_file_location("sandbox_inspect", ROOT / "docker" / "sandbox_inspect.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ Слой 1: парсер и домейн

def test_parser_finds_links_and_deceptive_anchor():
    parsed = parse_eml_file(SAMPLES / "02_ai_phishing_revolut.eml")
    hrefs = [l["href"] for l in parsed["links"]]
    assert "http://bit.ly/revolut-iban-login-verify" in hrefs
    # видимият "примамващ" URL не трябва да се анализира като истински линк
    assert not any("www.revolut.com" in h for h in hrefs)
    assert parsed["href_text_mismatch"] == 1


@pytest.mark.parametrize("name,label,reg,expected", [
    ("Revolut Security", "revolut-verify-account", "revolut-verify-account.xyz", 1),
    ("", "paypa1-invoices", "paypa1-invoices.online", 1),
    ("", "paypai", "paypai.com", 1),
    ("PayPal", "paypal", "paypal.com", 0),            # официалният домейн
    ("Purchase Dept", "purchase-orders", "purchase-orders.com", 0),  # "chase" в "purchase"
    ("", "pineapple", "pineapple.com", 0),            # "apple" в "pineapple"
])
def test_brand_spoof(name, label, reg, expected):
    assert detect_brand_spoof(name.lower(), label, reg)[0] == expected


def test_return_path_subdomain_is_not_mismatch():
    parsed = {"from_domain": "github.com", "return_path_domain": "mail.github.com", "reply_to_domain": ""}
    info = check_domain_and_headers(parsed, live_dns=False)
    assert info["return_path_mismatch"] == 0


def test_dns_unavailable_is_not_counted_as_missing(monkeypatch):
    """Без интернет легитимен домейн НЕ трябва да изглежда като 'без MX/SPF/DMARC'."""
    from src import domain_checker
    monkeypatch.setattr(domain_checker, "_dns_resolve", lambda *a, **k: None)
    parsed = parse_eml_file(SAMPLES / "01_legit_github.eml")
    info = check_domain_and_headers(parsed, live_dns=True)
    assert info["dns_unavailable"] == 1
    assert info["mx_valid"] == 1 and info["dns_has_spf"] == 1 and info["dns_has_dmarc"] == 1


def test_dns_missing_records_are_flagged(monkeypatch):
    from src import domain_checker
    monkeypatch.setattr(domain_checker, "_dns_resolve", lambda *a, **k: [])
    monkeypatch.setattr(domain_checker, "_get_domain_age_days", lambda *a, **k: -1)
    parsed = parse_eml_file(SAMPLES / "02_ai_phishing_revolut.eml")
    info = check_domain_and_headers(parsed, live_dns=True)
    assert info["dns_unavailable"] == 0
    assert info["mx_valid"] == 0 and info["dns_has_spf"] == 0 and info["dns_has_dmarc"] == 0


def test_feature_vector_has_all_columns():
    feats = extract_feature_vector_from_parsed(parse_eml_file(SAMPLES / "01_legit_github.eml"))
    assert list(feats.keys()) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 24


# ------------------------------------------------------------------ Препратени имейли

def test_forwarded_as_attachment_uses_original_sender():
    parsed = parse_eml_file(SAMPLES / "04_forwarded_phishing_attached.eml")
    assert parsed["forwarded"] == 1
    assert parsed["forwarded_by"] == "teacher@example.com"
    assert parsed["from_domain"] == "dhl-parcel-redelivery.top"
    assert parsed["reply_to_domain"] == "parcel-help-desk.icu"
    assert "spf=fail" in parsed["auth_results_header"]      # пълните хедъри на оригинала са налични
    assert parsed["href_text_mismatch"] == 1


def test_forwarded_inline_gmail_uses_original_sender():
    parsed = parse_eml_file(SAMPLES / "05_forwarded_phishing_inline_gmail.eml")
    assert parsed["forwarded"] == 1
    assert parsed["from_domain"] == "micros0ft-account-verify.online"
    assert parsed["subject"] == "Your password expires today"


@pytest.mark.parametrize("block,domain", [
    ("---------- Препратено писмо ---------\nОт: Банка ДСК <info@dsk-bank-online.xyz>\nДата: 11.12.2026\n"
     "Относно: Блокирана карта\nДо: <a@b.bg>\n\nВлезте тук: https://dsk-bank-online.xyz/login", "dsk-bank-online.xyz"),
    ("-----Original Message-----\nFrom: PayPal [mailto:service@paypal-resolution.top]\nSent: Friday\n"
     "Subject: Limited account\n\nhttps://paypal-resolution.top/x", "paypal-resolution.top"),
    ("Begin forwarded message:\n\nFrom: Apple <id@apple-id-locked.site>\nSubject: Locked\n\nhi", "apple-id-locked.site"),
])
def test_inline_forward_formats(block, domain):
    from src.email_parser import parse_raw_email
    raw = ("From: Teacher <t@example.com>\nTo: s@example.com\nSubject: Fwd: x\n"
           "Content-Type: text/plain; charset=utf-8\n\nВиж това\n\n" + block).encode("utf-8")
    parsed = parse_raw_email(raw)
    assert parsed["forwarded"] == 1 and parsed["from_domain"] == domain


def test_normal_email_is_not_marked_forwarded():
    assert parse_eml_file(SAMPLES / "01_legit_github.eml")["forwarded"] == 0


# ------------------------------------------------------------------ Слой 2: sandbox

@pytest.mark.parametrize("url,trusted", [
    ("https://github.com/login", True),
    ("https://accounts.google.com/signin", True),
    ("http://github.com/login", False),                      # без HTTPS
    ("https://paypal-login-secure.xyz/signin", False),        # рисков TLD + имитация на марка
    ("https://unknown-new-site.com/login", False),            # без DNS/WHOIS не можем да го потвърдим
])
def test_password_page_trust(url, trusted):
    from src.feature_extractor import password_page_is_trusted
    assert password_page_is_trusted(url, live_dns=False)[0] is trusted


def test_static_fallback_detects_exe_on_ip():
    rep = sandbox_runner.static_url_fallback("http://185.220.101.44/invoices/INV_2026_8841.exe")
    assert rep["triggers_download"] and rep["is_ip_url"] == 1


def test_static_fallback_shortener_does_not_fake_redirect():
    rep = sandbox_runner.static_url_fallback("http://bit.ly/abc")
    assert rep["is_shortener"] == 1 and rep["domain_changed"] is False


def test_static_fallback_flags_private_network():
    assert sandbox_runner.static_url_fallback("http://192.168.1.1/admin")["blocked_private_target"]


@pytest.mark.parametrize("host,public", [
    ("localhost", False),
    ("127.0.0.1", False),
    ("192.168.1.1", False),
    ("10.0.0.5", False),
    ("169.254.169.254", False),
    ("router.local", False),
    ("8.8.8.8", True),
])
def test_sandbox_blocks_private_hosts(host, public):
    assert _load_sandbox_inspect()._is_public_host(host) is public


def test_sandbox_refuses_non_http_schemes():
    res = _load_sandbox_inspect().inspect_url("file:///etc/passwd", local_mode=True)
    assert res["reachable"] is False and "http" in res["error"]


def test_mode_selection_falls_back_without_docker_or_chromium(monkeypatch):
    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda *_: None)          # няма Docker
    monkeypatch.setattr(sandbox_runner, "local_sandbox_available", lambda *a, **k: False)
    assert sandbox_runner.select_sandbox_mode("auto") == "static"


def test_mode_selection_prefers_local_when_no_docker(monkeypatch):
    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda *_: None)
    monkeypatch.setattr(sandbox_runner, "local_sandbox_available", lambda *a, **k: True)
    assert sandbox_runner.select_sandbox_mode("auto") == "local"


def test_mode_static_never_opens_links(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("не трябва да се отваря браузър")
    monkeypatch.setattr(sandbox_runner, "run_url_in_local_sandbox", boom)
    monkeypatch.setattr(sandbox_runner, "run_url_in_docker_sandbox", boom)
    reps = sandbox_runner.inspect_email_links([{"href": "https://example.com"}], mode="static")
    assert reps[0]["mode"] == "static_fallback"


# ------------------------------------------------------------------ Целият анализ (3 слоя)

@pytest.fixture(scope="module")
def bundle():
    from src.nn_model import load_bundle
    return load_bundle(ROOT / "models")


@pytest.mark.parametrize("fname,expected", [
    ("01_legit_github.eml", "SAFE"),
    ("02_ai_phishing_revolut.eml", "PHISHING"),
    ("03_ai_phishing_invoice_malware.eml", "PHISHING"),
    ("04_forwarded_phishing_attached.eml", "PHISHING"),
    ("05_forwarded_phishing_inline_gmail.eml", "PHISHING"),
])
def test_sample_email_verdicts(bundle, fname, expected):
    from analyze_email import inspect_raw_bytes
    model, scaler, meta = bundle
    rep = inspect_raw_bytes((SAMPLES / fname).read_bytes(), model, scaler, meta,
                            live_dns=False, sandbox_mode="static", source_label=fname)
    assert rep["verdict"].startswith(expected)


# ------------------------------------------------------------------ формати на препращане (ТУ-София: Roundcube / Outlook / Thunderbird)

def _mail(subject: str, body: str, ctype: str = "text/plain") -> bytes:
    return (f"From: Prof <prof@tu-sofia.bg>\nTo: inbox@example.com\nSubject: {subject}\n"
            f"MIME-Version: 1.0\nContent-Type: {ctype}; charset=utf-8\n\n{body}").encode("utf-8")


ROUNDCUBE_HTML_BG = """<html><body><p>Вижте това писмо</p><p><br></p>
<p>-------- Оригинално писмо --------</p>
<table border="0" cellpadding="0" cellspacing="0"><tbody>
<tr><th align="right" nowrap="nowrap">Относно:</th><td>Потвърдете акаунта си</td></tr>
<tr><th align="right" nowrap="nowrap">Дата:</th><td>2026-12-11 10:00</td></tr>
<tr><th align="right" nowrap="nowrap">От:</th><td>Revolut &lt;alerts@revolut-secure-id.xyz&gt;</td></tr>
<tr><th align="right" nowrap="nowrap">До:</th><td>prof@tu-sofia.bg</td></tr>
</tbody></table>
<div>Натиснете <a href="http://revolut-secure-id.xyz/login">тук</a></div></body></html>"""

OUTLOOK_HTML = """<html><body><div>FYI</div>
<div id="divRplyFwdMsg"><hr style="display:inline-block;width:98%">
<font face="Calibri"><b>From:</b> Microsoft 365 &lt;no-reply@m365-renew-licence.top&gt;<br>
<b>Sent:</b> Friday, December 11, 2026 10:00 AM<br><b>To:</b> Prof &lt;prof@tu-sofia.bg&gt;<br>
<b>Subject:</b> Licence expired</font></div>
<div>Renew: <a href="https://m365-renew-licence.top/renew">https://m365-renew-licence.top/renew</a></div></body></html>"""


@pytest.mark.parametrize("subject,body,ctype,domain", [
    # Roundcube (mail.tu-sofia.bg), обикновен текст
    ("Fwd: Account", "Вижте\n\n-------- Original Message --------\nSubject: Account\nDate: 2026-12-11 10:00\n"
     "From: DHL <info@dhl-customs-pay.icu>\nTo: prof@tu-sofia.bg\n\nPay: http://dhl-customs-pay.icu/pay",
     "text/plain", "dhl-customs-pay.icu"),
    # Roundcube HTML на български (хедърите са в таблица -> етикет и стойност на различни редове)
    ("Fwd: Потвърдете акаунта си", ROUNDCUBE_HTML_BG, "text/html", "revolut-secure-id.xyz"),
    # Outlook с разделител от долни черти, английски
    ("FW: Invoice", "See below\n\n________________________________\nFrom: Billing <billing@paypa1-billing.online>\n"
     "Sent: Friday, December 11, 2026 10:00 AM\nTo: Prof <prof@tu-sofia.bg>\nSubject: Invoice\n\nOpen the invoice",
     "text/plain", "paypa1-billing.online"),
    # Outlook на български
    ("ПР: Фактура", "Вижте\n\n________________________________\nОт: Счетоводство <office@fakturi-online.top>\n"
     "Изпратено: петък, 11 декември 2026 г. 10:00\nДо: Prof <prof@tu-sofia.bg>\nОтносно: Фактура\n\nОтворете",
     "text/plain", "fakturi-online.top"),
    # Outlook / Microsoft 365 HTML (разделител <hr>, без текстов маркер)
    ("FW: Licence expired", OUTLOOK_HTML, "text/html", "m365-renew-licence.top"),
    # Thunderbird на български
    ("Fwd: Пратка", "-------- Препратено съобщение --------\nОтносно: Пратка\nДата: Fri, 11 Dec 2026\n"
     "От: Еконт <noreply@econt-dostavka.site>\nДо: prof@tu-sofia.bg\n\nПлатете: http://econt-dostavka.site",
     "text/plain", "econt-dostavka.site"),
])
def test_tu_sofia_forward_formats(subject, body, ctype, domain):
    from src.email_parser import parse_raw_email
    parsed = parse_raw_email(_mail(subject, body, ctype))
    assert parsed["forwarded"] == 1, parsed["body_text"][:300]
    assert parsed["from_domain"] == domain
    assert parsed["forwarded_by"] == "prof@tu-sofia.bg"


def test_outlook_reply_is_not_treated_as_forward():
    """Outlook ползва същия блок и при ОТГОВОР -> не трябва да сменяме подателя."""
    from src.email_parser import parse_raw_email
    body = ("Благодаря!\n\n________________________________\nFrom: Student <student@tu-sofia.bg>\n"
            "Sent: Friday\nTo: Prof <prof@tu-sofia.bg>\nSubject: Question\n\nHello")
    parsed = parse_raw_email(_mail("RE: Question", body))
    assert parsed["forwarded"] == 0 and parsed["from_domain"] == "tu-sofia.bg"


@pytest.mark.parametrize("wrapped,real", [
    ("https://eur01.safelinks.protection.outlook.com/?url=http%3A%2F%2Fevil-login.xyz%2Fa&data=05%7C01", "http://evil-login.xyz/a"),
    ("https://www.google.com/url?q=https://phish.top/x&sa=D", "https://phish.top/x"),
    ("https://urldefense.com/v3/__http://bad.site/path__;!!abc$", "http://bad.site/path"),
    ("https://github.com/login", "https://github.com/login"),
])
def test_unwrap_protected_links(wrapped, real):
    from src.email_parser import unwrap_url
    assert unwrap_url(wrapped) == real


def test_safelinks_do_not_cause_false_mismatch():
    from src.email_parser import parse_raw_email
    href = "https://eur01.safelinks.protection.outlook.com/?url=https%3A%2F%2Fgithub.com%2Fsettings&data=x"
    parsed = parse_raw_email(_mail("Notice", f'<a href="{href}">https://github.com/settings</a>', "text/html"))
    assert parsed["links"][0]["href"] == "https://github.com/settings"
    assert parsed["href_text_mismatch"] == 0
