from collections import Counter
from email.utils import parseaddr
import math
import re
from urllib.parse import urlparse

from src.domain_checker import (
    PROTECTED_BRANDS,
    RISKY_TLDS,
    _get_domain_age_days,
    detect_brand_spoof,
    split_domain_parts,
    split_domain_parts_fast,
)
from src.sandbox_runner import DANGEROUS_EXTS, SHORTENERS

# 24 domain-invariant technical features (ZERO bag-of-words, ZERO dead HTML columns, ZERO 2008 inverted shortcuts!)
# Continuous features are scaled & clipped to [-4, +4]; binary flags stay strictly in [0, 1] so rare flags never explode!
BINARY_FEATURES = [
    "sender_missing_or_malformed",
    "sender_is_risky_tld",
    "sender_receiver_same_domain",
    "any_risky_link_tld",
    "any_at_symbol_url",
    "url_has_login_path",
    "url_has_query_params",
    "subject_has_exclam_or_currency",
]

CONTINUOUS_FEATURES = [
    "sender_local_len",
    "sender_local_digits_ratio",
    "sender_local_special_ratio",
    "sender_domain_len",
    "sender_subdomain_depth",
    "sender_domain_digits",
    "sender_domain_hyphens",
    "sender_domain_entropy",
    "num_links_log",
    "num_unique_link_domains",
    "max_url_length_log",
    "max_url_subdomains",
    "max_url_digits_ratio",
    "max_url_entropy",
    "subject_uppercase_ratio",
    "body_non_ascii_ratio",
]

FEATURE_COLUMNS = CONTINUOUS_FEATURES + BINARY_FEATURES

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
ANCHOR_RE = re.compile(r"<a\s+[^>]*href\s*=\s*[\"'](https?://[^\"']+)[\"'][^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)
IP_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+$")
LOGIN_WORDS = ("login", "signin", "verify", "secure", "account", "update", "wallet", "auth", "webscr", "confirm", "banking")
DANGEROUS_ATT_EXTS = (".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar", ".msi", ".iso", ".html", ".htm", ".zip", ".rar")


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def _safe_url_host_path(url: str) -> tuple[str, str, str, str]:
    try:
        p = urlparse(url)
        return (p.scheme or "").lower(), (p.hostname or "").lower(), (p.path or "").lower(), (p.query or "").lower()
    except ValueError:
        return "http", "", "", ""


def extract_features_from_record(
    sender_raw: str,
    receiver_raw: str,
    subject: str,
    body: str,
    html_text: str = "",
    links_override: list[dict] | None = None,
    urls_flag: int | None = None,
) -> dict:
    s_raw = "" if sender_raw is None else str(sender_raw)
    r_raw = "" if receiver_raw is None else str(receiver_raw)
    subj = "" if subject is None else str(subject)
    b_txt = "" if body is None else str(body)
    h_txt = "" if html_text is None else str(html_text)
    combined_body = f"{b_txt}\n{h_txt}" if h_txt else b_txt

    _, from_addr = parseaddr(s_raw)
    _, to_addr = parseaddr(r_raw)
    from_addr = from_addr.lower().strip()
    to_addr = to_addr.lower().strip()

    has_at = "@" in from_addr
    local_part, from_domain = from_addr.split("@", 1) if has_at else ("", "")
    to_domain = to_addr.split("@", 1)[1] if "@" in to_addr else ""

    sub_str, dom_label, suf_str, reg_domain = split_domain_parts_fast(from_domain)
    _, _, _, to_reg_domain = split_domain_parts_fast(to_domain)
    tld = suf_str.split(".")[-1].lower() if suf_str else ""

    sender_missing_or_malformed = int(not has_at or "." not in from_domain)
    sender_local_len = min(len(local_part), 40)
    sender_local_digits_ratio = (sum(c.isdigit() for c in local_part) / len(local_part)) if local_part else 0.0
    sender_local_special_ratio = (sum(not c.isalnum() for c in local_part) / len(local_part)) if local_part else 0.0
    sender_domain_len = min(len(from_domain), 60)
    sender_subdomain_depth = min(len(sub_str.split(".")) if sub_str else 0, 5)
    sender_domain_digits = min(sum(c.isdigit() for c in dom_label), 10)
    sender_domain_hyphens = min(dom_label.count("-"), 5)
    sender_domain_entropy = _shannon_entropy(dom_label)
    sender_is_risky_tld = int(tld in RISKY_TLDS)
    sender_receiver_same_domain = int(bool(reg_domain and to_reg_domain and reg_domain == to_reg_domain))

    extracted_urls: list[str] = []
    if links_override is not None:
        for item in links_override:
            href = (item.get("href") or "").strip()
            if href:
                extracted_urls.append(href)
    else:
        for href, _ in ANCHOR_RE.findall(combined_body):
            extracted_urls.append(href.strip())
        for u in URL_RE.findall(combined_body):
            extracted_urls.append(u.rstrip(".,;:!?"))

    unique_urls = list(dict.fromkeys(extracted_urls))[:20]
    num_links = len(unique_urls)
    if num_links == 0 and urls_flag and int(urls_flag) > 0:
        num_links = int(urls_flag)

    link_domains = set()
    any_risky_link_tld = 0
    any_at_symbol = 0
    max_url_len = 0
    max_url_sub = 0
    max_url_digits_ratio = 0.0
    max_url_entropy = 0.0
    url_has_login_path = 0
    url_has_query_params = 0

    for u in unique_urls:
        _, host, path_l, query_l = _safe_url_host_path(u)
        u_sub, _, u_suf, u_reg = split_domain_parts_fast(host)
        u_tld = u_suf.split(".")[-1].lower() if u_suf else ""
        if u_reg:
            link_domains.add(u_reg)
        if u_tld in RISKY_TLDS:
            any_risky_link_tld = 1
        if "@" in u:
            any_at_symbol = 1
        u_clip = u[:250]
        max_url_len = max(max_url_len, len(u_clip))
        if u_sub:
            max_url_sub = max(max_url_sub, min(len(u_sub.split(".")), 5))
        if u_clip:
            max_url_digits_ratio = max(max_url_digits_ratio, sum(c.isdigit() for c in u_clip) / len(u_clip))
            max_url_entropy = max(max_url_entropy, _shannon_entropy(u_clip))
        pq = f"{path_l}?{query_l}"
        if any(kw in pq for kw in LOGIN_WORDS):
            url_has_login_path = 1
        if query_l:
            url_has_query_params = 1

    # Structural formatting metadata (no word dictionaries!)
    alpha_subj = [c for c in subj if c.isalpha()]
    subject_uppercase_ratio = (sum(c.isupper() for c in alpha_subj) / len(alpha_subj)) if alpha_subj else 0.0
    subject_has_exclam_or_currency = int(any(ch in subj for ch in ("!", "$", "€", "£", "%")))

    sample_b = b_txt[:2000]
    body_non_ascii_ratio = (sum(ord(c) > 127 for c in sample_b) / len(sample_b)) if sample_b else 0.0

    return {
        "sender_local_len": sender_local_len,
        "sender_local_digits_ratio": float(sender_local_digits_ratio),
        "sender_local_special_ratio": float(sender_local_special_ratio),
        "sender_domain_len": sender_domain_len,
        "sender_subdomain_depth": sender_subdomain_depth,
        "sender_domain_digits": sender_domain_digits,
        "sender_domain_hyphens": sender_domain_hyphens,
        "sender_domain_entropy": float(sender_domain_entropy),
        "num_links_log": float(math.log1p(num_links)),
        "num_unique_link_domains": min(len(link_domains), 10),
        "max_url_length_log": float(math.log1p(max_url_len)),
        "max_url_subdomains": max_url_sub,
        "max_url_digits_ratio": float(max_url_digits_ratio),
        "max_url_entropy": float(max_url_entropy),
        "subject_uppercase_ratio": float(subject_uppercase_ratio),
        "body_non_ascii_ratio": float(body_non_ascii_ratio),
        "sender_missing_or_malformed": sender_missing_or_malformed,
        "sender_is_risky_tld": sender_is_risky_tld,
        "sender_receiver_same_domain": sender_receiver_same_domain,
        "any_risky_link_tld": any_risky_link_tld,
        "any_at_symbol_url": any_at_symbol,
        "url_has_login_path": url_has_login_path,
        "url_has_query_params": url_has_query_params,
        "subject_has_exclam_or_currency": subject_has_exclam_or_currency,
    }


def extract_feature_vector_from_parsed(parsed_email: dict) -> dict:
    return extract_features_from_record(
        sender_raw=parsed_email.get("from_raw", ""),
        receiver_raw=parsed_email.get("to_raw", ""),
        subject=parsed_email.get("subject", ""),
        body=parsed_email.get("body_text", ""),
        html_text=parsed_email.get("html_text", ""),
        links_override=parsed_email.get("links", []),
    )


# Официални домейни, на които форма за парола е нормална (истинска страница за вход)
TRUSTED_LOGIN_DOMAINS = set(PROTECTED_BRANDS.values()) | {
    "github.com", "gitlab.com", "live.com", "microsoftonline.com", "office.com", "outlook.com",
    "yahoo.com", "linkedin.com", "dropbox.com", "twitter.com", "x.com", "youtube.com",
    "abv.bg", "dir.bg", "icloud.com", "proton.me",
}


def password_page_is_trusted(final_url: str, live_dns: bool = True) -> tuple[bool, str]:
    """
    Форма за парола е подозрителна само на непознат/нов сайт. На официален или дълго съществуващ
    HTTPS домейн (github.com/login, accounts.google.com) тя е нормална и не се брои за риск.
    """
    try:
        pu = urlparse(final_url or "")
        host, scheme = (pu.hostname or "").lower(), pu.scheme.lower()
    except ValueError:
        return False, ""
    if scheme != "https" or not host:
        return False, ""
    _, label, suf, reg = split_domain_parts(host)
    if reg in TRUSTED_LOGIN_DOMAINS:
        return True, f"официален домейн {reg}"
    if suf.split(".")[-1] in RISKY_TLDS or detect_brand_spoof("", label, reg)[0]:
        return False, ""
    if live_dns:
        age = _get_domain_age_days(reg)
        if age >= 365:
            return True, f"{reg} съществува от {age} дни"
    return False, ""


def compute_live_security_layers(
    parsed_email: dict,
    domain_info: dict,
    sandbox_reports: list[dict],
    features: dict,
    live_dns: bool = True,
) -> tuple[float, float, list[str], bool]:
    infra_score = 0.0
    sandbox_score = 0.0
    reasons: list[str] = []

    attachments = parsed_email.get("attachments", [])
    has_dangerous_att = any(str(a).lower().endswith(DANGEROUS_ATT_EXTS) for a in attachments)
    age = domain_info.get("domain_age_days", -1)
    domain_is_new = 0 <= age < 60

    if domain_info.get("brand_spoof"):
        infra_score += 0.55
        reasons.append(f"Имитация на защитена марка ({domain_info.get('spoofed_brand')}) от неофициален домейн ({domain_info.get('registered_domain')})")
    if not domain_info.get("mx_valid", 1):
        infra_score += 0.35
        reasons.append(f"Домейнът на подателя ({domain_info.get('from_domain')}) няма валиден MX/DNS запис")
    if not domain_info.get("dns_has_spf", 1):
        infra_score += 0.15
        reasons.append("Липсва SPF запис в DNS на домейна")
    if not domain_info.get("dns_has_dmarc", 1):
        infra_score += 0.12
        reasons.append("Липсва DMARC политика в DNS на домейна")
    if domain_info.get("header_spf_fail") or domain_info.get("header_dkim_fail") or domain_info.get("header_dmarc_fail"):
        infra_score += 0.45
        reasons.append("Неуспешна автентикация в хедърите (SPF/DKIM/DMARC fail)")
    if domain_info.get("reply_to_mismatch") or domain_info.get("return_path_mismatch"):
        infra_score += 0.25
        reasons.append("Несъответствие между From и Reply-To / Return-Path домейните")
    if domain_is_new:
        infra_score += 0.35
        reasons.append(f"Новорегистриран домейн ({age} дни)")
    if domain_info.get("is_risky_tld") or features.get("any_risky_link_tld"):
        infra_score += 0.25
        reasons.append("Високорисков домейн от първо ниво (TLD като .xyz / .top / .online / .icu)")
    if parsed_email.get("href_text_mismatch"):
        infra_score += 0.45
        reasons.append("Подвеждащ хиперлинк: видимият текст показва друг домейн от реалния <a href>")
    if parsed_email.get("has_html_form"):
        infra_score += 0.30
        reasons.append("Вградена HTML форма директно в тялото на имейла")
    if has_dangerous_att:
        infra_score += 0.45
        reasons.append("Прикачен изпълним или архивен файл")

    for rep in sandbox_reports:
        mode = rep.get("mode", "sandbox")
        if rep.get("triggers_download"):
            sandbox_score += 0.75
            reasons.append(f"Sandbox ({mode}): Линкът инициира изтегляне на файл ({rep.get('download_filename') or rep.get('final_url')})")
        if rep.get("has_password_input"):
            trusted, why = password_page_is_trusted(rep.get("final_url", ""), live_dns=live_dns)
            rep["password_page_trusted"] = why if trusted else ""
            if not trusted:
                sandbox_score += 0.55
                reasons.append(f"Sandbox ({mode}): Отворената страница съдържа форма за въвеждане на парола ({rep.get('final_url')})")
        if rep.get("external_form_action"):
            sandbox_score += 0.50
            reasons.append(f"Sandbox ({mode}): Формата изпраща данни към външен домейн")
        if rep.get("domain_changed"):
            sandbox_score += 0.35
            reasons.append(f"Sandbox ({mode}): Линкът пренасочва към друг домейн ({rep.get('input_url')} -> {rep.get('final_url')})")
        elif rep.get("redirect_count", 0) >= 2:
            sandbox_score += 0.25
            reasons.append(f"Sandbox ({mode}): Верига от {rep.get('redirect_count')} пренасочвания")
        if rep.get("is_shortener"):
            sandbox_score += 0.35
            reasons.append(f"Sandbox ({mode}): Използван URL съкратител ({rep.get('input_url')}), прикриващ крайната цел")
        if rep.get("is_ip_url"):
            sandbox_score += 0.40
            reasons.append(f"Sandbox ({mode}): Линкът сочи директно към IP адрес вместо домейн")
        if rep.get("blocked_private_target"):
            sandbox_score += 0.30
            reasons.append(f"Sandbox ({mode}): Линкът сочи към локален/вътрешен мрежов адрес ({rep.get('input_url')})")
        # Ако страницата не се е отворила, гледаме схемата на самия линк (иначе всеки недостъпен https линк би бил "HTTP")
        insecure = (not rep.get("https_final", True)) if rep.get("reachable", True) \
            else str(rep.get("input_url", "")).lower().startswith("http://")
        if insecure and not rep.get("is_ip_url") and not rep.get("blocked_private_target"):
            sandbox_score += 0.15
            reasons.append(f"Sandbox ({mode}): Некриптиран HTTP линк без валиден HTTPS")

    infra_score = min(1.0, infra_score)
    sandbox_score = min(1.0, sandbox_score)

    verified_trusted = (
        infra_score == 0.0
        and sandbox_score == 0.0
        and bool(domain_info.get("mx_valid"))
        and bool(domain_info.get("dns_has_spf"))
        and bool(domain_info.get("dns_has_dmarc"))
        and (age == -1 or age >= 365)
    )
    return infra_score, sandbox_score, reasons, verified_trusted
