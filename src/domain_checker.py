import re
import socket
from datetime import datetime, timezone

try:
    import dns.resolver
except ImportError:
    dns = None

try:
    import tldextract
except ImportError:
    tldextract = None

try:
    import whois
except Exception:
    whois = None

RISKY_TLDS = {
    "xyz", "top", "club", "online", "site", "website", "icu", "vip", "work",
    "click", "link", "info", "biz", "tk", "ml", "ga", "cf", "gq", "buzz", "loan",
    "ru", "cn", "su", "pw", "cc", "ws",
}

FREE_EMAIL_PROVIDERS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "live.com",
    "mail.ru", "yandex.ru", "proton.me", "protonmail.com", "abv.bg", "dir.bg", "msn.com",
}

PROTECTED_BRANDS = {
    "paypal": "paypal.com",
    "microsoft": "microsoft.com",
    "apple": "apple.com",
    "google": "google.com",
    "amazon": "amazon.com",
    "netflix": "netflix.com",
    "facebook": "facebook.com",
    "instagram": "instagram.com",
    "dhl": "dhl.com",
    "fedex": "fedex.com",
    "revolut": "revolut.com",
    "ebay": "ebay.com",
    "chase": "chase.com",
    "citibank": "citibank.com",
    "wellsfargo": "wellsfargo.com",
    "unicredit": "unicreditbulbank.bg",
    "dsk": "dskbank.bg",
    "postbank": "postbank.bg",
    "fibank": "fibank.bg",
}

COMMON_SECOND_LEVEL = {"co.uk", "org.uk", "ac.uk", "com.au", "com.br", "co.jp", "co.in"}


def split_domain_parts_fast(host: str) -> tuple[str, str, str, str]:
    h = (host or "").lower().strip().strip(".").split(":")[0]
    if not h or re.match(r"^\d+\.\d+\.\d+\.\d+$", h):
        return "", h, "", h
    parts = [p for p in h.split(".") if p]
    if len(parts) >= 3 and f"{parts[-2]}.{parts[-1]}" in COMMON_SECOND_LEVEL:
        sub = ".".join(parts[:-3])
        dom = parts[-3]
        suf = f"{parts[-2]}.{parts[-1]}"
        return sub, dom, suf, f"{dom}.{suf}"
    if len(parts) >= 2:
        sub = ".".join(parts[:-2])
        dom = parts[-2]
        suf = parts[-1]
        return sub, dom, suf, f"{dom}.{suf}"
    return "", h, "", h


def split_domain_parts(host: str) -> tuple[str, str, str, str]:
    h = (host or "").lower().strip().split(":")[0]
    if not h or re.match(r"^\d+\.\d+\.\d+\.\d+$", h):
        return "", h, "", h
    if tldextract is not None:
        ext = tldextract.extract(h)
        reg = f"{ext.domain}.{ext.suffix}".lower() if ext.domain and ext.suffix else h
        return ext.subdomain.lower(), ext.domain.lower(), ext.suffix.lower(), reg
    return split_domain_parts_fast(h)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            temp = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[-1]


def detect_brand_spoof(from_name: str, dom_label: str, reg_domain: str) -> tuple[int, str]:
    fn = (from_name or "").lower()
    norm_dom = (
        (dom_label or "").lower()
        .replace("0", "o")
        .replace("1", "l")
        .replace("3", "e")
        .replace("4", "a")
        .replace("5", "s")
    )
    for brand, official_domain in PROTECTED_BRANDS.items():
        if reg_domain == official_domain:
            continue
        if brand in fn and reg_domain != official_domain:
            return 1, brand
        if brand in norm_dom or (len(brand) >= 5 and len(norm_dom) >= 4 and abs(len(norm_dom) - len(brand)) <= 1 and _levenshtein(norm_dom, brand) <= 1):
            return 1, brand
    return 0, ""


def _dns_txt(qname: str, timeout: float = 2.5) -> list[str]:
    if dns is None:
        return []
    resolver = dns.resolver.Resolver()
    resolver.lifetime = timeout
    resolver.timeout = timeout
    try:
        answers = resolver.resolve(qname, "TXT")
        return [b"".join(r.strings).decode("utf-8", errors="ignore") for r in answers]
    except Exception:
        return []


def _dns_mx_exists(domain: str, timeout: float = 2.5) -> bool:
    if dns is not None:
        resolver = dns.resolver.Resolver()
        resolver.lifetime = timeout
        resolver.timeout = timeout
        try:
            answers = resolver.resolve(domain, "MX")
            return len(answers) > 0
        except Exception:
            pass
    try:
        socket.gethostbyname(domain)
        return True
    except Exception:
        return False


def _get_domain_age_days(reg_domain: str) -> int:
    if whois is None or not reg_domain:
        return -1
    try:
        w = whois.whois(reg_domain)
        cdate = w.creation_date
        if isinstance(cdate, list):
            cdate = cdate[0]
        if isinstance(cdate, datetime):
            if cdate.tzinfo is None:
                cdate = cdate.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            return max(0, (now - cdate).days)
    except Exception:
        pass
    return -1


def check_domain_and_headers(parsed_email: dict, live_dns: bool = True) -> dict:
    from_domain = (parsed_email.get("from_domain") or "").lower().strip()
    reply_domain = (parsed_email.get("reply_to_domain") or "").lower().strip()
    return_domain = (parsed_email.get("return_path_domain") or "").lower().strip()
    from_name = (parsed_email.get("from_name") or "").lower()
    auth_hdr = (parsed_email.get("auth_results_header") or "").lower()
    spf_hdr = (parsed_email.get("received_spf_header") or "").lower()

    sub_str, dom_label, suf_str, reg_domain = split_domain_parts(from_domain)
    tld = suf_str.split(".")[-1].lower() if suf_str else ""

    reply_mismatch = int(bool(reply_domain and from_domain and reply_domain != from_domain))
    return_mismatch = int(bool(return_domain and from_domain and return_domain != from_domain))
    is_free_provider = int(reg_domain in FREE_EMAIL_PROVIDERS)
    is_risky_tld = int(tld in RISKY_TLDS)
    has_ip_domain = int(bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", from_domain)))
    subdomain_depth = len(sub_str.split(".")) if sub_str else 0
    domain_digits = sum(ch.isdigit() for ch in dom_label)
    domain_hyphens = dom_label.count("-")

    brand_spoof, spoofed_brand = detect_brand_spoof(from_name, dom_label, reg_domain)

    header_spf_fail = int("spf=fail" in auth_hdr or "spf=softfail" in auth_hdr or spf_hdr.startswith("fail"))
    header_dkim_fail = int("dkim=fail" in auth_hdr)
    header_dmarc_fail = int("dmarc=fail" in auth_hdr)

    mx_valid = 1
    dns_has_spf = 1
    dns_has_dmarc = 1
    domain_age_days = -1

    if live_dns and reg_domain and not has_ip_domain:
        mx_valid = int(_dns_mx_exists(reg_domain))
        txt_records = _dns_txt(reg_domain)
        dns_has_spf = int(any("v=spf1" in t.lower() for t in txt_records))
        dmarc_records = _dns_txt(f"_dmarc.{reg_domain}")
        dns_has_dmarc = int(any("v=dmarc1" in t.lower() for t in dmarc_records))
        domain_age_days = _get_domain_age_days(reg_domain)
    elif has_ip_domain or not reg_domain:
        mx_valid = 0
        dns_has_spf = 0
        dns_has_dmarc = 0

    return {
        "from_domain": from_domain,
        "registered_domain": reg_domain,
        "tld": tld,
        "mx_valid": mx_valid,
        "dns_has_spf": dns_has_spf,
        "dns_has_dmarc": dns_has_dmarc,
        "header_spf_fail": header_spf_fail,
        "header_dkim_fail": header_dkim_fail,
        "header_dmarc_fail": header_dmarc_fail,
        "reply_to_mismatch": reply_mismatch,
        "return_path_mismatch": return_mismatch,
        "is_free_provider": is_free_provider,
        "is_risky_tld": is_risky_tld,
        "has_ip_domain": has_ip_domain,
        "subdomain_depth": subdomain_depth,
        "domain_digits": domain_digits,
        "domain_hyphens": domain_hyphens,
        "brand_spoof": brand_spoof,
        "spoofed_brand": spoofed_brand,
        "domain_age_days": domain_age_days,
    }
