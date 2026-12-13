import re
import threading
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
    # Сравняваме по цели думи/токени, иначе "chase" се намира в "purchase", "apple" в "pineapple" и т.н.
    name_tokens = set(re.split(r"[^a-z0-9]+", fn)) - {""}
    dom_tokens = [t for t in re.split(r"[^a-z0-9]+", norm_dom) if t]
    for brand, official_domain in PROTECTED_BRANDS.items():
        if reg_domain == official_domain:
            continue
        if brand in name_tokens:
            return 1, brand
        if brand in dom_tokens or norm_dom.startswith(brand):
            return 1, brand
        if len(brand) >= 5 and any(
            len(t) >= 4 and abs(len(t) - len(brand)) <= 1 and _levenshtein(t, brand) <= 1 for t in dom_tokens
        ):
            return 1, brand
    return 0, ""


def _dns_resolve(qname: str, rtype: str, timeout: float = 2.5) -> list | None:
    """
    Списък с отговори (празен = записът наистина ЛИПСВА) или None = не можахме да проверим
    (няма интернет, DNS сървърът не отговаря, няма dnspython). Важно е да не бъркаме двете:
    без интернет всеки легитимен домейн иначе би изглеждал като "без MX/SPF/DMARC".
    """
    if dns is None:
        return None
    try:
        resolver = dns.resolver.Resolver()
        resolver.lifetime = timeout
        resolver.timeout = timeout
        return list(resolver.resolve(qname, rtype))
    except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
        return []
    except Exception:
        return None


def _dns_txt(qname: str, timeout: float = 2.5) -> list[str] | None:
    answers = _dns_resolve(qname, "TXT", timeout)
    if answers is None:
        return None
    return [b"".join(r.strings).decode("utf-8", errors="ignore") for r in answers]


def _dns_mx_exists(domain: str, timeout: float = 2.5) -> bool | None:
    """True/False, или None ако DNS не може да бъде проверен."""
    mx = _dns_resolve(domain, "MX", timeout)
    if mx is None:
        return None
    if mx:
        return True
    # Без MX пощата може да се доставя и директно към A записа (RFC 5321)
    a = _dns_resolve(domain, "A", timeout)
    if a is None:
        return None
    return bool(a)


def _get_domain_age_days(reg_domain: str, timeout: float = 8.0) -> int:
    """Възраст на домейна в дни; -1 ако е неизвестна. Никога не чака повече от timeout секунди."""
    if whois is None or not reg_domain:
        return -1
    box: dict = {}

    def worker():
        try:
            box["w"] = whois.whois(reg_domain, timeout=int(timeout))
        except TypeError:  # по-стари версии на python-whois без параметър timeout
            box["w"] = whois.whois(reg_domain)
        except Exception:
            pass

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout)
    w = box.get("w")
    if w is None:
        return -1
    try:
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

    # Сравняваме регистрираните домейни: bounce@mail.github.com спрямо notifications@github.com не е несъответствие
    reply_reg = split_domain_parts(reply_domain)[3] if reply_domain else ""
    return_reg = split_domain_parts(return_domain)[3] if return_domain else ""
    reply_mismatch = int(bool(reply_reg and reg_domain and reply_reg != reg_domain))
    return_mismatch = int(bool(return_reg and reg_domain and return_reg != reg_domain))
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

    # 1 = неутрално (не броим като риск), когато проверката е изключена или не може да се направи
    mx_valid = 1
    dns_has_spf = 1
    dns_has_dmarc = 1
    domain_age_days = -1
    dns_unavailable = 0

    if live_dns and reg_domain and not has_ip_domain:
        mx = _dns_mx_exists(reg_domain)
        if mx is None:
            # DNS не отговаря (няма интернет / блокиран DNS) -> пропускаме DNS/WHOIS вместо да даваме фалшив риск
            dns_unavailable = 1
        else:
            mx_valid = int(mx)
            txt_records = _dns_txt(reg_domain)
            if txt_records is not None:
                dns_has_spf = int(any("v=spf1" in t.lower() for t in txt_records))
            dmarc_records = _dns_txt(f"_dmarc.{reg_domain}")
            if dmarc_records is not None:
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
        "dns_unavailable": dns_unavailable,
    }
