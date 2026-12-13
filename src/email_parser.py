import email
from email import policy
from email.utils import parseaddr
from html.parser import HTMLParser
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from src.domain_checker import split_domain_parts

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

URL_REGEX = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)


def unwrap_url(url: str) -> str:
    """
    Разопакова линкове, пренаписани от защитни системи, до истинската цел:
      * Microsoft 365 Safe Links:  https://eur01.safelinks.protection.outlook.com/?url=<цел>&data=...
      * Google redirect:           https://www.google.com/url?q=<цел>
      * Proofpoint URL Defense v2/v3
    Иначе sandbox-ът би проверил сайта на Microsoft/Google вместо истинския линк.
    """
    try:
        pu = urlparse(url)
        host = (pu.hostname or "").lower()
        qs = parse_qs(pu.query)
        if host.endswith("safelinks.protection.outlook.com") and qs.get("url"):
            return qs["url"][0]
        if (host == "google.com" or host.endswith(".google.com")) and pu.path == "/url":
            target = (qs.get("q") or qs.get("url") or [""])[0]
            if target.startswith(("http://", "https://")):
                return target
        if host.endswith("urldefense.com") and "/v3/__" in url:
            m = re.search(r"/v3/__(.+?)__;", url)
            if m:
                return m.group(1)
        if host.endswith("urldefense.proofpoint.com") and qs.get("u"):
            return unquote(qs["u"][0].replace("-", "%").replace("_", "/"))
    except ValueError:
        pass
    return url


class _FallbackHTMLInspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.has_form = False
        self.has_hidden = False
        self.has_script_iframe = False
        self.text_chunks = []
        self._in_a = False
        self._cur_href = ""
        self._cur_a_text = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        attr_dict = {k.lower(): (v or "") for k, v in attrs}
        if t == "form":
            self.has_form = True
        if t in ("script", "iframe"):
            self.has_script_iframe = True
        style = attr_dict.get("style", "")
        if re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", style, re.I):
            self.has_hidden = True
        if t == "a" and "href" in attr_dict:
            self._in_a = True
            self._cur_href = attr_dict["href"].strip()
            self._cur_a_text = []

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self._in_a:
            vis = " ".join(self._cur_a_text).strip()
            if self._cur_href.startswith(("http://", "https://")):
                self.links.append({"href": self._cur_href, "visible_text": vis})
            self._in_a = False
            self._cur_href = ""
            self._cur_a_text = []

    def handle_data(self, data):
        s = data.strip()
        if s:
            if not self._in_a:
                self.text_chunks.append(s)
            else:
                self._cur_a_text.append(s)


def _parse_message(msg, skip_nested: bool = False) -> dict:

    from_raw = str(msg.get("From", ""))
    to_raw = str(msg.get("To", ""))
    reply_to_raw = str(msg.get("Reply-To", ""))
    return_path_raw = str(msg.get("Return-Path", ""))
    subject = str(msg.get("Subject", ""))
    auth_results = str(msg.get("Authentication-Results", ""))
    received_spf = str(msg.get("Received-SPF", ""))
    received_headers = msg.get_all("Received", []) or []

    from_name, from_addr = parseaddr(from_raw)
    _, to_addr = parseaddr(to_raw)
    _, reply_to_addr = parseaddr(reply_to_raw)
    _, return_path_addr = parseaddr(return_path_raw)

    from_addr = from_addr.lower().strip()
    to_addr = to_addr.lower().strip()
    reply_to_addr = reply_to_addr.lower().strip()
    return_path_addr = return_path_addr.lower().strip()

    from_domain = from_addr.split("@")[-1] if "@" in from_addr else ""
    to_domain = to_addr.split("@")[-1] if "@" in to_addr else ""
    reply_to_domain = reply_to_addr.split("@")[-1] if "@" in reply_to_addr else ""
    return_path_domain = return_path_addr.split("@")[-1] if "@" in return_path_addr else ""

    plain_parts = []
    html_parts = []
    attachments = []

    # Части вътре в прикачен имейл (message/rfc822) се пропускат, когато той се анализира отделно
    nested_ids = set()
    if skip_nested and msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "message/rfc822":
                nested_ids.update(id(sp) for sp in part.walk())

    if msg.is_multipart():
        for part in msg.walk():
            if id(part) in nested_ids or part.get_content_maintype() == "multipart":
                continue
            cdisp = str(part.get_content_disposition() or "")
            ctype = part.get_content_type()
            fname = part.get_filename()
            if fname or "attachment" in cdisp.lower():
                attachments.append(fname or "unnamed_attachment")
                continue
            try:
                payload = part.get_content()
            except Exception:
                raw_p = part.get_payload(decode=True) or b""
                payload = raw_p.decode("utf-8", errors="ignore")

            if ctype == "text/plain" and isinstance(payload, str):
                plain_parts.append(payload)
            elif ctype == "text/html" and isinstance(payload, str):
                html_parts.append(payload)
    else:
        ctype = msg.get_content_type()
        try:
            payload = msg.get_content()
        except Exception:
            raw_p = msg.get_payload(decode=True) or b""
            payload = raw_p.decode("utf-8", errors="ignore")
        if ctype == "text/html" and isinstance(payload, str):
            html_parts.append(payload)
        elif isinstance(payload, str):
            plain_parts.append(payload)

    plain_text = "\n".join(plain_parts).strip()
    html_text = "\n".join(html_parts).strip()

    links = []
    anchor_visible_urls = set()
    href_text_mismatch = 0
    has_html_form = 0
    has_hidden_elements = 0
    has_script_or_iframe = 0

    if html_text:
        if BeautifulSoup is not None:
            soup = BeautifulSoup(html_text, "html.parser")
            if soup.find("form"):
                has_html_form = 1
            if soup.find(["script", "iframe"]):
                has_script_or_iframe = 1
            if soup.find(attrs={"style": re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)}):
                has_hidden_elements = 1
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                vis = a.get_text(" ", strip=True)
                if href.startswith(("http://", "https://")):
                    links.append({"href": href, "visible_text": vis})
                    for vu in URL_REGEX.findall(vis):
                        anchor_visible_urls.add(vu.rstrip(".,;:!?"))
            if not plain_text:
                plain_text = soup.get_text("\n", strip=True)  # по редове: нужно за откриване на препратени писма
        else:
            insp = _FallbackHTMLInspector()
            insp.feed(html_text)
            has_html_form = int(insp.has_form)
            has_hidden_elements = int(insp.has_hidden)
            has_script_or_iframe = int(insp.has_script_iframe)
            links.extend(insp.links)
            for item in insp.links:
                for vu in URL_REGEX.findall(item["visible_text"]):
                    anchor_visible_urls.add(vu.rstrip(".,;:!?"))
            if not plain_text:
                plain_text = "\n".join(insp.text_chunks)

        for item in links:
            item["href"] = unwrap_url(item["href"])
        for item in links:
            vis_urls = URL_REGEX.findall(item["visible_text"])
            if vis_urls:
                v_dom = split_domain_parts(re.sub(r"^https?://", "", vis_urls[0]).split("/")[0])[3]
                h_dom = split_domain_parts(re.sub(r"^https?://", "", item["href"]).split("/")[0])[3]
                # сравняваме регистрираните домейни (www.github.com == github.com)
                if v_dom and h_dom and v_dom != h_dom:
                    href_text_mismatch = 1

    # Add plain-text URLs EXCEPT deceptive decoy URLs that only appeared as visible text of an <a> tag
    seen_hrefs = {item["href"] for item in links}
    for u in URL_REGEX.findall(plain_text):
        u_clean = unwrap_url(u.rstrip(".,;:!?"))
        if u_clean not in seen_hrefs and u_clean not in anchor_visible_urls:
            links.append({"href": u_clean, "visible_text": u_clean})
            seen_hrefs.add(u_clean)

    return {
        "subject": subject,
        "from_raw": from_raw,
        "to_raw": to_raw,
        "from_name": from_name,
        "from_addr": from_addr,
        "to_addr": to_addr,
        "from_domain": from_domain,
        "to_domain": to_domain,
        "reply_to_addr": reply_to_addr,
        "reply_to_domain": reply_to_domain,
        "return_path_addr": return_path_addr,
        "return_path_domain": return_path_domain,
        "received_hops": len(received_headers),
        "auth_results_header": auth_results,
        "received_spf_header": received_spf,
        "has_html": int(bool(html_text)),
        "has_html_form": has_html_form,
        "has_hidden_elements": has_hidden_elements,
        "has_script_or_iframe": has_script_or_iframe,
        "href_text_mismatch": href_text_mismatch,
        "attachments": attachments,
        "links": links,
        "body_text": plain_text,
        "html_text": html_text,
        "forwarded": 0,
        "forward_type": "",
        "forwarded_by": "",
    }


# ------------------------------------------------------------------ препратени имейли

def _attached_message(msg):
    """Първият прикачен цял имейл (message/rfc822) — така препраща abv.bg и "Forward as attachment"."""
    if not msg.is_multipart():
        return None
    for part in msg.walk():
        if part.get_content_type() == "message/rfc822":
            payload = part.get_payload()
            if isinstance(payload, list) and payload:
                return payload[0]
            try:
                return part.get_content()
            except Exception:
                return None
    return None


# Маркери, които винаги означават ПРЕПРАЩАНЕ (Gmail, Zimbra, Thunderbird, Apple Mail; EN/BG)
FORWARD_MARKER_RE = re.compile(
    r"^[ \t>]*(?:-{2,}\s*(?:Forwarded message|Forwarded Message|Препратено писмо|Препратено съобщение)\s*-{2,}"
    r"|Begin forwarded message:)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
# Маркери, които се ползват и при ОТГОВОР (Roundcube, стар Outlook, Outlook с долни черти) —
# приемат се за препращане само ако темата започва с Fwd:/FW:/Пр: и т.н.
GENERIC_QUOTE_MARKER_RE = re.compile(
    r"^[ \t>]*(?:-{2,}\s*(?:Original Message|Оригинално писмо|Оригинално съобщение)\s*-{2,}|_{10,})\s*$",
    re.IGNORECASE | re.MULTILINE,
)
FORWARD_SUBJECT_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?(?:fwd?|fw|tr|wg|пр|препр|препратено)\s*[:.]", re.IGNORECASE)

_FWD_LABELS = {
    "from": "from", "от": "from",
    "subject": "subject", "относно": "subject", "тема": "subject",
    "reply-to": "reply_to", "отговор до": "reply_to",
    "to": "to", "до": "to", "към": "to",
    "cc": "cc", "копие": "cc",
    "date": "date", "дата": "date", "sent": "date", "изпратено": "date", "изпратен": "date",
}
_FWD_HEADER_RE = re.compile(
    r"^[ \t>*]*(" + "|".join(sorted(map(re.escape, _FWD_LABELS), key=len, reverse=True)) + r")\s*:\s*(.*)$",
    re.IGNORECASE,
)


def _clean_forward_addr(value: str) -> str:
    # Outlook: "Name [mailto:x@y.com]" / "Name <mailto:x@y.com>" -> "Name <x@y.com>"
    value = re.sub(r"\[mailto:([^\]]+)\]", r"<\1>", value.strip())
    value = re.sub(r"<mailto:([^>]+)>", r"<\1>", value)
    return value.replace("*", "").strip()


def _parse_header_block(lines: list[str]) -> tuple[dict, int]:
    """
    Чете блок "From: / Subject: / Date: ..." от началото на lines.
    Поддържа и формата на HTML таблиците (Roundcube, Outlook): етикет на един ред, стойност на следващия.
    Връща (хедъри, индекс на първия ред от тялото).
    """
    headers: dict = {}
    i, n, seen = 0, len(lines), False
    while i < n:
        line = lines[i]
        if not line.strip():
            if seen:
                return headers, i + 1
            i += 1
            continue
        hm = _FWD_HEADER_RE.match(line)
        if not hm:
            break
        key, value = _FWD_LABELS[hm.group(1).lower()], hm.group(2).strip()
        if not value and i + 1 < n and lines[i + 1].strip() and not _FWD_HEADER_RE.match(lines[i + 1]):
            value = lines[i + 1].strip()
            i += 1
        # "Name" и "<x@y>" понякога са на отделни редове
        if key == "from" and "@" not in value and i + 1 < n and "@" in lines[i + 1] \
                and not _FWD_HEADER_RE.match(lines[i + 1]):
            value = f"{value} {lines[i + 1].strip()}".strip()
            i += 1
        headers.setdefault(key, value)
        seen = True
        i += 1
    return headers, i


def _find_header_block_without_marker(text: str) -> int | None:
    """Outlook HTML (разделител <hr>, без текстов маркер): блок с From + поне 2 други хедъра."""
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        hm = _FWD_HEADER_RE.match(line)
        if hm and _FWD_LABELS[hm.group(1).lower()] == "from":
            headers, _ = _parse_header_block(lines[idx:idx + 14])
            if "@" in headers.get("from", "") and len(headers) >= 3:
                return sum(len(l) + 1 for l in lines[:idx])
    return None


def _inline_forward_headers(text: str, outer_subject: str = "") -> tuple[dict, str] | None:
    """Намира блока на препратеното писмо. Връща (хедъри на оригинала, тялото му) или None."""
    text = text or ""
    is_fwd_subject = bool(FORWARD_SUBJECT_RE.match(outer_subject or ""))
    start = None
    m = FORWARD_MARKER_RE.search(text)
    if m:
        start = m.end()
    elif is_fwd_subject:
        g = GENERIC_QUOTE_MARKER_RE.search(text)
        start = g.end() if g else _find_header_block_without_marker(text)
    if start is None:
        return None
    lines = text[start:].splitlines()
    headers, body_idx = _parse_header_block(lines)
    if "@" not in headers.get("from", ""):
        return None
    return headers, "\n".join(lines[body_idx:]).strip()


def _apply_original_sender(parsed: dict, from_raw: str, subject: str | None, reply_to_raw: str | None) -> None:
    from_raw = _clean_forward_addr(from_raw)
    from_name, from_addr = parseaddr(from_raw)
    from_addr = from_addr.lower().strip()
    parsed["from_raw"] = from_raw
    parsed["from_name"] = from_name
    parsed["from_addr"] = from_addr
    parsed["from_domain"] = from_addr.split("@")[-1] if "@" in from_addr else ""
    if subject is not None:
        parsed["subject"] = subject
    _, rt = parseaddr(_clean_forward_addr(reply_to_raw or ""))
    rt = rt.lower().strip()
    parsed["reply_to_addr"] = rt
    parsed["reply_to_domain"] = rt.split("@")[-1] if "@" in rt else ""
    # Хедърите за автентикация/маршрут на оригинала не се пренасят при вградено препращане
    parsed["return_path_addr"] = ""
    parsed["return_path_domain"] = ""
    parsed["auth_results_header"] = ""
    parsed["received_spf_header"] = ""


def parse_raw_email(raw_bytes: bytes) -> dict:
    """
    Парсира имейл. Ако е ПРЕПРАТЕН (напр. преподавателят препраща получен фишинг),
    анализира се ОРИГИНАЛНИЯТ подател, а не този, който го е препратил:
      * прикачен оригинал (message/rfc822) -> пълните му хедъри;
      * вградено препращане -> From/Subject/Reply-To от блока "Forwarded message".
    Линковете и прикачените файлове и от двете нива остават в анализа.
    """
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    attached = _attached_message(msg)

    if attached is not None:
        outer = _parse_message(msg, skip_nested=True)
        parsed = _parse_message(attached)
        if not parsed.get("from_addr"):
            parsed = _parse_message(msg)  # празен/повреден прикачен имейл -> анализираме обикновено
        else:
            parsed["forwarded"] = 1
            parsed["forward_type"] = "прикачен оригинал"
            parsed["forwarded_by"] = outer["from_addr"]
            seen = {l["href"] for l in parsed["links"]}
            parsed["links"] += [l for l in outer["links"] if l["href"] not in seen]
            parsed["attachments"] += outer["attachments"]
            if not parsed["to_addr"]:
                parsed["to_addr"], parsed["to_domain"], parsed["to_raw"] = outer["to_addr"], outer["to_domain"], outer["to_raw"]
            return parsed
        return parsed

    parsed = _parse_message(msg)
    found = _inline_forward_headers(parsed["body_text"], parsed["subject"])
    if found:
        headers, original_body = found
        forwarded_by = parsed["from_addr"]
        _apply_original_sender(parsed, headers["from"], headers.get("subject"), headers.get("reply_to"))
        if parsed["from_addr"]:
            parsed["forwarded"] = 1
            parsed["forward_type"] = "вградено в текста"
            parsed["forwarded_by"] = forwarded_by
            parsed["body_text"] = original_body or parsed["body_text"]
    return parsed


def parse_eml_file(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    parsed = parse_raw_email(raw)
    parsed["source_file"] = str(path)
    return parsed
