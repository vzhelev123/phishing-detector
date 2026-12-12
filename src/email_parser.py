import email
from email import policy
from email.utils import parseaddr
from html.parser import HTMLParser
import re
from pathlib import Path

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

URL_REGEX = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)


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


def parse_raw_email(raw_bytes: bytes) -> dict:
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)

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

    if msg.is_multipart():
        for part in msg.walk():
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
                plain_text = soup.get_text(" ", strip=True)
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
                plain_text = " ".join(insp.text_chunks)

        for item in links:
            vis_urls = URL_REGEX.findall(item["visible_text"])
            if vis_urls:
                v_dom = re.sub(r"^https?://", "", vis_urls[0]).split("/")[0].lower()
                h_dom = re.sub(r"^https?://", "", item["href"]).split("/")[0].lower()
                if v_dom and h_dom and v_dom != h_dom:
                    href_text_mismatch = 1

    # Add plain-text URLs EXCEPT deceptive decoy URLs that only appeared as visible text of an <a> tag
    seen_hrefs = {item["href"] for item in links}
    for u in URL_REGEX.findall(plain_text):
        u_clean = u.rstrip(".,;:!?")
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
    }


def parse_eml_file(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    parsed = parse_raw_email(raw)
    parsed["source_file"] = str(path)
    return parsed
