import argparse
import imaplib
import json
import os
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path=".env"):
        p = Path(dotenv_path)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from src.email_parser import parse_raw_email
from src.domain_checker import check_domain_and_headers
from src.sandbox_runner import inspect_email_links, docker_sandbox_available
from src.feature_extractor import extract_feature_vector_from_parsed, compute_live_security_layers
from src.nn_model import load_bundle, predict_single_feature_dict


def inspect_raw_bytes(
    raw_bytes: bytes,
    model,
    scaler,
    meta: dict,
    live_dns: bool = True,
    use_docker: bool = True,
    source_label: str = "email",
) -> dict:
    parsed = parse_raw_email(raw_bytes)
    dom_info = check_domain_and_headers(parsed, live_dns=live_dns)
    sb_reports = inspect_email_links(parsed["links"], use_docker=use_docker, max_links=3)
    feats = extract_feature_vector_from_parsed(parsed)

    nn_prob = predict_single_feature_dict(model, scaler, feats)
    infra_risk, sandbox_risk, reasons, verified_trusted = compute_live_security_layers(
        parsed, dom_info, sb_reports, feats
    )

    live_max = max(infra_risk, sandbox_risk)
    if verified_trusted:
        final_risk = min(0.35, 0.35 * nn_prob)
    else:
        final_risk = max(live_max, 0.50 * nn_prob + 0.50 * live_max)

    if final_risk >= 0.70 or len(reasons) >= 3:
        verdict = "PHISHING / SCAM"
    elif final_risk >= 0.40 or len(reasons) >= 1:
        verdict = "SUSPICIOUS (Изисква внимание)"
    else:
        verdict = "SAFE (Легитимен имейл)"

    print("=" * 76)
    print(f"ИЗТОЧНИК : {source_label}")
    print(f"ОТ (From): {parsed['from_raw']}")
    if parsed["reply_to_addr"]:
        print(f"Reply-To : {parsed['reply_to_addr']}")
    print(f"ОТНОСНО  : {parsed['subject']}")
    print("-" * 76)
    print(f"[Слой 1 - Домейн & DNS/WHOIS] {dom_info['registered_domain']} | MX={dom_info['mx_valid']} | SPF={dom_info['dns_has_spf']} | DMARC={dom_info['dns_has_dmarc']} | Възраст={dom_info['domain_age_days']} дни | Риск={infra_risk*100:.0f}%")
    print(f"[Слой 2 - Docker URL Sandbox] Открити линкове: {len(parsed['links'])} | Риск={sandbox_risk*100:.0f}%")
    for idx, rep in enumerate(sb_reports, 1):
        print(f"    Link {idx} [{rep.get('mode')}]: {rep.get('input_url')} -> {rep.get('final_url')} | redirects={rep.get('redirect_count')} | pw_form={rep.get('has_password_input')} | download={rep.get('triggers_download')}")
    print(f"[Слой 3 - Невронна мрежа ({meta.get('dataset', 'NN')})] Вероятност за фишинг: {nn_prob*100:.2f}%")
    print("-" * 76)
    print(f"КРАЕН КОМБИНИРАН РИСК: {final_risk*100:.1f}%  -->  ПРИСЪДА: {verdict}")
    if reasons:
        print("Открити технически индикатори:")
        for r in reasons:
            print(f"  - {r}")
    else:
        print("Няма открити технически индикатори за измама.")
    print("=" * 76)

    return {
        "source": source_label,
        "from": parsed["from_raw"],
        "subject": parsed["subject"],
        "nn_probability": round(nn_prob, 4),
        "infra_risk": round(infra_risk, 4),
        "sandbox_risk": round(sandbox_risk, 4),
        "final_risk": round(final_risk, 4),
        "verdict": verdict,
        "reasons": reasons,
        "domain_analysis": dom_info,
        "sandbox_reports": sb_reports,
    }


def monitor_imap_inbox(model, scaler, meta: dict, live_dns: bool, use_docker: bool, base_dir: Path, poll_sec: int = 4):
    load_dotenv(base_dir / ".env")
    host = os.getenv("IMAP_HOST", "imap.gmail.com")
    port = int(os.getenv("IMAP_PORT", "993"))
    user = os.getenv("IMAP_USER", "").strip()
    password = os.getenv("IMAP_PASS", "").strip()

    if not user or not password:
        raise RuntimeError(
            "Липсват IMAP_USER и IMAP_PASS! Създайте .env файл (виж .env.example) с Gmail адрес и App Password."
        )

    print(f"Свързване към {host} като {user}...")
    mail = imaplib.IMAP4_SSL(host, port)
    mail.login(user, password)
    mail.select("INBOX")

    _, initial_data = mail.search(None, "UNSEEN")
    seen_ids = set(initial_data[0].split()) if initial_data and initial_data[0] else set()

    print(f"Готово! Слушам пощенската кутия {user} за нови имейли (на всеки {poll_sec} сек)...")
    print("Пратете имейл към този адрес сега (Ctrl+C за спиране).\n")

    try:
        while True:
            mail.select("INBOX")
            _, data = mail.search(None, "UNSEEN")
            ids = data[0].split() if data and data[0] else []
            for msg_id in ids:
                if msg_id in seen_ids:
                    continue
                seen_ids.add(msg_id)
                _, msg_data = mail.fetch(msg_id, "(RFC822)")
                for part in msg_data:
                    if isinstance(part, tuple):
                        inspect_raw_bytes(
                            part[1],
                            model,
                            scaler,
                            meta,
                            live_dns=live_dns,
                            use_docker=use_docker,
                            source_label=f"LIVE IMAP ({user})",
                        )
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        print("\nСпиране на мониторинга.")
    finally:
        try:
            mail.logout()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="3-слоен анализ на имейл (DNS/WHOIS + Docker Sandbox + Невронна мрежа)")
    parser.add_argument("--eml", type=str, help="Път до .eml файл за локална проверка")
    parser.add_argument("--folder", type=str, help="Папка с .eml файлове за пакетна проверка")
    parser.add_argument("--imap", action="store_true", help="Слуша реална пощенска кутия за новоизпратени имейли")
    parser.add_argument("--no-dns", action="store_true", help="Изключва живите DNS/WHOIS заявки")
    parser.add_argument("--no-docker", action="store_true", help="Изключва Docker Sandbox (ползва статичен URL анализ)")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    model, scaler, meta = load_bundle(base_dir / "models")

    use_docker = not args.no_docker
    if use_docker and not docker_sandbox_available():
        print("[Инфо] Docker образът 'phishing-url-sandbox:latest' не е наличен -> ползва се статичен URL анализатор.\n")
        use_docker = False

    if args.imap:
        monitor_imap_inbox(model, scaler, meta, live_dns=not args.no_dns, use_docker=use_docker, base_dir=base_dir)
    elif args.eml:
        p = Path(args.eml)
        if not p.is_absolute():
            p = base_dir / p
        inspect_raw_bytes(p.read_bytes(), model, scaler, meta, live_dns=not args.no_dns, use_docker=use_docker, source_label=p.name)
    elif args.folder:
        fdir = Path(args.folder)
        if not fdir.is_absolute():
            fdir = base_dir / fdir
        reports = []
        for eml_file in sorted(fdir.glob("*.eml")):
            rep = inspect_raw_bytes(
                eml_file.read_bytes(), model, scaler, meta,
                live_dns=not args.no_dns, use_docker=use_docker, source_label=eml_file.name
            )
            reports.append(rep)
        out_json = base_dir / "results" / "eml_scan_report.json"
        out_json.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nПълният JSON отчет е записан в: {out_json}")
    else:
        sample_dir = base_dir / "sample_emails"
        for eml_file in sorted(sample_dir.glob("*.eml")):
            inspect_raw_bytes(
                eml_file.read_bytes(), model, scaler, meta,
                live_dns=not args.no_dns, use_docker=use_docker, source_label=eml_file.name
            )


if __name__ == "__main__":
    main()
