import argparse
import imaplib
import json
import os
import ssl
import sys
import time
from pathlib import Path

# Windows: конзолата/пренасочен изход често е cp1252 и гърми на кирилица -> принудително UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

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
from src.sandbox_runner import inspect_email_links, select_sandbox_mode, SANDBOX_MODES
from src.feature_extractor import extract_feature_vector_from_parsed, compute_live_security_layers
from src.nn_model import load_bundle, predict_single_feature_dict
from src.continual_learning import ContinualLearner, DEFAULT_TRAIN_EVERY


SANDBOX_LABELS = {
    "docker": "Docker контейнер",
    "local": "локален защитен Chromium",
    "static": "статичен анализ",
}


def inspect_raw_bytes(
    raw_bytes: bytes,
    model,
    scaler,
    meta: dict,
    live_dns: bool = True,
    sandbox_mode: str = "static",
    source_label: str = "email",
    learner: "ContinualLearner | None" = None,
) -> dict:
    parsed = parse_raw_email(raw_bytes)
    dom_info = check_domain_and_headers(parsed, live_dns=live_dns)
    sb_reports = inspect_email_links(parsed["links"], mode=sandbox_mode, max_links=3)
    feats = extract_feature_vector_from_parsed(parsed)

    nn_prob = predict_single_feature_dict(model, scaler, feats)
    infra_risk, sandbox_risk, reasons, verified_trusted = compute_live_security_layers(
        parsed, dom_info, sb_reports, feats, live_dns=live_dns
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
    if parsed.get("forwarded"):
        print(f"ПРЕПРАТЕН: да ({parsed['forward_type']}), препратен от {parsed['forwarded_by']}")
        print("           -> анализира се ОРИГИНАЛНИЯТ подател, а не препращачът")
    print(f"ОТ (From): {parsed['from_raw']}")
    if parsed["reply_to_addr"]:
        print(f"Reply-To : {parsed['reply_to_addr']}")
    print(f"ОТНОСНО  : {parsed['subject']}")
    print("-" * 76)
    print(f"[Слой 1 - Домейн & DNS/WHOIS] {dom_info['registered_domain']} | MX={dom_info['mx_valid']} | SPF={dom_info['dns_has_spf']} | DMARC={dom_info['dns_has_dmarc']} | Възраст={dom_info['domain_age_days']} дни | Риск={infra_risk*100:.0f}%")
    if dom_info.get("dns_unavailable"):
        print("    [!] DNS сървърът не отговаря (няма интернет?) -> DNS/WHOIS проверките са пропуснати, а не броени като липсващи.")
    print(f"[Слой 2 - URL Sandbox ({SANDBOX_LABELS.get(sandbox_mode, sandbox_mode)})] Открити линкове: {len(parsed['links'])} | Риск={sandbox_risk*100:.0f}%")
    for idx, rep in enumerate(sb_reports, 1):
        print(f"    Link {idx} [{rep.get('mode')}]: {rep.get('input_url')} -> {rep.get('final_url')} | redirects={rep.get('redirect_count')} | pw_form={rep.get('has_password_input')} | download={rep.get('triggers_download')}")
        if rep.get("password_page_trusted"):
            print(f"        (формата за парола е на истинска страница за вход: {rep['password_page_trusted']} -> не се брои за риск)")
    print(f"[Слой 3 - Невронна мрежа ({meta.get('dataset', 'NN')})] Вероятност за фишинг: {nn_prob*100:.2f}%")
    print("-" * 76)
    print(f"КРАЕН КОМБИНИРАН РИСК: {final_risk*100:.1f}%  -->  ПРИСЪДА: {verdict}")
    if reasons:
        print("Открити технически индикатори:")
        for r in reasons:
            print(f"  - {r}")
    else:
        print("Няма открити технически индикатори за измама.")
    if learner is not None:
        learner.observe(raw_bytes, parsed, feats, infra_risk, sandbox_risk, reasons, verified_trusted, dom_info)
    print("=" * 76)

    return {
        "source": source_label,
        "from": parsed["from_raw"],
        "forwarded_by": parsed.get("forwarded_by", ""),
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


def _ssl_context() -> ssl.SSLContext:
    """
    SSL с вградените сертификати на certifi: Python от python.org на macOS няма системни
    сертификати и иначе връзката с Gmail пада с CERTIFICATE_VERIFY_FAILED.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _learn_from_imap_folders(mail, learner: "ContinualLearner", folders: dict, learned: set) -> None:
    """
    Ръчно обучение през Gmail: писмата с етикет (папка) "Phishing" / "Legit" стават ръчни примери.
    Достатъчно е в Gmail да маркирате писмото с етикет Phishing или Legit.
    """
    for folder, label in folders.items():
        try:
            typ, _ = mail.select(f'"{folder}"', readonly=True)
        except imaplib.IMAP4.error:
            continue
        if typ != "OK":
            continue  # папката/етикетът не съществува
        _, data = mail.uid("search", None, "ALL")
        for uid in (data[0].split() if data and data[0] else []):
            key = (folder, uid)
            if key in learned:
                continue
            learned.add(key)
            _, msg_data = mail.uid("fetch", uid, "(BODY.PEEK[])")
            for part in msg_data or []:
                if isinstance(part, tuple):
                    learner.add_manual(part[1], label, source_label=f"Gmail папка '{folder}'")
    mail.select("INBOX")
    learner.maybe_train()


def monitor_imap_inbox(model, scaler, meta: dict, live_dns: bool, sandbox_mode: str, base_dir: Path,
                       poll_sec: int = 4, learner: "ContinualLearner | None" = None):
    load_dotenv(base_dir / ".env")
    host = os.getenv("IMAP_HOST", "imap.gmail.com")
    port = int(os.getenv("IMAP_PORT", "993"))
    user = os.getenv("IMAP_USER", "").strip()
    password = os.getenv("IMAP_PASS", "").strip()
    learn_folders = {
        os.getenv("IMAP_LEARN_PHISHING_FOLDER", "Phishing").strip(): 1,
        os.getenv("IMAP_LEARN_LEGIT_FOLDER", "Legit").strip(): 0,
    }

    if not user or not password:
        raise RuntimeError(
            "Липсват IMAP_USER и IMAP_PASS! Създайте .env файл (виж .env.example) с Gmail адрес и App Password."
        )

    def connect():
        conn = imaplib.IMAP4_SSL(host, port, ssl_context=_ssl_context(), timeout=30)
        try:
            conn.login(user, password)
        except imaplib.IMAP4.error as e:
            raise SystemExit(
                f"Неуспешен вход в {host}: {e}\n"
                "За Gmail използвайте App Password (Google Account -> Security -> App passwords), не обикновената парола."
            )
        conn.select("INBOX")
        return conn

    print(f"Свързване към {host} като {user}...")
    mail = connect()

    # Ползваме UID (стабилни), а не поредните номера, които се разместват при изтриване на писма.
    # Вече съществуващите непрочетени писма се пропускат — проверяват се само новопристигналите.
    _, initial_data = mail.uid("search", None, "UNSEEN")
    seen_ids = set(initial_data[0].split()) if initial_data and initial_data[0] else set()
    learned_folder_uids: set = set()

    print(f"Готово! Слушам пощенската кутия {user} за нови имейли (на всеки {poll_sec} сек)...")
    if learner is not None and learner.enabled:
        names = " / ".join(f"'{f}'" for f in learn_folders)
        print(f"Самообучение: ВКЛЮЧЕНО. За ръчно обучение маркирайте писмо в Gmail с етикет {names}.")
    print("Пратете имейл към този адрес сега (Ctrl+C за спиране).\n")

    poll_no = 0
    try:
        while True:
            try:
                mail.select("INBOX")
                _, data = mail.uid("search", None, "UNSEEN")
                ids = data[0].split() if data and data[0] else []
                for msg_id in ids:
                    if msg_id in seen_ids:
                        continue
                    seen_ids.add(msg_id)
                    # BODY.PEEK[] не маркира писмото като прочетено в пощенската кутия
                    _, msg_data = mail.uid("fetch", msg_id, "(BODY.PEEK[])")
                    for part in msg_data or []:
                        if isinstance(part, tuple):
                            try:
                                inspect_raw_bytes(
                                    part[1],
                                    model,
                                    scaler,
                                    meta,
                                    live_dns=live_dns,
                                    sandbox_mode=sandbox_mode,
                                    source_label=f"LIVE IMAP ({user})",
                                    learner=learner,
                                )
                            except Exception as e:
                                print(f"[Грешка] Имейл UID {msg_id.decode(errors='ignore')} не можа да бъде анализиран: {e}")
                # Папките за ръчно обучение се проверяват на всеки ~30 сек
                if learner is not None and learner.enabled and poll_no % max(1, 30 // poll_sec) == 0:
                    _learn_from_imap_folders(mail, learner, learn_folders, learned_folder_uids)
                poll_no += 1
            except (imaplib.IMAP4.abort, imaplib.IMAP4.error, OSError) as e:
                # Прекъсната връзка (интернет, Gmail затваря дълги сесии...) -> свързваме се отново
                print(f"[IMAP] Връзката прекъсна ({e}). Ново свързване след 10 сек...")
                try:
                    mail.logout()
                except Exception:
                    pass
                while True:
                    time.sleep(10)
                    try:
                        mail = connect()
                        print("[IMAP] Свързан отново. Продължавам да слушам.")
                        break
                    except (imaplib.IMAP4.error, OSError) as e2:
                        print(f"[IMAP] Неуспешно ново свързване ({e2}). Нов опит след 10 сек...")
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        print("\nСпиране на мониторинга.")
    finally:
        try:
            mail.logout()
        except Exception:
            pass


def _resolve_user_path(raw: str, base_dir: Path) -> Path:
    """Търси пътя първо спрямо текущата папка, после спрямо папката на проекта."""
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return p
    return base_dir / p


def main():
    parser = argparse.ArgumentParser(description="3-слоен анализ на имейл (DNS/WHOIS + Docker Sandbox + Невронна мрежа)")
    parser.add_argument("--eml", type=str, help="Път до .eml файл за локална проверка")
    parser.add_argument("--folder", type=str, help="Папка с .eml файлове за пакетна проверка")
    parser.add_argument("--imap", action="store_true", help="Слуша реална пощенска кутия за новоизпратени имейли")
    parser.add_argument("--no-dns", action="store_true", help="Изключва живите DNS/WHOIS заявки")
    parser.add_argument(
        "--sandbox", choices=SANDBOX_MODES, default="auto",
        help="Как да се отварят линковете: auto (Docker, ако го има, иначе локален защитен Chromium), "
             "docker, local или static (линковете не се отварят)",
    )
    parser.add_argument("--no-docker", action="store_true", help="Същото като --sandbox static: линковете не се отварят")
    parser.add_argument("--no-learn", action="store_true", help="Изключва непрекъснатото самообучение на невронната мрежа")
    parser.add_argument("--learn-every", type=int, default=DEFAULT_TRAIN_EVERY,
                        help=f"Дообучение на всеки N нови примера (по подразбиране {DEFAULT_TRAIN_EVERY})")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    model, scaler, meta = load_bundle(base_dir / "models")

    sandbox_mode = select_sandbox_mode("static" if args.no_docker else args.sandbox)
    print(f"[Инфо] URL Sandbox режим: {SANDBOX_LABELS[sandbox_mode]}")
    learner = ContinualLearner(base_dir, model, scaler, enabled=not args.no_learn,
                               train_every=args.learn_every, live_dns=not args.no_dns)
    if learner.enabled:
        c = learner.store.counts()
        version = meta.get("continual_learning", {}).get("version", 0)
        print(f"[Инфо] Самообучение: включено | модел версия {version} | примери: {c['total']} "
              f"(фишинг {c['phishing']}, легитимни {c['legit']}; ръчни {c['manual']}) | дообучение на всеки {learner.train_every} нови")
    print()

    if args.imap:
        monitor_imap_inbox(model, scaler, meta, live_dns=not args.no_dns, sandbox_mode=sandbox_mode,
                           base_dir=base_dir, learner=learner)
    elif args.eml:
        p = _resolve_user_path(args.eml, base_dir)
        if not p.is_file():
            raise SystemExit(f"Файлът не е намерен: {args.eml}")
        inspect_raw_bytes(p.read_bytes(), model, scaler, meta, live_dns=not args.no_dns, sandbox_mode=sandbox_mode, source_label=p.name, learner=learner)
    elif args.folder:
        fdir = _resolve_user_path(args.folder, base_dir)
        if not fdir.is_dir():
            raise SystemExit(f"Папката не е намерена: {args.folder}")
        eml_files = sorted(fdir.glob("*.eml"))
        if not eml_files:
            raise SystemExit(f"В папката {fdir} няма .eml файлове.")
        reports = []
        for eml_file in eml_files:
            rep = inspect_raw_bytes(
                eml_file.read_bytes(), model, scaler, meta,
                live_dns=not args.no_dns, sandbox_mode=sandbox_mode, source_label=eml_file.name, learner=learner
            )
            reports.append(rep)
        out_json = base_dir / "results" / "eml_scan_report.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nПълният JSON отчет е записан в: {out_json}")
    else:
        sample_dir = base_dir / "sample_emails"
        for eml_file in sorted(sample_dir.glob("*.eml")):
            inspect_raw_bytes(
                eml_file.read_bytes(), model, scaler, meta,
                live_dns=not args.no_dns, sandbox_mode=sandbox_mode, source_label=eml_file.name, learner=learner
            )


if __name__ == "__main__":
    main()
