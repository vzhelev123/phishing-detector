# 3-слойна система за детекция на фишинг и зловредни имейли

Автоматизирана система за анализ на електронна поща, която **не разчита на речници от думи (bag-of-words)**, а комбинира три независими защитни слоя:

1. **Слой 1 — Проверка на подателя, хедърите и DNS/WHOIS (`src/domain_checker.py`, `src/email_parser.py`):**
   - Живи DNS заявки за валиден `MX` запис, `SPF` (`v=spf1`) и `DMARC` (`v=dmarc1`).
   - Проверка на възрастта на домейна чрез `WHOIS`, високорискови TLD (`.xyz`, `.top`, `.online`, `.icu` и др.), несъответствие между `From`, `Reply-To` и `Return-Path`, грешки в `Authentication-Results` и имитация на известни марки (*typosquatting*, напр. `paypa1`, `revolut-verify`).
   - HTML анализ за подменени хиперлинкове (видим текст vs реален `<a href>`), вградени форми и опасни прикачени файлове.
2. **Слой 2 — Изолирана среда за проверка на линкове / Docker URL Sandbox (`docker/`, `src/sandbox_runner.py`):**
   - За всеки URL в имейла стартира ефимерен изолиран Docker контейнер (`--rm`, `--memory=1g`, `--cpus=1.0`, `--pids-limit=512`, `--security-opt=no-new-privileges`, непривилегирован потребител `pwuser`) с headless Chromium (Playwright).
   - Проследява реалната верига от пренасочвания, смяна на домейна, наличие на форми за кражба на пароли (`<input type="password">`), външни `form action` и опити за автоматично сваляне на изпълними/архивни файлове.
   - *Забележка:* Ако Docker не е инсталиран или не е стартиран, системата автоматично превключва на вградения статичен URL анализатор (`static_fallback`), без да спира работа.
3. **Слой 3 — Невронна мрежа върху 24 технически признака (`src/nn_model.py`, `train_and_eval.py`):**
   - MLP архитектура (`Dense(64) -> BatchNorm -> Dropout(0.3) -> Dense(32) -> BatchNorm -> Dropout(0.2) -> Dense(16) -> Sigmoid`) със `SafeFeatureScaler` (скалиране и клипване само на непрекъснатите признаци).
   - Обучава се върху реални публични корпуси (**CEAS-08 + SpamAssassin + Nazario** — `46 528` уникални имейла) със стратифицирано разделяне **70% Train / 15% Validation / 15% Test** (след премахване на дубликатите).
   - Поддържа външна оценка (**Cross-Dataset Evaluation**) върху **Nigerian Scam** (`6 331` имейла) или всяка локална CSV / `.eml` база чрез `--dataset`.

---

## Изисквания

- **Python 3.10, 3.11 или 3.12** *(препоръчително Python 3.12 заради съвместимостта с TensorFlow)*
- **Интернет връзка** (за автоматичното изтегляне на публичните бази данни при първо обучение и за живите DNS/WHOIS проверки)
- **Docker Desktop / Docker Engine** *(по желание — необходим само за живия `[docker_sandbox]`; без него работи автоматичният `static_fallback`)*

---

## Бързо стартиране (стъпка по стъпка)

### 1. Клониране на репозитория
```bash
git clone https://github.com/vzhelev123/phishing-detector.git
cd phishing-detector
```

### 2. Създаване на виртуална среда и инсталиране на зависимостите

**На Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> *Ако Windows блокира `Activate.ps1`, изпълнете веднъж `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` и повторете активирането.*

**На macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Обучение и оценка на невронната мрежа (70 / 15 / 15)
При първото пускане скриптът автоматично сваля реалните публични бази (CC-BY-4.0) в папка `data/`, обучава модела и записва теглата в `models/` и графиките в `results/`:

```bash
python train_and_eval.py --dataset multi
```

*(За macOS/Linux използвайте `python3`, ако `python` не е в PATH.)*

**Тест върху четвърта, напълно невиждана реална база данни (Cross-Dataset Evaluation):**
```bash
python train_and_eval.py --dataset nigerian --eval-only
```

Поддържани стойности за `--dataset`:
- `multi` — обединен корпус **CEAS-08 + SpamAssassin + Nazario** (`46 528` имейла)
- `ceas08`, `spamassassin`, `nazario`, `nigerian` — отделни реални публични бази
- Комбинации със запетая, напр. `--dataset ceas08,nazario`
- Път до **всеки локален CSV файл** или **папка с `.eml` файлове** (с подпапки `legit/` и `phishing/`)

### 4. Изграждане на Docker URL Sandbox *(по желание, препоръчително)*
Уверете се, че **Docker Desktop** (или Docker daemon) работи, и изпълнете веднъж:

```bash
docker build -t phishing-url-sandbox:latest ./docker
```
*(Първия път изтегля официалния Playwright образ с Chromium — около 2–3 минути. Работи нативно на Windows AMD64, Linux и Apple Silicon / Intel macOS.)*

### 5. Анализ на примерните `.eml` имейли
```bash
python analyze_email.py
```
Това сканира 3-те вградени примера в `sample_emails/`:
- `01_legit_github.eml` → легитимен имейл (`SAFE`)
- `02_ai_phishing_revolut.eml` → AI-генериран фишинг с фалшив домейн и подменен линк (`PHISHING / SCAM`)
- `03_ai_phishing_invoice_malware.eml` → фалшива фактура с *typosquatting* домейн и директен `.exe` линк (`PHISHING / SCAM`)

Проверка на конкретен `.eml` файл или цяла папка:
```bash
python analyze_email.py --eml sample_emails/02_ai_phishing_revolut.eml
python analyze_email.py --folder sample_emails
```

*(За тест без външни заявки: добавете `--no-dns` и/или `--no-docker`.)*

### 6. Живо следене на реална пощенска кутия (`--imap`)
Системата може да следи реална поща в реално време и автоматично да проверява всеки новопристигнал имейл:

1. Копирайте `.env.example` в нов файл `.env` в главната папка на проекта:
   ```env
   IMAP_HOST=imap.gmail.com
   IMAP_PORT=993
   IMAP_USER=your_test_inbox@gmail.com
   IMAP_PASS=your16letterapppassword
   ```
   *(За Gmail е необходимо включено **2-Step Verification** и генерирана 16-буквена парола от **Google Account → Security → App passwords**.)*
2. Стартирайте мониторинга:
   ```bash
   python analyze_email.py --imap
   ```
3. Изпратете имейл към посочения адрес — в рамките на няколко секунди системата ще го прихване, ще провери домейна (DNS/WHOIS), ще отвори линковете в Docker Sandbox-а и ще изведе крайната оценка в конзолата.

---

## Структура на проекта

```text
phishing_detector/
├── analyze_email.py          # 3-слоен анализ на .eml файлове и живо IMAP следене
├── train_and_eval.py         # Обучение (70/15/15) и външна оценка върху всяка база
├── requirements.txt          # Python зависимости
├── .env.example              # Шаблон за IMAP конфигурация (реалният .env е в .gitignore)
├── .gitignore                # Изключва .env, .venv и големите CSV файлове
├── docker/
│   ├── Dockerfile            # Изолиран Playwright + Chromium контейнер (user: pwuser)
│   └── sandbox_inspect.py    # Анализ на пренасочвания, форми за пароли и сваляния
├── src/
│   ├── email_parser.py       # Парсиране на RFC822/.eml хедъри, HTML и хиперлинкове
│   ├── domain_checker.py     # Живи DNS (MX/SPF/DMARC), WHOIS и typosquatting проверки
│   ├── sandbox_runner.py     # Управление на Docker контейнера + static_fallback
│   ├── feature_extractor.py  # Извличане на 24 технически признака + 3-слойна оценка
│   ├── dataset_loader.py     # Автоматично сваляне и зареждане на реални бази / CSV / .eml
│   └── nn_model.py           # MLP модел (TensorFlow/Keras) и JSON SafeFeatureScaler
├── sample_emails/            # Тестови .eml файлове (легитимен + AI-генериран фишинг)
├── data/                     # Кеш за свалените CSV бази данни
├── models/                   # Обучен модел (phishing_nn.keras, scaler.json, config.json)
└── results/                  # Графики (ROC, Confusion Matrix, Loss/Acc) и JSON метрики
```

---

## Резултати от експерименталната оценка

| Експеримент | Корпус | Брой имейли | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test (15%)** | MultiCorpus (CEAS-08 + SpamAssassin + Nazario) | 6 980 | **90.32%** | **92.83%** | **88.94%** | **90.84%** | **0.9671** |
| **Cross-Dataset** | Nigerian Scam (невиждана външна база) | 6 331 | **63.70%** | **75.39%** | 46.07% | 57.19% | **0.7562** |
