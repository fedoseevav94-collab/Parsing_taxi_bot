import asyncio
import json
import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatType, ParseMode
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
KEYWORDS_FILE = BASE_DIR / "keywords.txt"
STOPWORDS_FILE = BASE_DIR / "stopwords.txt"
DEFAULT_DATABASE_PATH = BASE_DIR / "leads.sqlite3"
DEFAULT_TIMEZONE = "Europe/Moscow"
DEFAULT_MIN_CONFIDENCE = 70
DUPLICATE_LOOKBACK_HOURS = 24
DUPLICATE_SIMILARITY = 0.86

HOT_SIGNALS = (
    "кто подключ",
    "как подключ",
    "где подключ",
    "нужен парк",
    "ищу парк",
    "посоветуйте парк",
    "помогите",
    "не могу",
    "можно ли",
    "нужен трудовой",
)
LOW_INTENT_SIGNALS = (
    "опять",
    "поднял",
    "подняли",
    "новость",
    "говорят",
    "слышал",
    "просто",
)

STATUS_LABELS = {
    "new": "новый",
    "in_work": "в работе",
    "not_lead": "не лид",
    "contacted": "написал",
    "duplicate": "дубль",
    "postponed": "отложить",
}


@dataclass(frozen=True)
class Keyword:
    text: str
    normalized: str
    category: str


@dataclass(frozen=True)
class LeadAnalysis:
    category: str
    confidence: int
    level: str
    matched_keywords: list[str]
    reason: str
    is_stopword: bool = False
    is_duplicate: bool = False


@dataclass(frozen=True)
class LeadRecord:
    chat_id: int
    message_id: int
    user_id: int | None
    username: str | None
    driver_name: str
    chat_title: str
    text: str
    message_link: str | None
    analysis: LeadAnalysis
    message_date: datetime


class LeadDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")

    def init_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS leads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                user_id INTEGER,
                username TEXT,
                driver_name TEXT,
                chat_title TEXT,
                text TEXT NOT NULL,
                normalized_text TEXT NOT NULL,
                matched_keywords TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence INTEGER NOT NULL,
                confidence_level TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'new',
                message_link TEXT,
                message_date TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(chat_id, message_id)
            );

            CREATE INDEX IF NOT EXISTS idx_leads_user_category_date
                ON leads(user_id, category, message_date);

            CREATE INDEX IF NOT EXISTS idx_leads_status
                ON leads(status);
            """
        )
        self.connection.commit()

    def find_duplicate(self, user_id: int | None, category: str, normalized_text: str) -> sqlite3.Row | None:
        if user_id is None:
            return None

        since = (datetime.now(UTC) - timedelta(hours=DUPLICATE_LOOKBACK_HOURS)).isoformat()
        rows = self.connection.execute(
            """
            SELECT id, normalized_text
            FROM leads
            WHERE user_id = ?
              AND category = ?
              AND message_date >= ?
            ORDER BY message_date DESC
            LIMIT 25
            """,
            (user_id, category, since),
        ).fetchall()

        for row in rows:
            similarity = SequenceMatcher(None, normalized_text, row["normalized_text"]).ratio()
            if similarity >= DUPLICATE_SIMILARITY:
                return row
        return None

    def save_lead(self, record: LeadRecord, status: str = "new") -> int:
        now = datetime.now(UTC).isoformat()
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO leads (
                chat_id, message_id, user_id, username, driver_name, chat_title,
                text, normalized_text, matched_keywords, category, confidence,
                confidence_level, reason, status, message_link, message_date,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.chat_id,
                record.message_id,
                record.user_id,
                record.username,
                record.driver_name,
                record.chat_title,
                record.text,
                normalize_text(record.text),
                json.dumps(record.analysis.matched_keywords, ensure_ascii=False),
                record.analysis.category,
                record.analysis.confidence,
                record.analysis.level,
                record.analysis.reason,
                status,
                record.message_link,
                record.message_date.astimezone(UTC).isoformat(),
                now,
                now,
            ),
        )
        self.connection.commit()

        if cursor.rowcount == 1 and cursor.lastrowid:
            return int(cursor.lastrowid)

        row = self.connection.execute(
            "SELECT id FROM leads WHERE chat_id = ? AND message_id = ?",
            (record.chat_id, record.message_id),
        ).fetchone()
        return int(row["id"])

    def update_status(self, lead_id: int, status: str) -> bool:
        cursor = self.connection.execute(
            "UPDATE leads SET status = ?, updated_at = ? WHERE id = ?",
            (status, datetime.now(UTC).isoformat(), lead_id),
        )
        self.connection.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        self.connection.close()


def normalize_text(value: str) -> str:
    value = value.lower().replace("ё", "е")
    value = re.sub(r"[^\w\s.,!?/@+-]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def load_keywords(path: Path) -> list[Keyword]:
    keywords: list[Keyword] = []
    current_category = "Прочее"

    if not path.exists():
        raise FileNotFoundError(f"Keyword file not found: {path}")

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            current_category = line.lstrip("#").strip() or current_category
            continue
        keywords.append(Keyword(line, normalize_text(line), current_category))

    return keywords


def load_stopwords(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Stopword file not found: {path}")

    return [
        normalize_text(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def classify_confidence(score: int) -> str:
    if score >= 80:
        return "hot"
    if score >= 50:
        return "warm"
    if score >= 20:
        return "low"
    return "not_lead"


def analyze_lead(text: str, keywords: list[Keyword], stopwords: list[str]) -> LeadAnalysis:
    normalized = normalize_text(text)
    matched = [keyword for keyword in keywords if keyword.normalized and keyword.normalized in normalized]

    if any(stopword in normalized for stopword in stopwords):
        return LeadAnalysis("Прочее", 0, "not_lead", [], "сообщение содержит стоп-слово", is_stopword=True)

    if not matched:
        return LeadAnalysis("Прочее", 0, "not_lead", [], "ключевые слова не найдены")

    category_scores: dict[str, int] = {}
    category_keywords: dict[str, list[str]] = {}
    for keyword in matched:
        category_scores[keyword.category] = category_scores.get(keyword.category, 0) + len(keyword.normalized)
        category_keywords.setdefault(keyword.category, []).append(keyword.text)

    category = max(category_scores, key=category_scores.get)
    matched_keywords = category_keywords[category]

    score = 30 + min(len(matched_keywords) * 12, 36)
    if any(signal in normalized for signal in HOT_SIGNALS):
        score += 25
    if "?" in text:
        score += 10
    if len(normalized) <= 120:
        score += 7
    if any(signal in normalized for signal in LOW_INTENT_SIGNALS):
        score -= 20

    score = max(0, min(score, 100))
    level = classify_confidence(score)
    reason = (
        f"найдены фразы: {', '.join(matched_keywords[:5])}; "
        f"категория выбрана по наибольшему совпадению"
    )
    return LeadAnalysis(category, score, level, matched_keywords, reason)


def build_message_link(message: Message) -> str | None:
    if message.chat.username:
        return f"https://t.me/{message.chat.username}/{message.message_id}"

    chat_id = str(message.chat.id)
    if chat_id.startswith("-100"):
        internal_id = chat_id.removeprefix("-100")
        return f"https://t.me/c/{internal_id}/{message.message_id}"

    return None


def get_author(message: Message) -> tuple[int | None, str | None, str]:
    if not message.from_user:
        return None, None, "Неизвестный автор"

    return (
        message.from_user.id,
        message.from_user.username,
        message.from_user.full_name or "Без имени",
    )


def format_datetime(value: datetime, timezone: ZoneInfo) -> str:
    return value.astimezone(timezone).strftime("%Y-%m-%d %H:%M:%S %Z")


def create_lead_record(message: Message, text: str, analysis: LeadAnalysis) -> LeadRecord:
    user_id, username, driver_name = get_author(message)
    chat_title = message.chat.title or message.chat.full_name or str(message.chat.id)
    return LeadRecord(
        chat_id=message.chat.id,
        message_id=message.message_id,
        user_id=user_id,
        username=username,
        driver_name=driver_name,
        chat_title=chat_title,
        text=text,
        message_link=build_message_link(message),
        analysis=analysis,
        message_date=message.date or datetime.now(UTC),
    )


def build_status_keyboard(lead_id: int) -> InlineKeyboardMarkup:
    buttons = [
        [
            InlineKeyboardButton(text="В работу", callback_data=f"lead:{lead_id}:in_work"),
            InlineKeyboardButton(text="Не лид", callback_data=f"lead:{lead_id}:not_lead"),
        ],
        [
            InlineKeyboardButton(text="Дубль", callback_data=f"lead:{lead_id}:duplicate"),
            InlineKeyboardButton(text="Написал", callback_data=f"lead:{lead_id}:contacted"),
        ],
        [InlineKeyboardButton(text="Отложить", callback_data=f"lead:{lead_id}:postponed")],
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def build_notification(record: LeadRecord, lead_id: int, timezone: ZoneInfo) -> str:
    username = f"@{record.username}" if record.username else "нет"
    lines = [
        f"<b>Новый лид: {escape(record.analysis.category)}</b>",
        f"<b>Уверенность:</b> {record.analysis.confidence}% ({escape(record.analysis.level)})",
        f"<b>ID лида:</b> {lead_id}",
        "",
        f"<b>Чат:</b> {escape(record.chat_title)}",
        f"<b>Водитель:</b> {escape(record.driver_name)}",
        f"<b>Username:</b> {escape(username)}",
        f"<b>Дата:</b> {escape(format_datetime(record.message_date, timezone))}",
        "",
        f"<b>Сообщение:</b>\n{escape(record.text)}",
        "",
        f"<b>Ключевые слова:</b> {escape(', '.join(record.analysis.matched_keywords))}",
        f"<b>Причина:</b> {escape(record.analysis.reason)}",
    ]

    if record.message_link:
        lines.append(f'<b>Ссылка:</b> <a href="{escape(record.message_link)}">открыть сообщение</a>')
    else:
        lines.append("<b>Ссылка:</b> недоступна, сохранены chat_id/message_id")

    return "\n".join(lines)


def get_int_env(name: str, default: int | None = None) -> int | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


async def main() -> None:
    load_dotenv()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("lead_bot")

    bot_token = os.getenv("BOT_TOKEN")
    notify_chat_id = get_int_env("NOTIFY_CHAT_ID", get_int_env("TARGET_CHAT_ID"))
    admin_user_id = get_int_env("ADMIN_USER_ID")
    database_path = Path(os.getenv("DATABASE_PATH", str(DEFAULT_DATABASE_PATH))).expanduser()
    timezone = ZoneInfo(os.getenv("TIMEZONE", DEFAULT_TIMEZONE))
    min_confidence = get_int_env("MIN_CONFIDENCE", DEFAULT_MIN_CONFIDENCE) or DEFAULT_MIN_CONFIDENCE

    if not bot_token:
        raise RuntimeError("BOT_TOKEN is not set. Add it to .env")
    if notify_chat_id is None:
        raise RuntimeError("NOTIFY_CHAT_ID is not set. Add it to .env")

    keywords = load_keywords(KEYWORDS_FILE)
    stopwords = load_stopwords(STOPWORDS_FILE)
    database = LeadDatabase(database_path)
    database.init_schema()

    logger.info("Loaded %s keywords and %s stopwords", len(keywords), len(stopwords))
    logger.info("Database path: %s", database_path)
    logger.info("Minimum confidence for notifications: %s", min_confidence)

    bot = Bot(token=bot_token)
    dp = Dispatcher()

    @dp.message(Command("ping"))
    async def cmd_ping(message: Message) -> None:
        await message.answer("pong")

    @dp.message(Command("chatid"))
    async def cmd_chatid(message: Message) -> None:
        await message.answer(f"Chat ID: <code>{message.chat.id}</code>", parse_mode=ParseMode.HTML)

    @dp.message(Command("keywords"))
    async def cmd_keywords(message: Message) -> None:
        categories = {keyword.category for keyword in keywords}
        await message.answer(
            f"Загружено ключевых слов: {len(keywords)}\n"
            f"Категорий: {len(categories)}"
        )

    @dp.message(Command("testlead"))
    async def cmd_testlead(message: Message, command: CommandObject) -> None:
        test_text = command.args or ""
        if not test_text.strip():
            await message.answer("Передайте текст после команды: /testlead ваш текст")
            return

        analysis = analyze_lead(test_text, keywords, stopwords)
        await message.answer(
            "\n".join(
                [
                    f"Категория: {analysis.category}",
                    f"Уверенность: {analysis.confidence}% ({analysis.level})",
                    f"Ключевые слова: {', '.join(analysis.matched_keywords) or 'нет'}",
                    f"Причина: {analysis.reason}",
                    f"Будет отправлено: {'да' if analysis.confidence >= min_confidence and not analysis.is_stopword else 'нет'}",
                ]
            )
        )

    @dp.callback_query(F.data.startswith("lead:"))
    async def handle_status_callback(callback: CallbackQuery) -> None:
        if admin_user_id and callback.from_user.id != admin_user_id:
            await callback.answer("Недостаточно прав", show_alert=True)
            return

        _, lead_id_raw, status = callback.data.split(":", maxsplit=2)
        if status not in STATUS_LABELS:
            await callback.answer("Неизвестный статус", show_alert=True)
            return

        updated = database.update_status(int(lead_id_raw), status)
        if not updated:
            await callback.answer("Лид не найден", show_alert=True)
            return

        await callback.answer(f"Статус: {STATUS_LABELS[status]}")
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=build_status_keyboard(int(lead_id_raw)))

    @dp.message(F.chat.type.in_({ChatType.GROUP, ChatType.SUPERGROUP}))
    async def handle_group_message(message: Message) -> None:
        text = message.text or message.caption or ""
        if not text.strip():
            return

        try:
            analysis = analyze_lead(text, keywords, stopwords)
            if analysis.is_stopword:
                logger.info("Message skipped by stopword: chat_id=%s message_id=%s", message.chat.id, message.message_id)
                return
            if analysis.confidence <= 0:
                return

            record = create_lead_record(message, text, analysis)
            duplicate = database.find_duplicate(record.user_id, analysis.category, normalize_text(text))
            status = "duplicate" if duplicate else "new"
            if duplicate:
                analysis = LeadAnalysis(
                    analysis.category,
                    analysis.confidence,
                    analysis.level,
                    analysis.matched_keywords,
                    f"{analysis.reason}; похожий лид уже был за последние {DUPLICATE_LOOKBACK_HOURS} часов",
                    is_duplicate=True,
                )
                record = create_lead_record(message, text, analysis)

            lead_id = database.save_lead(record, status=status)
            if status == "duplicate":
                logger.info("Duplicate lead saved: lead_id=%s chat_id=%s message_id=%s", lead_id, message.chat.id, message.message_id)
                return
            if analysis.confidence < min_confidence:
                logger.info(
                    "Low confidence lead saved without notification: lead_id=%s confidence=%s",
                    lead_id,
                    analysis.confidence,
                )
                return

            await bot.send_message(
                chat_id=notify_chat_id,
                text=build_notification(record, lead_id, timezone),
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
                reply_markup=build_status_keyboard(lead_id),
            )
            logger.info(
                "Lead sent: lead_id=%s category=%r confidence=%s chat_id=%s message_id=%s",
                lead_id,
                analysis.category,
                analysis.confidence,
                message.chat.id,
                message.message_id,
            )
        except TelegramAPIError:
            logger.exception("Failed to send lead notification")
        except Exception:
            logger.exception("Unexpected error while handling group message")

    try:
        logger.info("Bot started")
        await dp.start_polling(bot)
    finally:
        database.close()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logging.getLogger("lead_bot").info("Bot stopped")
