import asyncio
import os
import re
import ssl
import time
from collections import defaultdict, deque

from dotenv import load_dotenv
from ollama import AsyncClient, ResponseError

load_dotenv()

# ----------------------------
# Env helpers
# ----------------------------
def env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")

def env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None or not v.strip():
        return default
    return int(v.strip())

def env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None or not v.strip():
        return default
    return float(v.strip())

# ----------------------------
# Twitch config
# ----------------------------
TWITCH_NICK = os.getenv("TWITCH_NICK", "").strip().lower()
TWITCH_OAUTH = os.getenv("TWITCH_OAUTH", "").strip()
TWITCH_CHANNELS_RAW = os.getenv("TWITCH_CHANNELS", "").strip()

TWITCH_HOST = os.getenv("TWITCH_HOST", "irc.chat.twitch.tv").strip()
TWITCH_PORT = int(os.getenv("TWITCH_PORT", "6697").strip() or "6697")
TWITCH_SSL = env_bool("TWITCH_SSL", True)

REPLY_EVERY = env_int("REPLY_EVERY", 4)                  # per channel
MIN_SECONDS_BETWEEN = env_int("MIN_SECONDS_BETWEEN", 15) # per channel
MENTION_COOLDOWN = env_int("MENTION_COOLDOWN", 8)        # per channel
CONTEXT_LINES = env_int("CONTEXT_LINES", 12)

GLOBAL_MIN_SEND_INTERVAL = float(os.getenv("GLOBAL_MIN_SEND_INTERVAL", "1.1").strip() or "1.1")

MENTION_ALIASES_ENV = os.getenv("TWITCH_MENTIONS", "").strip()

# ----------------------------
# Ollama config
# ----------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()
OLLAMA_TEMPERATURE = env_float("OLLAMA_TEMPERATURE", 0.7)

if not (TWITCH_NICK and TWITCH_OAUTH and TWITCH_CHANNELS_RAW):
    raise RuntimeError("Заполни TWITCH_NICK, TWITCH_OAUTH, TWITCH_CHANNELS в .env")
if not OLLAMA_MODEL:
    raise RuntimeError("Заполни OLLAMA_MODEL в .env (пример: llama3.2)")

if not TWITCH_OAUTH.startswith("oauth:"):
    TWITCH_OAUTH = "oauth:" + TWITCH_OAUTH

TWITCH_CHANNELS = [c.strip().lower().lstrip("#") for c in TWITCH_CHANNELS_RAW.split(",") if c.strip()]
if not TWITCH_CHANNELS:
    raise RuntimeError("TWITCH_CHANNELS пустой. Пример: TWITCH_CHANNELS=chan1,chan2")

# ----------------------------
# Prompt (twitch-style)
# ----------------------------
SYSTEM_PROMPT = (
    "Пиши по-русски, живо и естественно, как человек, мило и пикми-девочкой. "
    "Состовляй более интересные и разнообразные ответы, избегая шаблонов и повторов. "
    "Всегда одно короткое предложение из 3–12 слов. "
    "Без вступлений вроде «Ого», «Ничего себе», «Никогда не думал». "
    "Учитывай контекст всего чата, но не пересказывай его. "
    "Реагируй ТОЛЬКО на целевое сообщение (TARGET). "
    "Без эмодзи, без Markdown, без ссылок, без морализаторства и объяснений."
)


# ----------------------------
# Mention handling from env
# ----------------------------
def load_mentions() -> list[str]:
    raw = [x.strip() for x in MENTION_ALIASES_ENV.split(",") if x.strip()]
    norm = [x.lstrip("@").lower() for x in raw]
    norm.append(TWITCH_NICK.lower())
    return sorted({x for x in norm if x})

MENTION_ALIASES = load_mentions()

def build_mentions_regex(names: list[str]) -> re.Pattern | None:
    if not names:
        return None
    alts = "|".join(re.escape(n) for n in names)
    return re.compile(rf"(^|\s)@?(?:{alts})(?=($|\s|[,.!?:;]))", re.IGNORECASE)

MENTION_RE = build_mentions_regex(MENTION_ALIASES)

def is_ping(text: str) -> bool:
    return bool(MENTION_RE and MENTION_RE.search(text))

# ----------------------------
# Per-channel state
# ----------------------------
channel_state = defaultdict(lambda: {
    "recent": deque(maxlen=200),
    "msg_counter": 0,
    "last_reply_ts": 0.0,
    "busy": False,
})

# ----------------------------
# Global send queue
# ----------------------------
send_queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
global_last_send_ts = 0.0

# ----------------------------
# IRC parsing
# ----------------------------
def parse_irc_line(line: str):
    """
    Returns:
      - ("__PING__", None, None, payload) for PING
      - (login, display_name, channel, text) for PRIVMSG
      - None otherwise
    """
    line = line.strip("\r\n")

    if line.startswith("PING "):
        payload = line.split(":", 1)[1] if ":" in line else ""
        return ("__PING__", None, None, payload)

    tags = {}
    if line.startswith("@"):
        tags_part, line = line.split(" ", 1)
        for kv in tags_part[1:].split(";"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                tags[k] = v
            else:
                tags[kv] = ""

    if " PRIVMSG " not in line or " :" not in line:
        return None

    left, text = line.split(" :", 1)
    prefix_and_cmd, chan = left.split(" PRIVMSG ", 1)
    channel = chan.strip().lstrip("#").lower()

    login = ""
    if prefix_and_cmd.startswith(":") and "!" in prefix_and_cmd:
        login = prefix_and_cmd[1:].split("!", 1)[0].lower()

    display = tags.get("display-name") or login or "user"
    return (login, display, channel, text)

# ----------------------------
# Message sanitation
# ----------------------------
def sanitize_for_twitch(msg: str, limit: int = 450) -> str:
    msg = msg.replace("\n", " ").replace("\r", " ").strip()
    if len(msg) > limit:
        msg = msg[:limit].rstrip()
    return msg

# ----------------------------
# Ollama (async)
# Python client supports AsyncClient.chat(...) :contentReference[oaicite:3]{index=3}
# ----------------------------
ollama_client = AsyncClient(host=OLLAMA_HOST)

async def ollama_generate_reply(context_lines: list[str]) -> str:
    """
    context_lines: ["User: ...", ...]
    last line is TARGET, previous are HISTORY
    """
    target = context_lines[-1]
    history = context_lines[:-1]

    user_content = (
        "HISTORY:\n" + "\n".join(history) +
        "\n\nTARGET:\n" + target +
        "\n\nОтветь одной короткой репликой на TARGET."
    )

    # /api/chat expects model + messages; options may control generation :contentReference[oaicite:4]{index=4}
    try:
        resp = await ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            options={"temperature": OLLAMA_TEMPERATURE},
            stream=False,
        )
    except ResponseError as e:
        # Часто: модели нет -> надо `ollama pull <model>`
        raise RuntimeError(f"Ollama error: {e.error} (status {getattr(e, 'status_code', '?')})") from e

    # ollama-python supports both dict access and attribute access :contentReference[oaicite:5]{index=5}
    try:
        return resp.message.content
    except AttributeError:
        return resp["message"]["content"]

# ----------------------------
# IRC send helpers
# ----------------------------
async def send_irc(writer: asyncio.StreamWriter, raw: str):
    writer.write((raw + "\r\n").encode("utf-8"))
    await writer.drain()

async def sender_loop(writer: asyncio.StreamWriter):
    global global_last_send_ts
    while True:
        channel, text = await send_queue.get()

        now = time.time()
        wait = GLOBAL_MIN_SEND_INTERVAL - (now - global_last_send_ts)
        if wait > 0:
            await asyncio.sleep(wait)

        await send_irc(writer, f"PRIVMSG #{channel} :{text}")
        global_last_send_ts = time.time()

# ----------------------------
# Main
# ----------------------------
async def main():
    ssl_ctx = ssl.create_default_context() if TWITCH_SSL else None
    reader, writer = await asyncio.open_connection(TWITCH_HOST, TWITCH_PORT, ssl=ssl_ctx)

    # tags + commands (display-name etc.)
    await send_irc(writer, "CAP REQ :twitch.tv/tags twitch.tv/commands")

    await send_irc(writer, f"PASS {TWITCH_OAUTH}")
    await send_irc(writer, f"NICK {TWITCH_NICK}")

    for ch in TWITCH_CHANNELS:
        await send_irc(writer, f"JOIN #{ch}")

    print(f"Connected as '{TWITCH_NICK}'. Channels: {', '.join('#'+c for c in TWITCH_CHANNELS)}")
    print(f"Ollama: host={OLLAMA_HOST}, model={OLLAMA_MODEL}")
    print(f"Mentions: {', '.join(MENTION_ALIASES) if MENTION_ALIASES else '(none)'}")

    asyncio.create_task(sender_loop(writer))

    while True:
        data = await reader.readline()
        if not data:
            raise RuntimeError("Disconnected from Twitch IRC")

        line = data.decode("utf-8", errors="ignore")
        parsed = parse_irc_line(line)
        if parsed is None:
            continue

        login, display, channel, text = parsed

        if login == "__PING__":
            await send_irc(writer, f"PONG :{text}")
            continue

        if channel not in TWITCH_CHANNELS:
            continue

        if login and login.lower() == TWITCH_NICK:
            continue

        pinged = is_ping(text)

        # Игнорим команды, но если там есть пинг — всё равно реагируем
        if text.startswith("!") and not pinged:
            continue

        st = channel_state[channel]
        st["recent"].append(f"{display}: {text}")
        st["msg_counter"] += 1

        now = time.time()

        if pinged:
            can_reply = (now - st["last_reply_ts"]) >= MENTION_COOLDOWN
        else:
            can_reply = (
                st["msg_counter"] % REPLY_EVERY == 0 and
                (now - st["last_reply_ts"]) >= MIN_SECONDS_BETWEEN
            )

        if not can_reply or st["busy"]:
            continue

        context = list(st["recent"])[-CONTEXT_LINES:]
        if len(context) < 2:
            continue

        st["busy"] = True
        try:
            answer = await ollama_generate_reply(context)
            answer = sanitize_for_twitch(answer)

            if pinged and answer:
                answer = sanitize_for_twitch(f"@{display} {answer}")

            if answer:
                await send_queue.put((channel, answer))
                st["last_reply_ts"] = time.time()
        except Exception as e:
            print(f"Ollama error in #{channel}: {e}")
        finally:
            st["busy"] = False


if __name__ == "__main__":
    asyncio.run(main())
