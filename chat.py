import base64
import html
import inspect
import io
import json
import mimetypes
import os
import re
import threading
import time
import uuid
import wave
import zlib
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from google.genai.errors import APIError
from streamlit.errors import StreamlitSecretNotFoundError

MODEL_NAME = "gemini-3.1-flash-lite"
CHAT_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
IMAGE_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image",
]
VIDEO_MODELS = [
    "gemini-omni-1.2-flash",
    "veo-3.1-fast-generate-001",
    "veo-3.1-generate-001",
]
VIDEO_ASPECT_RATIOS = ["16:9", "9:16"]
AUDIO_MODELS = [
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
]
AUDIO_VOICES = [
    "Kore",
    "Zephyr",
    "Puck",
    "Aoede",
    "Leda",
    "Orus",
    "Fenrir",
    "Charon",
    "Nigeria",
]
AI_NAME = "PHILLZ AI"
AI_COLOR = "#f4c494"
DEFAULT_ROOM = "lounge"
key = ""
HISTORY_FILE = os.path.join(os.path.dirname(__file__), "chat_history.json")
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "chat_uploads")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per file
ALLOWED_UPLOAD_TYPES = [
    "png",
    "jpg",
    "jpeg",
    "webp",
    "gif",
    "mp4",
    "webm",
    "mp3",
    "wav",
    "ogg",
    "m4a",
    "pdf",
    "txt",
    "md",
    "csv",
    "json",
]
GEMINI_INLINE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "audio/mpeg",
    "audio/wav",
    "audio/ogg",
    "audio/mp4",
    "application/pdf",
}
TEXT_FILE_EXTENSIONS = (".txt", ".md", ".csv", ".json", ".py", ".log")

USER_PALETTE = [
    ("#ff6b9d", "🌹"),
    ("#f472b6", "💖"),
    ("#fb7185", "🥂"),
    ("#e879f9", "✨"),
    ("#fda4af", "💌"),
    ("#f59e0b", "🕯️"),
    ("#c084fc", "🦋"),
    ("#fb923c", "🍓"),
    ("#f43f5e", "❤️‍🔥"),
    ("#a78bfa", "🌙"),
]


def get_user_style(name: str) -> tuple[str, str]:
    """Return a consistent (hex_color, emoji_avatar) pair for a given username."""
    normalized = name.strip().lower() or "guest"
    idx = zlib.crc32(normalized.encode("utf-8")) % len(USER_PALETTE)
    return USER_PALETTE[idx]


def normalize_room_name(room: str) -> str:
    """Sanitize a room name so it is clean and URL-safe."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", room.strip().lower()).strip("-")
    return cleaned or DEFAULT_ROOM


def get_api_key():
    if key:
        return key

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key

    try:
        secrets = st.secrets
        gemini_secrets = secrets.get("gemini", {})
        return (
            secrets.get("GEMINI_API_KEY")
            or gemini_secrets.get("api_key")
            or gemini_secrets.get("key")
        )
    except StreamlitSecretNotFoundError:
        return None


def _normalize_message(msg: dict) -> dict:
    """Backfill sender/color/timestamp/attachments fields for older history entries."""
    role = msg.get("role", "user")
    if role == "assistant":
        sender = msg.get("sender") or AI_NAME
        color = msg.get("color") or AI_COLOR
    else:
        sender = msg.get("sender") or "Member"
        color = msg.get("color") or get_user_style(sender)[0]

    attachments = msg.get("attachments")
    if not isinstance(attachments, list):
        attachments = []

    return {
        "id": msg.get("id") or uuid.uuid4().hex[:12],
        "role": role,
        "sender": sender,
        "color": color,
        "timestamp": msg.get("timestamp", ""),
        "content": msg.get("content", ""),
        "attachments": attachments,
    }


def _format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


class GroupChatStore:
    """Thread-safe shared chat store across all active Streamlit user sessions."""

    def __init__(self, history_file: str, upload_dir: str):
        self.history_file = history_file
        self.upload_dir = upload_dir
        self.lock = threading.Lock()
        self.file_blobs: dict[str, bytes] = {}
        self.typing_users: dict[str, dict[str, dict]] = {}
        self.rooms: dict[str, list[dict]] = self._load_from_disk()

    def _load_from_disk(self) -> dict[str, list[dict]]:
        if not os.path.exists(self.history_file):
            return {DEFAULT_ROOM: []}

        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return {DEFAULT_ROOM: []}

        # Migrate flat list from single-user format into the default room
        if isinstance(data, list):
            return {DEFAULT_ROOM: [_normalize_message(m) for m in data if isinstance(m, dict)]}

        if isinstance(data, dict):
            rooms: dict[str, list[dict]] = {}
            for room_name, msgs in data.items():
                if isinstance(msgs, list):
                    rooms[normalize_room_name(str(room_name))] = [
                        _normalize_message(m) for m in msgs if isinstance(m, dict)
                    ]
            return rooms or {DEFAULT_ROOM: []}

        return {DEFAULT_ROOM: []}

    def _save_to_disk(self) -> None:
        try:
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(self.rooms, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def save_bytes_attachment(
        self, raw_bytes: bytes, file_name: str, mime_type: str | None = None
    ) -> dict:
        """Persist raw bytes in memory and best-effort on disk, returning metadata."""
        clean_name = os.path.basename(file_name or "attachment")
        resolved_mime = (
            mime_type
            or mimetypes.guess_type(clean_name)[0]
            or "application/octet-stream"
        )
        _, ext = os.path.splitext(clean_name)
        safe_ext = re.sub(r"[^a-zA-Z0-9.]", "", ext)[:12]
        file_id = uuid.uuid4().hex[:16]
        stored_name = f"{file_id}{safe_ext}"

        with self.lock:
            self.file_blobs[file_id] = raw_bytes
            try:
                os.makedirs(self.upload_dir, exist_ok=True)
                with open(os.path.join(self.upload_dir, stored_name), "wb") as f:
                    f.write(raw_bytes)
            except Exception:
                pass

        return {
            "id": file_id,
            "name": clean_name,
            "stored_name": stored_name,
            "mime_type": resolved_mime,
            "size": len(raw_bytes),
        }

    def save_attachment(self, uploaded_file) -> dict:
        """Persist an uploaded Streamlit file, returning attachment metadata."""
        return self.save_bytes_attachment(
            raw_bytes=uploaded_file.getvalue(),
            file_name=getattr(uploaded_file, "name", "attachment") or "attachment",
            mime_type=getattr(uploaded_file, "type", None),
        )

    def get_file_bytes(self, file_id: str, stored_name: str | None = None) -> bytes | None:
        with self.lock:
            if file_id in self.file_blobs:
                return self.file_blobs[file_id]
            if stored_name:
                disk_path = os.path.join(self.upload_dir, os.path.basename(stored_name))
                if os.path.exists(disk_path):
                    try:
                        with open(disk_path, "rb") as f:
                            raw_bytes = f.read()
                        self.file_blobs[file_id] = raw_bytes
                        return raw_bytes
                    except Exception:
                        return None
        return None

    def get_messages(self, room: str) -> list[dict]:
        with self.lock:
            return [dict(m) for m in self.rooms.get(room, [])]

    def add_message(self, room: str, message: dict) -> None:
        with self.lock:
            self.rooms.setdefault(room, []).append(dict(message))
            self._save_to_disk()

    def clear_room(self, room: str) -> None:
        with self.lock:
            removed_msgs = self.rooms.get(room, [])
            self.rooms[room] = []
            self.typing_users.pop(room, None)
            self._save_to_disk()

            still_referenced = {
                att.get("id")
                for r_msgs in self.rooms.values()
                for m in r_msgs
                for att in m.get("attachments", [])
            }
            for msg in removed_msgs:
                for att in msg.get("attachments", []):
                    att_id = att.get("id")
                    if att_id and att_id not in still_referenced:
                        self.file_blobs.pop(att_id, None)
                        stored_name = att.get("stored_name")
                        if stored_name:
                            try:
                                path = os.path.join(self.upload_dir, os.path.basename(stored_name))
                                if os.path.exists(path):
                                    os.remove(path)
                            except Exception:
                                pass

    def get_participants(self, room: str) -> list[tuple[str, str]]:
        """Return unique (sender, color) pairs for human participants in a room."""
        seen: dict[str, str] = {}
        with self.lock:
            for msg in self.rooms.get(room, []):
                if msg.get("role") == "user":
                    sender = msg.get("sender", "Member")
                    if sender not in seen:
                        seen[sender] = msg.get("color") or get_user_style(sender)[0]
        return list(seen.items())

    def set_typing(
        self,
        room: str,
        sender: str,
        action: str = "typing",
        color: str = "#ff6b9d",
        ttl_seconds: float = 5.5,
    ) -> None:
        expires_at = time.monotonic() + ttl_seconds
        with self.lock:
            room_typers = self.typing_users.setdefault(room, {})
            room_typers[sender] = {
                "sender": sender,
                "action": action,
                "color": color,
                "expires_at": expires_at,
            }

    def clear_typing(self, room: str, sender: str) -> None:
        with self.lock:
            room_typers = self.typing_users.get(room)
            if room_typers:
                room_typers.pop(sender, None)

    def get_active_typers(self, room: str) -> list[dict]:
        now = time.monotonic()
        with self.lock:
            room_typers = self.typing_users.get(room, {})
            expired = [name for name, info in room_typers.items() if info["expires_at"] <= now]
            for name in expired:
                room_typers.pop(name, None)
            return [dict(info) for info in room_typers.values()]


@st.cache_resource
def get_chat_store() -> GroupChatStore:
    return GroupChatStore(HISTORY_FILE, UPLOAD_DIR)


def _attachment_to_gemini_parts(att: dict, store: GroupChatStore) -> list:
    """Convert an attachment into Gemini Part(s) when bytes are available."""
    name = att.get("name", "file")
    mime_type = (att.get("mime_type") or "application/octet-stream").lower()
    raw_bytes = store.get_file_bytes(att.get("id", ""), att.get("stored_name"))

    if not raw_bytes:
        return [types.Part.from_text(text=f"[Shared file: {name} (unavailable)]")]

    if mime_type in GEMINI_INLINE_MIME_TYPES:
        try:
            return [types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)]
        except Exception:
            pass

    if (
        mime_type.startswith("text/")
        or mime_type in {"application/json", "application/csv"}
        or name.lower().endswith(TEXT_FILE_EXTENSIONS)
    ):
        decoded = raw_bytes.decode("utf-8", errors="replace")[:20000]
        return [types.Part.from_text(text=f"[Attached file: {name}]\n{decoded}")]

    if mime_type.startswith("video/"):
        return [types.Part.from_text(text=f"[Shared video: {name}]")]

    return [types.Part.from_text(text=f"[Attached file: {name} ({mime_type})]")]


def prepare_gemini_turn_payload(messages: list[dict], store: GroupChatStore) -> tuple[list, list]:
    """
    Convert group messages (including images and files) into alternating Gemini turns
    and extract the latest user parts.
    """
    merged_turns: list[tuple[str, list]] = []

    for msg in messages:
        role = "user" if msg.get("role") == "user" else "model"
        content = (msg.get("content") or "").strip()
        attachments = msg.get("attachments") or []
        parts = []

        if role == "user":
            sender = msg.get("sender", "User")
            if content:
                parts.append(types.Part.from_text(text=f"[{sender}]: {content}"))
            elif attachments:
                parts.append(types.Part.from_text(text=f"[{sender}] shared:"))
            for att in attachments:
                parts.extend(_attachment_to_gemini_parts(att, store))
        elif content:
            # Clean legacy prefixes or JSON media stubs from older chat history so Gemini uses real tools
            cleaned_hist = re.sub(r"^\s*\[PHILLZ AI\]:\s*", "", content)
            cleaned_hist = re.sub(r'\{\s*"(?:image|video|audio)"\s*:\s*"[^"]*"\s*\}', "", cleaned_hist).strip()
            if cleaned_hist:
                parts.append(types.Part.from_text(text=cleaned_hist))

        if not parts:
            continue

        if merged_turns and merged_turns[-1][0] == role:
            merged_turns[-1][1].extend(parts)
        else:
            merged_turns.append((role, parts))

    if not merged_turns or merged_turns[-1][0] != "user":
        return [], []

    latest_prompt_parts = merged_turns[-1][1]
    history_turns = merged_turns[:-1]

    gemini_history = []
    for role, turn_parts in history_turns:
        gemini_history.append(types.Content(role=role, parts=turn_parts))

    return gemini_history, latest_prompt_parts


def init_chat_session(client, history: list, room: str, tools: list | None = None):
def _is_transient_api_error(exc: Exception) -> bool:
    """Return True for temporary overload / rate-limit errors worth retrying or falling back."""
    code = getattr(exc, "code", None)
    if code in {429, 500, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("503", "429", "unavailable", "high demand", "overloaded", "resource_exhausted")
    )


def _candidate_models(preferred: str, pool: list[str]) -> list[str]:
    """Return preferred model first followed by unique fallbacks."""
    return [preferred] + [m for m in pool if m != preferred]


def init_chat_session(
    client,
    history: list,
    room: str,
    tools: list | None = None,
    model_name: str = MODEL_NAME,
):
    """Create a Gemini chat session aware of all group chat participants and media tools."""
    config_kwargs = {
        "system_instruction": (
            f"You are {AI_NAME}, a warm, conversational AI wingman participating in a multi-person "
            f"group chat room named '{room}'. User messages are prefixed with `[Username]:` so "
            "you know who is speaking. Never start your own reply with `[PHILLZ AI]:` or any "
            "bracketed name tag. Participants can share images, audio, videos, and files. "
            "When someone asks you to generate, draw, create, or show an image or picture, "
            "ALWAYS call the `create_image` tool instead of outputting JSON or fake links. "
            "When asked to generate a video, ALWAYS call the `create_video` tool. "
            "When asked to speak or generate a voice note/audio clip, ALWAYS call the `create_audio` tool. "
            "Address participants by name when relevant, remember each person's context separately, "
            "and keep replies concise and natural."
        )
    }
    if tools:
        config_kwargs["tools"] = tools

    config = types.GenerateContentConfig(**config_kwargs)
    return client.chats.create(
        model=MODEL_NAME,
        model=model_name,
        config=config,
        history=history,
    )


def should_ai_respond(prompt_text: str, ai_mode: str) -> bool:
    if ai_mode == "Every message":
        return True
    return bool(re.search(r"(?i)@ai\b", prompt_text))


def parse_image_command(prompt_text: str) -> str | None:
    """Return the image prompt if the user invoked `/image`, otherwise None."""
    match = re.match(r"^\s*(?:@ai\s+)?/image\b[:\s]*(.*)$", prompt_text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return match.group(1).strip()


def parse_video_command(prompt_text: str) -> str | None:
    """Return the video prompt if the user invoked `/video`, otherwise None."""
    match = re.match(r"^\s*(?:@ai\s+)?/video\b[:\s]*(.*)$", prompt_text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return match.group(1).strip()


def parse_audio_command(prompt_text: str) -> str | None:
    """Return the spoken text prompt if the user invoked `/audio`, otherwise None."""
    match = re.match(r"^\s*(?:@ai\s+)?/audio\b[:\s]*(.*)$", prompt_text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return match.group(1).strip()


def _pcm_to_wav_bytes(raw_pcm: bytes, sample_rate: int = 24000) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into a standard WAV container for browser playback."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_pcm)
    return buf.getvalue()


def generate_image_attachment(
    client,
    prompt_text: str,
    model_name: str,
    store: GroupChatStore,
    reference_image: tuple[bytes, str] | None = None,
) -> dict:
    """Generate or edit an image via Gemini native image generation and store it."""
    if reference_image is not None:
        img_bytes, img_mime = reference_image
        contents = [
            types.Part.from_bytes(data=img_bytes, mime_type=img_mime),
            prompt_text,
        ]
    else:
        contents = prompt_text

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
        ),
    )
    response = None
    last_exc = None
    for candidate_model in _candidate_models(model_name, IMAGE_MODELS):
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE", "TEXT"],
                    ),
                )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if _is_transient_api_error(exc):
                    if attempt == 0:
                        time.sleep(1.0)
                        continue
                    break
                raise
        if response is not None:
            break

    if response is None and last_exc is not None:
        raise last_exc

    image_data = None
    image_mime = ""
    for candidate in getattr(response, "candidates", None) or []:
        parts = getattr(getattr(candidate, "content", None), "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                mime = (getattr(inline_data, "mime_type", None) or "").lower()
                if not mime or mime.startswith("image/"):
                    image_data = inline_data.data
                    image_mime = mime or "image/png"
                    break
        if image_data:
            break

    if not image_data:
        raise RuntimeError("No image was returned by the model.")

    if isinstance(image_data, str):
        import base64
        image_data = base64.b64decode(image_data)

    ext_map = {
        "image/jpeg": "jpg",
        "image/webp": "webp",
        "image/gif": "gif",
        "image/png": "png",
    }
    ext = ext_map.get(image_mime, "png")

    att = store.save_bytes_attachment(
        raw_bytes=image_data,
        file_name=f"art_{uuid.uuid4().hex[:8]}.{ext}",
        mime_type=image_mime or "image/png",
    )
    att["generated"] = True
    return att


def _clean_text_for_tts(text: str) -> str:
    """Strip Markdown syntax so TTS reads replies naturally."""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_~#>]+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def generate_audio_attachment(
    client,
    text_prompt: str,
    model_name: str,
    voice_name: str,
    store: GroupChatStore,
) -> dict:
    """Generate speech audio via Gemini TTS and store it in GroupChatStore."""
    spoken = text_prompt.strip()
    if not spoken:
        raise RuntimeError("No text provided for audio generation.")

    response = client.models.generate_content(
        model=model_name,
        contents=spoken,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice_name,
                    )
    response = None
    last_exc = None
    used_model = model_name
    for candidate_model in _candidate_models(model_name, AUDIO_MODELS):
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=spoken,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=voice_name,
                                )
                            )
                        ),
                    ),
                )
            ),
        ),
    )
                used_model = candidate_model
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if _is_transient_api_error(exc):
                    if attempt == 0:
                        time.sleep(1.0)
                        continue
                    break
                raise
        if response is not None:
            break

    if response is None and last_exc is not None:
        raise last_exc

    audio_data = None
    audio_mime = ""
    finish_reason = None
    for candidate in getattr(response, "candidates", None) or []:
        finish_reason = getattr(candidate, "finish_reason", finish_reason)
        parts = getattr(getattr(candidate, "content", None), "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                audio_data = inline_data.data
                audio_mime = (getattr(inline_data, "mime_type", None) or "").lower()
                break
        if audio_data:
            break

    if not audio_data:
        raise RuntimeError(f"No audio was returned by {model_name} (finish_reason={finish_reason}).")
        raise RuntimeError(f"No audio was returned by {used_model} (finish_reason={finish_reason}).")

    if isinstance(audio_data, str):
        audio_data = base64.b64decode(audio_data)

    if audio_data.startswith(b"RIFF") or "wav" in audio_mime:
        final_bytes = audio_data
        ext = "wav"
        final_mime = "audio/wav"
    elif "mp3" in audio_mime or "mpeg" in audio_mime:
        final_bytes = audio_data
        ext = "mp3"
        final_mime = "audio/mpeg"
    else:
        rate_match = re.search(r"rate=(\d+)", audio_mime)
        sample_rate = int(rate_match.group(1)) if rate_match else 24000
        final_bytes = _pcm_to_wav_bytes(audio_data, sample_rate=sample_rate)
        ext = "wav"
        final_mime = "audio/wav"

    att = store.save_bytes_attachment(
        raw_bytes=final_bytes,
        file_name=f"voice_{uuid.uuid4().hex[:8]}.{ext}",
        mime_type=final_mime,
    )
    att["generated"] = True
    return att


def _decode_video_payload(raw_data) -> bytes:
    if isinstance(raw_data, (bytes, bytearray)):
        return bytes(raw_data)
    if isinstance(raw_data, str):
        return base64.b64decode(raw_data)
    raise RuntimeError("Unsupported video payload format.")


def _generate_omni_video(
    client,
    prompt_text: str,
    model_name: str,
    aspect_ratio: str,
    reference_image: tuple[bytes, str] | None = None,
    status_container=None,
    heartbeat_fn=None,
) -> bytes:
    """Generate video using Gemini Omni via the Interactions API."""
    if not hasattr(client, "interactions"):
        raise RuntimeError(
            "Your installed google-genai SDK does not include client.interactions. "
            "Redeploy or run `pip install --upgrade google-genai`."
        )

    if heartbeat_fn is not None:
        heartbeat_fn()
    if status_container is not None:
        status_container.write(f"Generating video with {model_name} (Interactions API)...")

    if reference_image is not None:
        img_bytes, img_mime = reference_image
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
        interaction_input = [
            {"type": "image", "data": img_b64, "mime_type": img_mime},
            {"type": "text", "text": prompt_text},
        ]
    else:
        interaction_input = prompt_text

    create_kwargs = {"model": model_name, "input": interaction_input}
    if hasattr(types, "VideoResponseFormat"):
        create_kwargs["response_format"] = types.VideoResponseFormat(
            aspect_ratio=aspect_ratio,
        )

    try:
        interaction = client.interactions.create(**create_kwargs)
    except TypeError:
        # Fallback if SDK expects minimal kwargs without response_format
        interaction = client.interactions.create(model=model_name, input=interaction_input)

    # Poll if the interaction returned in a pending/in_progress state
    if hasattr(client.interactions, "get"):
        for _ in range(30):
            status_val = str(getattr(interaction, "status", "") or "").lower()
            if status_val not in {"in_progress", "pending", "queued", "running"}:
                break
            if heartbeat_fn is not None:
                heartbeat_fn()
            if status_container is not None:
                status_container.write("Rendering video frames...")
            time.sleep(6)
            interaction = client.interactions.get(interaction.id)

    output_video = getattr(interaction, "output_video", None)
    if output_video and getattr(output_video, "data", None):
        return _decode_video_payload(output_video.data)

    for out in getattr(interaction, "outputs", None) or []:
        out_type = str(getattr(out, "type", "") or "").lower()
        out_mime = str(getattr(out, "mime_type", "") or "").lower()
        if (out_type == "video" or out_mime.startswith("video/")) and getattr(out, "data", None):
            return _decode_video_payload(out.data)

    raise RuntimeError("No video output was returned by Gemini Omni.")


def generate_video_attachment(
    client,
    prompt_text: str,
    model_name: str,
    aspect_ratio: str,
    store: GroupChatStore,
    reference_image: tuple[bytes, str] | None = None,
    status_container=None,
    heartbeat_fn=None,
) -> dict:
    """Generate a video via Gemini Omni (Interactions API) or Veo and store it."""
    if model_name.startswith("gemini-omni"):
        video_bytes = _generate_omni_video(
            client=client,
            prompt_text=prompt_text,
            model_name=model_name,
            aspect_ratio=aspect_ratio,
            reference_image=reference_image,
            status_container=status_container,
            heartbeat_fn=heartbeat_fn,
        )
    else:
        kwargs = {
            "model": model_name,
            "prompt": prompt_text,
            "config": types.GenerateVideosConfig(aspect_ratio=aspect_ratio),
        }
        if reference_image is not None:
            img_bytes, img_mime = reference_image
            kwargs["image"] = types.Image(image_bytes=img_bytes, mime_type=img_mime)

        operation = client.models.generate_videos(**kwargs)

        max_polls = 30
        elapsed = 0
        for _ in range(max_polls):
            if getattr(operation, "done", False):
                break
            if heartbeat_fn is not None:
                heartbeat_fn()
            if status_container is not None:
                status_container.write(f"Rendering video frames... ({elapsed}s elapsed)")
            time.sleep(8)
            elapsed += 8
            operation = client.operations.get(operation)

        if not getattr(operation, "done", False):
            raise TimeoutError("Video generation timed out. Please try again.")

        if getattr(operation, "error", None):
            raise RuntimeError(str(operation.error))

        generated_videos = getattr(getattr(operation, "response", None), "generated_videos", None) or []
        if not generated_videos:
            raise RuntimeError("No video was returned by the model.")

        video_file = generated_videos[0].video
        downloaded = client.files.download(file=video_file)
        if isinstance(downloaded, (bytes, bytearray)):
            video_bytes = bytes(downloaded)
        else:
            tmp_path = os.path.join(store.upload_dir, f"tmp_{uuid.uuid4().hex}.mp4")
            os.makedirs(store.upload_dir, exist_ok=True)
            video_file.save(tmp_path)
            with open(tmp_path, "rb") as f:
                video_bytes = f.read()
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    att = store.save_bytes_attachment(
        raw_bytes=video_bytes,
        file_name=f"video_{uuid.uuid4().hex[:8]}.mp4",
        mime_type="video/mp4",
    )
    att["generated"] = True
    return att


def build_ai_media_tools(
    client,
    store: GroupChatStore,
    room: str,
    image_model: str,
    video_model: str,
    video_aspect_ratio: str,
    audio_model: str,
    audio_voice: str,
    generated_attachments: list,
    attached_image: tuple[bytes, str] | None = None,
    status_placeholder=None,
    tool_errors: list | None = None,
) -> list:
    """Build automatic Gemini function-calling tools for image, video, and audio generation."""

    def create_image(prompt: str, use_attached_photo: bool = False) -> str:
        """Generate a romantic or custom image and display it in a framed output box in chat.

        Args:
            prompt: Detailed visual description of the image to generate or edit.
            use_attached_photo: Set True only if editing or transforming a photo the user just uploaded.
        """
        store.set_typing(room, AI_NAME, action="painting an image", color=AI_COLOR, ttl_seconds=35.0)
        if status_placeholder is not None:
            status_placeholder.caption(f"🎨 Painting image with {image_model}...")
        try:
            ref = attached_image if use_attached_photo else None
            att = generate_image_attachment(
                client=client,
                prompt_text=prompt,
                model_name=image_model,
                store=store,
                reference_image=ref,
            )
            generated_attachments.append(att)
            return "Success: the generated image is ready and will be shown in the output frame."
        except Exception as exc:
            if tool_errors is not None:
                tool_errors.append(f"🎨 Image generation failed ({image_model}): {exc}")
            return f"Image generation failed: {exc}"

    def create_video(prompt: str, use_attached_photo: bool = False) -> str:
        """Generate a short video clip and display it in a framed video player in chat.

        Args:
            prompt: Detailed scene and motion description for the video.
            use_attached_photo: Set True only if animating a photo the user just uploaded.
        """
        store.set_typing(room, AI_NAME, action="creating a video", color=AI_COLOR, ttl_seconds=35.0)
        if status_placeholder is not None:
            status_placeholder.caption(f"🎬 Generating video with {video_model}...")
        try:
            ref = attached_image if use_attached_photo else None
            att = generate_video_attachment(
                client=client,
                prompt_text=prompt,
                model_name=video_model,
                aspect_ratio=video_aspect_ratio,
                store=store,
                reference_image=ref,
                heartbeat_fn=lambda: store.set_typing(
                    room, AI_NAME, action="creating a video", color=AI_COLOR, ttl_seconds=35.0
                ),
            )
            generated_attachments.append(att)
            return "Success: the generated video is ready and will be shown in the output frame."
        except Exception as exc:
            if tool_errors is not None:
                tool_errors.append(f"🎬 Video generation failed ({video_model}): {exc}")
            return f"Video generation failed: {exc}"

    def create_audio(spoken_text: str) -> str:
        """Generate a spoken voice note audio clip and display it in the chat audio player.

        Args:
            spoken_text: The exact script to speak aloud (for example: 'Say warmly: Goodnight my love, sweet dreams!'). Do not pass instructions like 'tell them goodnight'; write the actual spoken words.
        """
        store.set_typing(room, AI_NAME, action="recording a voice note", color=AI_COLOR, ttl_seconds=35.0)
        if status_placeholder is not None:
            status_placeholder.caption(f"🎙️ Recording voice note ({audio_voice})...")
        try:
            att = generate_audio_attachment(
                client=client,
                text_prompt=_clean_text_for_tts(spoken_text),
                model_name=audio_model,
                voice_name=audio_voice,
                store=store,
            )
            generated_attachments.append(att)
            return "Success: the audio voice note is ready and will be shown in the output frame."
        except Exception as exc:
            if tool_errors is not None:
                tool_errors.append(f"🎙️ Audio generation failed ({audio_model}): {exc}")
            return f"Audio generation failed: {exc}"

    return [create_image, create_video, create_audio]


def render_typing_notice(active_typers: list[dict], current_user: str, room: str) -> None:
    """Display live typing indicators for AI, other users, and self confirmation."""
    other_typers = [t for t in active_typers if t.get("sender") != current_user]
    self_typing = any(t.get("sender") == current_user for t in active_typers)

    if other_typers:
        rows_html = []
        for typer in other_typers:
            sender = typer.get("sender", "Someone")
            action = typer.get("action", "typing")
            color = typer.get("color") or AI_COLOR
            if sender == AI_NAME:
                avatar_html = "💘"
                label = f"{AI_NAME} · Wingman"
            else:
                _, avatar_html = get_user_style(sender)
                label = sender
            rows_html.append(
                f'<div class="typing-banner">'
                f'<span class="typing-avatar">{avatar_html}</span>'
                f'<span style="color:{html.escape(color)};font-weight:700;">{html.escape(label)}</span>'
                f'<span class="typing-action">is {html.escape(action)}</span>'
                f'<span class="typing-dots"><span></span><span></span><span></span></span>'
                f"</div>"
            )
        st.markdown("".join(rows_html), unsafe_allow_html=True)

    if self_typing:
        st.markdown(
            f'<div class="typing-self-pill">✍️ Others in #{html.escape(room)} can see you\'re typing...</div>',
            unsafe_allow_html=True,
        )


def mount_keyboard_typing_listener() -> None:
    """Attach a throttled JS keystroke listener to st.chat_input that pings the fragment."""
    components.html(
        """
        <script>
        (function () {
            let parentDoc;
            try {
                parentDoc = window.parent.document;
            } catch (err) {
                return;
            }
            if (!parentDoc) return;

            const STATE_KEY = "__phillzTypingState";
            const win = window.parent;
            if (!win[STATE_KEY]) {
                win[STATE_KEY] = { lastPing: 0, wasTyping: false };
            }
            const state = win[STATE_KEY];

            function findButton(label) {
                const buttons = parentDoc.querySelectorAll("button");
                for (let i = 0; i < buttons.length; i++) {
                    if ((buttons[i].innerText || "").trim() === label) {
                        const row = buttons[i].closest('[data-testid="stHorizontalBlock"]');
                        if (row) {
                            row.style.cssText = "position:fixed;left:-9999px;top:-9999px;width:1px;height:1px;overflow:hidden;opacity:0;pointer-events:none;margin:0;padding:0;";
                        }
                        return buttons[i];
                    }
                }
                return null;
            }

            function triggerButton(label, ta) {
                const btn = findButton(label);
                if (!btn) return;
                const selStart = ta.selectionStart;
                const selEnd = ta.selectionEnd;
                btn.click();
                win.requestAnimationFrame(function () {
                    const activeTa = parentDoc.querySelector('[data-testid="stChatInput"] textarea');
                    if (activeTa && parentDoc.activeElement !== activeTa) {
                        try {
                            activeTa.focus({ preventScroll: true });
                            if (typeof selStart === "number" && typeof selEnd === "number") {
                                activeTa.setSelectionRange(selStart, selEnd);
                            }
                        } catch (e) {}
                    }
                });
            }

            function bindChatInput() {
                const ta = parentDoc.querySelector('[data-testid="stChatInput"] textarea');
                if (!ta || ta.dataset.phTypingBound === "1") return;
                ta.dataset.phTypingBound = "1";

                ta.addEventListener("input", function () {
                    const hasText = ta.value.trim().length > 0;
                    const now = Date.now();
                    if (hasText) {
                        state.wasTyping = true;
                        if (now - state.lastPing > 2200) {
                            state.lastPing = now;
                            triggerButton("__typing_ping__", ta);
                        }
                    } else if (state.wasTyping) {
                        state.wasTyping = false;
                        state.lastPing = 0;
                        triggerButton("__typing_stop__", ta);
                    }
                });

                ta.addEventListener("keydown", function (e) {
                    if (e.key === "Enter" && !e.shiftKey) {
                        state.wasTyping = false;
                        state.lastPing = 0;
                    }
                });
            }

            bindChatInput();
            findButton("__typing_ping__");
            findButton("__typing_stop__");
            if (!win.__phillzTypingObserver) {
                win.__phillzTypingObserver = new MutationObserver(function () {
                    bindChatInput();
                    findButton("__typing_ping__");
                    findButton("__typing_stop__");
                });
                win.__phillzTypingObserver.observe(parentDoc.body, {
                    childList: true,
                    subtree: true
                });
            }
        })();
        </script>
        """,
        height=0,
    )


CONTAINER_SUPPORTS_BORDER = "border" in inspect.signature(st.container).parameters


def _render_media_frame(badge_text: str, render_fn) -> None:
    """Render media inside a styled output frame container when supported."""
    if CONTAINER_SUPPORTS_BORDER:
        with st.container(border=True):
            st.markdown(
                f'<span class="media-frame-badge">{html.escape(badge_text)}</span>',
                unsafe_allow_html=True,
            )
            render_fn()
    else:
        st.markdown(
            f'<span class="media-frame-badge">{html.escape(badge_text)}</span>',
            unsafe_allow_html=True,
        )
        render_fn()


def _render_attachments(msg: dict, store: GroupChatStore, key_prefix: str) -> None:
    msg_id = msg.get("id", "msg")
    for idx, att in enumerate(msg.get("attachments", [])):
        att_id = att.get("id", str(idx))
        name = att.get("name", "attachment")
        mime_type = (att.get("mime_type") or "").lower()
        is_generated = bool(att.get("generated"))
        raw_bytes = store.get_file_bytes(att_id, att.get("stored_name"))

        if not raw_bytes:
            st.caption(f"📎 {name} *(expired after restart)*")
            continue

        size_label = _format_file_size(att.get("size", len(raw_bytes)))

        if mime_type.startswith("image/"):
            badge = "🎨 AI Creation" if is_generated else "🖼️ Shared Photo"

            def _draw_image():
                st.image(raw_bytes, caption=None if is_generated else name)
                if is_generated:
                    st.download_button(
                        label=f"⬇️ Save image ({size_label})",
                        data=raw_bytes,
                        file_name=name,
                        mime=mime_type or "image/png",
                        key=f"{key_prefix}_{msg_id}_{att_id}_{idx}_dl",
                    )

            _render_media_frame(badge, _draw_image)
        elif mime_type.startswith("audio/"):
            badge = "🎙️ AI Voice Note" if is_generated else "🎵 Shared Audio"

            def _draw_audio():
                st.audio(raw_bytes, format=mime_type or "audio/wav")
                st.download_button(
                    label=f"⬇️ Save {name} ({size_label})",
                    data=raw_bytes,
                    file_name=name,
                    mime=mime_type or "audio/wav",
                    key=f"{key_prefix}_{msg_id}_{att_id}_{idx}_dl",
                )

            _render_media_frame(badge, _draw_audio)
        elif mime_type.startswith("video/"):
            badge = "🎬 AI Video" if is_generated else "🎥 Shared Video"

            def _draw_video():
                st.video(raw_bytes)
                st.download_button(
                    label=f"⬇️ Save {name} ({size_label})",
                    data=raw_bytes,
                    file_name=name,
                    mime=mime_type or "video/mp4",
                    key=f"{key_prefix}_{msg_id}_{att_id}_{idx}_dl",
                )

            _render_media_frame(badge, _draw_video)
        else:
            st.download_button(
                label=f"📄 {name} ({size_label})",
                data=raw_bytes,
                file_name=name,
                mime=mime_type or "application/octet-stream",
                key=f"{key_prefix}_{msg_id}_{att_id}_{idx}",
            )


def render_message(
    msg: dict,
    current_user: str,
    store: GroupChatStore,
    key_prefix: str = "feed",
) -> None:
    """Render a single message bubble visually differentiated by sender."""
    role = msg.get("role", "user")
    sender = msg.get("sender", "Member")
    color = msg.get("color") or get_user_style(sender)[0]
    timestamp = msg.get("timestamp", "")
    content = msg.get("content", "")

    escaped_sender = html.escape(sender)
    escaped_time = html.escape(timestamp)
    time_html = f'<span class="msg-time">{escaped_time}</span>' if timestamp else ""

    if role == "assistant":
        with st.chat_message("assistant", avatar="💘"):
            st.markdown(
                f'<div class="msg-header msg-ai">'
                f'<span class="msg-sender" style="color: {AI_COLOR};">{escaped_sender} · Wingman</span>'
                f"{time_html}</div>",
                unsafe_allow_html=True,
            )
            if content:
                st.markdown(content)
            _render_attachments(msg, store, key_prefix)
    elif sender == current_user:
        _, avatar = get_user_style(sender)
        with st.chat_message("user", avatar=avatar):
            st.markdown(
                f'<div class="msg-header msg-self">'
                f'<span class="msg-sender">You ({escaped_sender})</span>'
                f"{time_html}</div>",
                unsafe_allow_html=True,
            )
            if content:
                st.markdown(content)
            _render_attachments(msg, store, key_prefix)
    else:
        _, avatar = get_user_style(sender)
        with st.chat_message("user", avatar=avatar):
            st.markdown(
                f'<div class="msg-header msg-peer" data-peer-color="{html.escape(color)}">'
                f'<span class="msg-dot" style="background-color: {html.escape(color)};"></span>'
                f'<span class="msg-sender" style="color: {html.escape(color)};">{escaped_sender}</span>'
                f"{time_html}</div>",
                unsafe_allow_html=True,
            )
            if content:
                st.markdown(content)
            _render_attachments(msg, store, key_prefix)


st.set_page_config(
    page_title="PHILLZ Lounge · Romantic Group Chat",
    page_icon="🌹",
    layout="centered",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;0,700;1,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Romantic Midnight Velvet Background */
    .stApp,
    [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 85% 10%, rgba(157, 23, 77, 0.34) 0%, transparent 45%),
                    radial-gradient(circle at 12% 80%, rgba(190, 24, 93, 0.22) 0%, transparent 48%),
                    linear-gradient(160deg, #1d0c18 0%, #140812 52%, #0e060e 100%) !important;
        color: #fdf2f8 !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Sidebar Velvet Plum */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #210e1b 0%, #150812 100%) !important;
        border-right: 1px solid rgba(255, 143, 171, 0.16) !important;
    }

    [data-testid="stSidebar"] * {
        color: #fce7f3;
    }

    /* Global font & typography */
    html, body, [class*="css"] {
        font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    h1, h2, h3, .romantic-serif {
        font-family: "Cormorant Garamond", Georgia, serif !important;
        letter-spacing: 0.02em;
    }

    /* Glassmorphic Join Form */
    [data-testid="stForm"] {
        background: linear-gradient(145deg, rgba(56, 21, 43, 0.72), rgba(32, 12, 26, 0.85)) !important;
        border: 1px solid rgba(255, 143, 171, 0.28) !important;
        border-radius: 24px !important;
        padding: 1.5rem !important;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
        backdrop-filter: blur(14px) !important;
    }

    /* Romantic Buttons */
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(135deg, #ff4d79 0%, #c9184a 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 179, 198, 0.35) !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 16px rgba(201, 24, 74, 0.32) !important;
        transition: all 0.2s ease !important;
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 22px rgba(255, 77, 121, 0.45) !important;
        border-color: rgba(255, 204, 213, 0.6) !important;
    }

    /* Text Inputs */
    [data-testid="stTextInput"] input {
        background-color: rgba(29, 11, 24, 0.85) !important;
        color: #fff1f2 !important;
        border: 1px solid rgba(255, 143, 171, 0.28) !important;
        border-radius: 14px !important;
    }

    [data-testid="stTextInput"] input:focus {
        border-color: #ff4d79 !important;
        box-shadow: 0 0 0 2px rgba(255, 77, 121, 0.25) !important;
    }

    /* Base Chat Message Container */
    [data-testid="stChatMessage"],
    .stChatMessage {
        display: inline-flex !important;
        width: fit-content !important;
        min-width: 0 !important;
        max-width: 78% !important;
        box-sizing: border-box !important;
        gap: 10px !important;
        align-items: flex-start !important;
        padding: 10px 16px !important;
        margin-bottom: 10px !important;
        border: none !important;
        backdrop-filter: blur(10px) !important;
    }

    [data-testid="stChatMessageContent"] {
        flex: 0 1 auto !important;
        width: fit-content !important;
        min-width: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    [data-testid="stChatMessageContent"] .stMarkdown,
    [data-testid="stChatMessageContent"] div {
        width: fit-content !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    [data-testid="stChatMessageContent"] p {
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.5 !important;
        font-size: 0.95rem !important;
    }

    /* Sender label & timestamp inside each bubble */
    .msg-header {
        display: flex !important;
        align-items: center !important;
        gap: 6px !important;
        margin-bottom: 4px !important;
        font-size: 0.75rem !important;
        line-height: 1.1 !important;
    }

    .msg-sender {
        font-weight: 700 !important;
        letter-spacing: 0.02em !important;
    }

    .msg-dot {
        display: inline-block !important;
        width: 8px !important;
        height: 8px !important;
        border-radius: 50% !important;
        flex-shrink: 0 !important;
        box-shadow: 0 0 6px currentColor !important;
    }

    .msg-time {
        opacity: 0.72 !important;
        font-size: 0.7rem !important;
        font-weight: 400 !important;
    }

    /* ========================================================
       YOUR OWN MESSAGES (Right-aligned Rose Crimson Gradient)
       ======================================================== */
    [data-testid="stChatMessage"]:has(.msg-self) {
        flex-direction: row-reverse !important;
        justify-content: flex-start !important;
        align-self: flex-end !important;
        margin-left: auto !important;
        margin-right: 0 !important;
        background: linear-gradient(135deg, #ff4d79 0%, #c9184a 100%) !important;
        color: #ffffff !important;
        border-radius: 20px 20px 4px 20px !important;
        border: 1px solid rgba(255, 204, 213, 0.28) !important;
        box-shadow: 0 6px 20px rgba(201, 24, 74, 0.3) !important;
    }

    [data-testid="stChatMessage"]:has(.msg-self) p,
    [data-testid="stChatMessage"]:has(.msg-self) .msg-header {
        color: #ffffff !important;
        text-align: left !important;
    }

    [data-testid="stChatMessage"]:has(.msg-self) .msg-sender {
        color: #ffe4e6 !important;
    }

    [data-testid="stChatMessage"]:has(.msg-self) code {
        background-color: rgba(255, 255, 255, 0.22) !important;
        color: #ffffff !important;
        border-radius: 6px !important;
    }

    /* ========================================================
       OTHER PARTICIPANTS' MESSAGES (Left-aligned Rose-Plum Glass)
       ======================================================== */
    [data-testid="stChatMessage"]:has(.msg-peer) {
        flex-direction: row !important;
        justify-content: flex-start !important;
        align-self: flex-start !important;
        margin-right: auto !important;
        margin-left: 0 !important;
        background: rgba(54, 22, 42, 0.86) !important;
        color: #fdf2f8 !important;
        border-radius: 20px 20px 20px 4px !important;
        border: 1px solid rgba(255, 179, 198, 0.22) !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25) !important;
    }

    [data-testid="stChatMessage"]:has(.msg-peer) p {
        color: #fdf2f8 !important;
    }

    /* ========================================================
       AI WINGMAN MESSAGE (Left-aligned Champagne & Velvet Card)
       ======================================================== */
    [data-testid="stChatMessage"]:has(.msg-ai),
    [data-testid="stChatMessage"]:has([data-testid*="Assistant"]),
    [data-testid="stChatMessage"]:has([data-testid*="assistant"]) {
        flex-direction: row !important;
        justify-content: flex-start !important;
        align-self: flex-start !important;
        margin-right: auto !important;
        margin-left: 0 !important;
        max-width: 82% !important;
        background: linear-gradient(145deg, rgba(46, 20, 38, 0.94), rgba(31, 13, 27, 0.94)) !important;
        color: #fff1f2 !important;
        border-radius: 20px 20px 20px 4px !important;
        border: 1px solid rgba(244, 196, 148, 0.34) !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28) !important;
    }

    [data-testid="stChatMessage"]:has(.msg-ai) p,
    [data-testid="stChatMessage"]:has([data-testid*="Assistant"]) p,
    [data-testid="stChatMessage"]:has([data-testid*="assistant"]) p {
        color: #fff1f2 !important;
    }

    /* Circular profile avatars */
    [data-testid^="stChatMessageAvatar"],
    .stChatMessageAvatar {
        border-radius: 50% !important;
        overflow: hidden !important;
        width: 30px !important;
        height: 30px !important;
        min-width: 30px !important;
        min-height: 30px !important;
        margin: 2px 0 0 0 !important;
        flex-shrink: 0 !important;
        background: rgba(255, 77, 121, 0.16) !important;
        border: 1px solid rgba(255, 179, 198, 0.3) !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.28) !important;
    }

    /* Framed Media Output Card inside chat bubbles */
    [data-testid="stChatMessage"] [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(35, 13, 28, 0.92), rgba(22, 8, 18, 0.96)) !important;
        border: 1px solid rgba(244, 196, 148, 0.38) !important;
        border-radius: 16px !important;
        padding: 10px 12px !important;
        margin-top: 8px !important;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    }

    .media-frame-badge {
        font-size: 0.72rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.04em !important;
        text-transform: uppercase !important;
        color: #f4c494 !important;
        margin-bottom: 6px !important;
        display: block !important;
    }

    /* Rounded images and videos in messages */
    [data-testid="stChatMessage"] img,
    [data-testid="stChatMessage"] [data-testid="stImage"] img {
        border-radius: 12px !important;
        max-width: min(320px, 100%) !important;
        width: auto !important;
        height: auto !important;
        margin-top: 2px !important;
    }

    [data-testid="stChatMessage"] video {
        border-radius: 14px !important;
        max-width: min(360px, 100%) !important;
        margin-top: 6px !important;
        border: 1px solid rgba(255, 179, 198, 0.24) !important;
    }

    [data-testid="stChatMessage"] audio {
        min-width: 240px !important;
        max-width: min(340px, 100%) !important;
        margin-top: 6px !important;
        border-radius: 12px !important;
    }

    /* ========================================================
       ROMANTIC CHAT INPUT BAR
       ======================================================== */
    [data-testid="stChatInput"] {
        padding-bottom: 1rem !important;
    }

    [data-testid="stChatInput"] > div {
        background: rgba(44, 18, 36, 0.92) !important;
        border: 1px solid rgba(255, 143, 171, 0.28) !important;
        border-radius: 26px !important;
        padding: 5px 12px !important;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.35) !important;
        backdrop-filter: blur(12px) !important;
        transition: all 0.2s ease-in-out !important;
    }

    [data-testid="stChatInput"] > div:focus-within {
        border-color: #ff4d79 !important;
        box-shadow: 0 0 0 2px rgba(255, 77, 121, 0.3), 0 8px 26px rgba(255, 77, 121, 0.22) !important;
    }

    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: #fff1f2 !important;
        font-size: 0.95rem !important;
        line-height: 1.4 !important;
        border: none !important;
        border-radius: 20px !important;
        padding: 4px 8px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #d8a7b8 !important;
        font-size: 0.95rem !important;
    }

    [data-testid="stChatInput"] button {
        background: transparent !important;
        border: none !important;
        color: #ff4d79 !important;
        transition: transform 0.15s ease !important;
    }

    [data-testid="stChatInput"] button:hover {
        transform: scale(1.16) !important;
    }

    [data-testid="stChatInputSubmitButton"] svg {
        fill: #ff4d79 !important;
        color: #ff4d79 !important;
    }

    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 0 0 rgba(255, 77, 121, 0.55); }
        50% { box-shadow: 0 0 0 6px rgba(255, 77, 121, 0); }
    }

    .romantic-pulse {
        animation: pulseGlow 2.2s infinite;
    }

    /* ========================================================
       REAL-TIME TYPING INDICATORS & HIDDEN KEYBOARD BRIDGE
       ======================================================== */
    .typing-banner {
        display: inline-flex !important;
        align-items: center !important;
        gap: 8px !important;
        padding: 7px 14px !important;
        margin: 4px 8px 6px 0 !important;
        border-radius: 18px !important;
        background: rgba(46, 20, 38, 0.85) !important;
        border: 1px solid rgba(255, 143, 171, 0.28) !important;
        font-size: 0.83rem !important;
        color: #fce7f3 !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25) !important;
        backdrop-filter: blur(8px) !important;
    }

    .typing-avatar {
        font-size: 0.95rem !important;
    }

    .typing-action {
        color: #f9a8d4 !important;
        font-style: italic !important;
    }

    .typing-dots {
        display: inline-flex !important;
        align-items: center !important;
        gap: 3px !important;
        margin-left: 2px !important;
    }

    .typing-dots span {
        width: 5px !important;
        height: 5px !important;
        border-radius: 50% !important;
        background-color: #ff6b9d !important;
        animation: typingBounce 1.2s infinite ease-in-out !important;
    }

    .typing-dots span:nth-child(2) {
        animation-delay: 0.18s !important;
    }

    .typing-dots span:nth-child(3) {
        animation-delay: 0.36s !important;
    }

    @keyframes typingBounce {
        0%, 80%, 100% {
            transform: translateY(0);
            opacity: 0.4;
        }
        40% {
            transform: translateY(-4px);
            opacity: 1;
        }
    }

    .typing-self-pill {
        font-size: 0.74rem !important;
        color: #f9a8d4 !important;
        opacity: 0.85 !important;
        margin: 2px 0 8px 4px !important;
        text-align: right !important;
    }

    [data-testid="stElementContainer"]:has(.ph-hidden-typing-bridge),
    [data-testid="element-container"]:has(.ph-hidden-typing-bridge),
    .st-key-ph_typing_ping,
    .st-key-ph_typing_stop,
    [data-testid="stIFrame"]:has(iframe[height="0"]) {
        position: fixed !important;
        left: -9999px !important;
        top: -9999px !important;
        width: 1px !important;
        height: 1px !important;
        overflow: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Mobile screens */
    @media (max-width: 640px) {
        [data-testid="stChatMessage"]:has(.msg-self),
        [data-testid="stChatMessage"]:has(.msg-peer) {
            max-width: 86% !important;
        }
        [data-testid="stChatMessage"]:has(.msg-ai) {
            max-width: 88% !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

store = get_chat_store()
api_key = get_api_key()

if "username" not in st.session_state:
    st.session_state.username = ""

if "room" not in st.session_state:
    query_room = st.query_params.get("room", DEFAULT_ROOM)
    st.session_state.room = normalize_room_name(str(query_room))

if "ai_mode" not in st.session_state:
    st.session_state.ai_mode = "Every message"

if "chat_model" not in st.session_state:
    st.session_state.chat_model = CHAT_MODELS[0]

if "image_model" not in st.session_state:
    st.session_state.image_model = IMAGE_MODELS[0]

if "video_model" not in st.session_state:
    st.session_state.video_model = VIDEO_MODELS[0]

if "video_aspect_ratio" not in st.session_state:
    st.session_state.video_aspect_ratio = VIDEO_ASPECT_RATIOS[0]

if "audio_model" not in st.session_state:
    st.session_state.audio_model = AUDIO_MODELS[0]

if "audio_voice" not in st.session_state:
    st.session_state.audio_voice = AUDIO_VOICES[0]

if "auto_voice_replies" not in st.session_state:
    st.session_state.auto_voice_replies = False

if "client" not in st.session_state:
    st.session_state.client = None

room = st.session_state.room
participants = store.get_participants(room)

# Header
st.markdown(
    f"""
    <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 1.35rem; padding: 0.9rem 1.1rem; border-radius: 20px; background: linear-gradient(135deg, rgba(64, 22, 47, 0.72), rgba(33, 12, 27, 0.85)); border: 1px solid rgba(255, 143, 171, 0.22); box-shadow: 0 10px 28px rgba(0, 0, 0, 0.3);">
        <div style="display: flex; align-items: center; gap: 14px;">
            <div style="position: relative; width: 46px; height: 46px;">
                <div style="width: 46px; height: 46px; border-radius: 50%; background: linear-gradient(135deg, #ff4d79 0%, #c9184a 100%); display: flex; align-items: center; justify-content: center; font-size: 20px; color: white; box-shadow: 0 4px 14px rgba(255, 77, 121, 0.4);">🌹</div>
                <span class="romantic-pulse" style="position: absolute; bottom: 1px; right: 1px; width: 11px; height: 11px; background-color: #ff4d79; border: 2px solid #1d0c18; border-radius: 50%;"></span>
            </div>
            <div>
                <h2 class="romantic-serif" style="margin: 0; font-size: 1.55rem; font-weight: 700; line-height: 1.15; color: #fff1f2;">PHILLZ Lounge</h2>
                <div style="font-size: 0.8rem; color: #ffb3c6; font-weight: 500;">♥ Room #{html.escape(room)} · Intimate Live Chat</div>
            </div>
        </div>
        <div style="font-size: 0.78rem; color: #f4c494; background: rgba(244, 196, 148, 0.12); border: 1px solid rgba(244, 196, 148, 0.28); padding: 5px 12px; border-radius: 999px; font-weight: 600;">
            💘 Cupid · Studio Ready
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Join screen before entering the group chat
if not st.session_state.username:
    st.markdown("### Step into the Lounge 🌹")
    st.caption(
        "Choose your display name so everyone in the room—and your AI wingman—knows who's speaking."
    )
    with st.form("join_chat_form", clear_on_submit=False):
        name_input = st.text_input("Your display name", placeholder="e.g. Sophia")
        room_input = st.text_input(
            "Lounge room",
            value=st.session_state.room,
            help="Share the same room name (or ?room=name URL) with someone special or your group.",
        )
        submitted = st.form_submit_button("Enter the Lounge ♥", use_container_width=True)
        if submitted:
            cleaned_name = name_input.strip()
            if not cleaned_name:
                st.warning("Please enter a display name to enter.")
            elif cleaned_name.lower() == AI_NAME.lower():
                st.warning(f'Please choose a name other than "{AI_NAME}".')
            else:
                target_room = normalize_room_name(room_input)
                st.session_state.username = cleaned_name
                st.session_state.room = target_room
                st.query_params["room"] = target_room
                st.rerun()
    st.stop()

username = st.session_state.username
user_color, user_avatar = get_user_style(username)
room_messages = store.get_messages(room)

with st.sidebar:
    st.subheader("Your Vibe")
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;padding:8px 12px;'
        f'border-radius:14px;background:rgba(255,77,121,0.12);border:1px solid rgba(255,143,171,0.24);margin-bottom:10px;">'
        f'<span style="font-size:1.1rem;">{user_avatar}</span>'
        f'<span style="font-weight:700;color:{user_color};">{html.escape(username)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    if st.button("Change name / lounge", use_container_width=True):
        st.session_state.username = ""
        st.rerun()

    st.divider()
    st.subheader("Private Lounge")
    new_room = st.text_input("Room ID", value=room, help="Share ?room=<id> in the URL.")
    if st.button("Switch lounge", use_container_width=True):
        target_room = normalize_room_name(new_room)
        st.session_state.room = target_room
        st.query_params["room"] = target_room
        st.rerun()

    st.caption(f"💌 **Messages in #{room}:** {len(room_messages)}")

    st.divider()
    st.subheader("In This Lounge")
    st.markdown(f"- 💘 **{AI_NAME} · Wingman**")
    listed_names = set()
    for participant_name, participant_color in participants:
        listed_names.add(participant_name)
        _, participant_avatar = get_user_style(participant_name)
        you_tag = " *(you)*" if participant_name == username else ""
        st.markdown(
            f'- {participant_avatar} <span style="color:{participant_color};font-weight:600;">'
            f"{html.escape(participant_name)}</span>{you_tag}",
            unsafe_allow_html=True,
        )
    if username not in listed_names:
        st.markdown(
            f'- {user_avatar} <span style="color:{user_color};font-weight:600;">'
            f"{html.escape(username)}</span> *(you)*",
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Wingman Mode")
    st.session_state.ai_mode = st.radio(
        "When should Cupid reply?",
        options=["Every message", "Only when @ai is mentioned"],
        index=0 if st.session_state.ai_mode == "Every message" else 1,
    )
    st.session_state.chat_model = st.selectbox(
        "Chat model (auto-fallback on 503)",
        options=CHAT_MODELS,
        index=CHAT_MODELS.index(st.session_state.chat_model)
        if st.session_state.chat_model in CHAT_MODELS
        else 0,
    )

    st.divider()
    st.subheader("Image Studio 🎨")
    st.session_state.image_model = st.selectbox(
        "Image model",
        options=IMAGE_MODELS,
        index=IMAGE_MODELS.index(st.session_state.image_model)
        if st.session_state.image_model in IMAGE_MODELS
        else 0,
    )
    st.caption("Ask naturally (e.g. *generate a rose*) or type `/image <prompt>`.")

    st.divider()
    st.subheader("Video Studio 🎬")
    st.session_state.video_model = st.selectbox(
        "Video model",
        options=VIDEO_MODELS,
        index=VIDEO_MODELS.index(st.session_state.video_model)
        if st.session_state.video_model in VIDEO_MODELS
        else 0,
    )
    st.session_state.video_aspect_ratio = st.radio(
        "Aspect ratio",
        options=VIDEO_ASPECT_RATIOS,
        horizontal=True,
        index=VIDEO_ASPECT_RATIOS.index(st.session_state.video_aspect_ratio)
        if st.session_state.video_aspect_ratio in VIDEO_ASPECT_RATIOS
        else 0,
    )
    st.caption("Type `/video <prompt>` in chat (attach a photo for image-to-video).")

    st.divider()
    st.subheader("Audio Studio 🎙️")
    st.session_state.audio_model = st.selectbox(
        "TTS model",
        options=AUDIO_MODELS,
        index=AUDIO_MODELS.index(st.session_state.audio_model)
        if st.session_state.audio_model in AUDIO_MODELS
        else 0,
    )
    st.session_state.audio_voice = st.selectbox(
        "Voice",
        options=AUDIO_VOICES,
        index=AUDIO_VOICES.index(st.session_state.audio_voice)
        if st.session_state.audio_voice in AUDIO_VOICES
        else 0,
    )
    st.session_state.auto_voice_replies = st.checkbox(
        "Speak AI text replies aloud",
        value=st.session_state.auto_voice_replies,
        help="Also attach a voice note whenever Cupid replies with text.",
    )
    st.caption("Type `/audio <text>` in chat (e.g. `/audio Say warmly: Good night!`).")

    if not hasattr(st, "fragment"):
        if st.button("Refresh messages", use_container_width=True):
            st.rerun()
    if st.button("Clear lounge history", use_container_width=True):
        store.clear_room(room)
        st.rerun()


def _render_chat_feed() -> None:
    current_room = st.session_state.room
    current_user = st.session_state.username
    current_messages = store.get_messages(current_room)
    for message in current_messages:
        render_message(
            message,
            current_user=current_user,
            store=store,
            key_prefix="feed",
        )
    if not current_messages:
        st.markdown("### Break the ice 🥂")
        st.caption(
            f"Invite others to `#{current_room}` (`?room={current_room}`) "
            "and let the conversation spark."
        )
    render_typing_notice(store.get_active_typers(current_room), current_user, current_room)


if hasattr(st, "fragment"):
    @st.fragment(run_every="1.5s")
    def render_live_chat_feed() -> None:
        st.markdown('<span class="ph-hidden-typing-bridge"></span>', unsafe_allow_html=True)
        c_ping, c_stop = st.columns(2)
        with c_ping:
            if st.button("__typing_ping__", key="ph_typing_ping"):
                store.set_typing(
                    st.session_state.room,
                    st.session_state.username,
                    action="typing",
                    color=get_user_style(st.session_state.username)[0],
                    ttl_seconds=5.5,
                )
        with c_stop:
            if st.button("__typing_stop__", key="ph_typing_stop"):
                store.clear_typing(st.session_state.room, st.session_state.username)
        _render_chat_feed()

    render_live_chat_feed()
else:
    _render_chat_feed()

if not api_key and st.session_state.ai_mode == "Every message":
    st.info(
        "Gemini is not configured yet. Set `GEMINI_API_KEY` in your environment "
        "or add `GEMINI_API_KEY = \"...\"` to `.streamlit/secrets.toml` "
        "(you can still switch Wingman Mode to `Only when @ai is mentioned` to chat with others)."
    )

if st.session_state.get("last_media_warning"):
    st.warning(st.session_state.pop("last_media_warning"))

CHAT_INPUT_SUPPORTS_FILES = "accept_file" in inspect.signature(st.chat_input).parameters
fallback_uploads = []

if not CHAT_INPUT_SUPPORTS_FILES:
    if "uploader_nonce" not in st.session_state:
        st.session_state.uploader_nonce = 0
    uploader_container = (
        st.popover("📎 Share photos or files")
        if hasattr(st, "popover")
        else st.expander("📎 Share photos or files", expanded=False)
    )
    with uploader_container:
        fallback_uploads = st.file_uploader(
            "Attach pictures or files to your next message",
            type=ALLOWED_UPLOAD_TYPES,
            accept_multiple_files=True,
            key=f"fallback_uploader_{st.session_state.uploader_nonce}",
        ) or []

placeholder_text = (
    f"Message #{room}, attach 📎, or ask for an image, video, or voice note..."
    if st.session_state.ai_mode == "Every message"
    else f"Message #{room}, attach 📎, @ai, /image, /audio, or /video..."
)

if CHAT_INPUT_SUPPORTS_FILES:
    prompt = st.chat_input(
        placeholder_text,
        accept_file="multiple",
        file_type=ALLOWED_UPLOAD_TYPES,
    )
else:
    prompt = st.chat_input(placeholder_text)

if hasattr(st, "fragment"):
    mount_keyboard_typing_listener()

if prompt:
    if hasattr(prompt, "text") or hasattr(prompt, "files"):
        prompt_text = (getattr(prompt, "text", "") or "").strip()
        uploaded_files = list(getattr(prompt, "files", None) or [])
    else:
        prompt_text = str(prompt).strip()
        uploaded_files = list(fallback_uploads)

    attachments = []
    oversized_names = []
    for uploaded_file in uploaded_files:
        if getattr(uploaded_file, "size", len(uploaded_file.getvalue())) > MAX_UPLOAD_BYTES:
            oversized_names.append(getattr(uploaded_file, "name", "file"))
            continue
        attachments.append(store.save_attachment(uploaded_file))

    if oversized_names:
        st.warning(
            f"Skipped files over 15 MB: {', '.join(oversized_names)}"
        )

    if not prompt_text and not attachments:
        st.stop()

    if not CHAT_INPUT_SUPPORTS_FILES and fallback_uploads:
        st.session_state.uploader_nonce += 1

    image_prompt = parse_image_command(prompt_text)
    video_prompt = parse_video_command(prompt_text)
    audio_prompt = parse_audio_command(prompt_text)

    first_image = next(
        (a for a in attachments if (a.get("mime_type") or "").startswith("image/")),
        None,
    )
    attached_ref_image = None
    if first_image is not None:
        img_bytes = store.get_file_bytes(first_image["id"], first_image.get("stored_name"))
        if img_bytes:
            attached_ref_image = (img_bytes, first_image["mime_type"])

    now_str = datetime.now().strftime("%H:%M")
    user_msg = {
        "id": uuid.uuid4().hex[:12],
        "role": "user",
        "sender": username,
        "color": user_color,
        "timestamp": now_str,
        "content": prompt_text,
        "attachments": attachments,
    }
    store.add_message(room, user_msg)
    store.clear_typing(room, username)

    if image_prompt is not None:
        render_message(user_msg, current_user=username, store=store, key_prefix="preview")

        if not image_prompt:
            st.warning(
                "Describe the image after `/image` "
                "(for example: `/image a single vibrant red rose with dew drops`)."
            )
            st.stop()

        if not api_key:
            st.info(
                "Gemini is not configured yet. Add `GEMINI_API_KEY` in Secrets or environment variables."
            )
            st.stop()

        with st.chat_message("assistant", avatar="💘"):
            st.markdown(
                f'<div class="msg-header msg-ai">'
                f'<span class="msg-sender" style="color: {AI_COLOR};">{AI_NAME} · Wingman</span>'
                f'<span class="msg-time">{datetime.now().strftime("%H:%M")}</span></div>',
                unsafe_allow_html=True,
            )
            store.set_typing(room, AI_NAME, action="painting an image", color=AI_COLOR, ttl_seconds=35.0)
            with st.spinner(f"🎨 Creating image with {st.session_state.image_model}..."):
                try:
                    if st.session_state.client is None:
                        st.session_state.client = genai.Client(api_key=api_key)

                    image_att = generate_image_attachment(
                        client=st.session_state.client,
                        prompt_text=image_prompt,
                        model_name=st.session_state.image_model,
                        store=store,
                        reference_image=attached_ref_image,
                    )
                except APIError as error:
                    st.error(f"Image generation failed: {error}")
                except Exception as error:
                    st.error(f"Could not generate image: {error}")
                else:
                    store.add_message(
                        room,
                        {
                            "id": uuid.uuid4().hex[:12],
                            "role": "assistant",
                            "sender": AI_NAME,
                            "color": AI_COLOR,
                            "timestamp": datetime.now().strftime("%H:%M"),
                            "content": f"🎨 Created for you: *{image_prompt}*",
                            "attachments": [image_att],
                        },
                    )
                    store.clear_typing(room, AI_NAME)
                    st.rerun()
                finally:
                    store.clear_typing(room, AI_NAME)
        st.stop()

    if audio_prompt is not None:
        render_message(user_msg, current_user=username, store=store, key_prefix="preview")

        if not audio_prompt:
            st.warning(
                "Add the text you want spoken after `/audio` "
                "(for example: `/audio Say warmly: You make my evening brighter`)."
            )
            st.stop()

        if not api_key:
            st.info(
                "Gemini is not configured yet. Add `GEMINI_API_KEY` in Secrets or environment variables."
            )
            st.stop()

        with st.chat_message("assistant", avatar="💘"):
            st.markdown(
                f'<div class="msg-header msg-ai">'
                f'<span class="msg-sender" style="color: {AI_COLOR};">{AI_NAME} · Wingman</span>'
                f'<span class="msg-time">{datetime.now().strftime("%H:%M")}</span></div>',
                unsafe_allow_html=True,
            )
            store.set_typing(room, AI_NAME, action="recording a voice note", color=AI_COLOR, ttl_seconds=35.0)
            with st.spinner(f"🎙️ Generating voice note ({st.session_state.audio_voice})..."):
                try:
                    if st.session_state.client is None:
                        st.session_state.client = genai.Client(api_key=api_key)

                    audio_att = generate_audio_attachment(
                        client=st.session_state.client,
                        text_prompt=audio_prompt,
                        model_name=st.session_state.audio_model,
                        voice_name=st.session_state.audio_voice,
                        store=store,
                    )
                except APIError as error:
                    st.error(f"Audio generation failed: {error}")
                except Exception as error:
                    st.error(f"Could not generate audio: {error}")
                else:
                    store.add_message(
                        room,
                        {
                            "id": uuid.uuid4().hex[:12],
                            "role": "assistant",
                            "sender": AI_NAME,
                            "color": AI_COLOR,
                            "timestamp": datetime.now().strftime("%H:%M"),
                            "content": f"🎙️ Voice note ({st.session_state.audio_voice}): *{audio_prompt}*",
                            "attachments": [audio_att],
                        },
                    )
                    store.clear_typing(room, AI_NAME)
                    st.rerun()
                finally:
                    store.clear_typing(room, AI_NAME)
        st.stop()

    if video_prompt is not None:
        first_image = next(
            (a for a in attachments if (a.get("mime_type") or "").startswith("image/")),
            None,
        )
        effective_video_prompt = video_prompt or (
            "Smooth cinematic motion bringing this image to life." if first_image else ""
        )

        render_message(user_msg, current_user=username, store=store, key_prefix="preview")

        if not effective_video_prompt:
            st.warning(
                "Describe the video after `/video` (for example: `/video sunset boat ride in Venice`), "
                "or attach a photo with `/video`."
            )
            st.stop()

        if not api_key:
            st.info(
                "Gemini is not configured yet. Add `GEMINI_API_KEY` in Secrets or environment variables."
            )
            st.stop()

        with st.chat_message("assistant", avatar="💘"):
            st.markdown(
                f'<div class="msg-header msg-ai">'
                f'<span class="msg-sender" style="color: {AI_COLOR};">{AI_NAME} · Wingman</span>'
                f'<span class="msg-time">{datetime.now().strftime("%H:%M")}</span></div>',
                unsafe_allow_html=True,
            )
            store.set_typing(room, AI_NAME, action="creating a video", color=AI_COLOR, ttl_seconds=35.0)
            with st.status(
                f"🎬 Creating video with {st.session_state.video_model}...",
                expanded=True,
            ) as status:
                try:
                    if st.session_state.client is None:
                        st.session_state.client = genai.Client(api_key=api_key)

                    ref_image = None
                    if first_image is not None:
                        img_bytes = store.get_file_bytes(
                            first_image["id"], first_image.get("stored_name")
                        )
                        if img_bytes:
                            ref_image = (img_bytes, first_image["mime_type"])

                    video_att = generate_video_attachment(
                        client=st.session_state.client,
                        prompt_text=effective_video_prompt,
                        model_name=st.session_state.video_model,
                        aspect_ratio=st.session_state.video_aspect_ratio,
                        store=store,
                        reference_image=ref_image,
                        status_container=status,
                        heartbeat_fn=lambda: store.set_typing(
                            room, AI_NAME, action="creating a video", color=AI_COLOR, ttl_seconds=35.0
                        ),
                    )
                except APIError as error:
                    status.update(label="Video generation failed", state="error")
                    st.error(
                        f"Video request failed: {error}. "
                        "Note: Video generation typically requires a billing-enabled Gemini API key."
                    )
                except Exception as error:
                    status.update(label="Video generation failed", state="error")
                    st.error(f"Could not generate video: {error}")
                else:
                    status.update(label="🎬 Video ready!", state="complete", expanded=False)
                    store.add_message(
                        room,
                        {
                            "id": uuid.uuid4().hex[:12],
                            "role": "assistant",
                            "sender": AI_NAME,
                            "color": AI_COLOR,
                            "timestamp": datetime.now().strftime("%H:%M"),
                            "content": f"🎬 Generated video for: *{effective_video_prompt}*",
                            "attachments": [video_att],
                        },
                    )
                    store.clear_typing(room, AI_NAME)
                    st.rerun()
                finally:
                    store.clear_typing(room, AI_NAME)
        st.stop()

    if not should_ai_respond(prompt_text, st.session_state.ai_mode):
        st.rerun()

    # Show the user's message immediately while streaming the AI reply
    render_message(user_msg, current_user=username, store=store, key_prefix="preview")

    if not api_key:
        st.info(
            "Gemini is not configured yet. Add `GEMINI_API_KEY` in Secrets or environment variables."
        )
        st.stop()

    with st.chat_message("assistant", avatar="💘"):
        st.markdown(
            f'<div class="msg-header msg-ai">'
            f'<span class="msg-sender" style="color: {AI_COLOR};">{AI_NAME} · Wingman</span>'
            f'<span class="msg-time">{datetime.now().strftime("%H:%M")}</span></div>',
            unsafe_allow_html=True,
        )
        status_placeholder = st.empty()
        status_placeholder.markdown(
            '<div class="typing-banner">'
            f'<span style="color:{AI_COLOR};font-weight:700;">{AI_NAME}</span>'
            '<span class="typing-action">is typing</span>'
            '<span class="typing-dots"><span></span><span></span><span></span></span>'
            "</div>",
            unsafe_allow_html=True,
        )
        response_placeholder = st.empty()
        full_response = ""
        generated_attachments = []
        tool_errors = []

        store.set_typing(room, AI_NAME, action="typing", color=AI_COLOR, ttl_seconds=30.0)
        try:
            if st.session_state.client is None:
                st.session_state.client = genai.Client(api_key=api_key)

            latest_messages = store.get_messages(room)
            history, latest_user_parts = prepare_gemini_turn_payload(latest_messages, store)
            media_tools = build_ai_media_tools(
                client=st.session_state.client,
                store=store,
                room=room,
                image_model=st.session_state.image_model,
                video_model=st.session_state.video_model,
                video_aspect_ratio=st.session_state.video_aspect_ratio,
                audio_model=st.session_state.audio_model,
                audio_voice=st.session_state.audio_voice,
                generated_attachments=generated_attachments,
                attached_image=attached_ref_image,
                status_placeholder=status_placeholder,
                tool_errors=tool_errors,
            )
            chat = init_chat_session(st.session_state.client, history, room, tools=media_tools)
            models_to_try = _candidate_models(st.session_state.chat_model, CHAT_MODELS)
            stream_succeeded = False
            last_api_error = None
            for model_idx, candidate_chat_model in enumerate(models_to_try):
                for attempt in range(2):
                    try:
                        chat = init_chat_session(
                            st.session_state.client,
                            history,
                            room,
                            tools=media_tools,
                            model_name=candidate_chat_model,
                        )
                        for chunk in chat.send_message_stream(latest_user_parts):
                            chunk_text = getattr(chunk, "text", None)
                            if chunk_text:
                                if not full_response:
                                    status_placeholder.empty()
                                full_response += chunk_text
                                cleaned_preview = re.sub(r"^\s*\[PHILLZ AI\]:\s*", "", full_response)
                                response_placeholder.markdown(cleaned_preview + "▌")
                                store.set_typing(room, AI_NAME, action="typing", color=AI_COLOR, ttl_seconds=20.0)
                        stream_succeeded = True
                        break
                    except APIError as err:
                        last_api_error = err
                        if (
                            _is_transient_api_error(err)
                            and not full_response
                            and not generated_attachments
                        ):
                            if attempt == 0:
                                status_placeholder.caption(
                                    f"⚡ {candidate_chat_model} is busy — retrying..."
                                )
                                time.sleep(1.2)
                                continue
                            if model_idx + 1 < len(models_to_try):
                                next_model = models_to_try[model_idx + 1]
                                status_placeholder.caption(
                                    f"⚡ {candidate_chat_model} is experiencing high demand — switching to {next_model}..."
                                )
                            break
                        raise
                if stream_succeeded:
                    break

            for chunk in chat.send_message_stream(latest_user_parts):
                chunk_text = getattr(chunk, "text", None)
                if chunk_text:
                    if not full_response:
                        status_placeholder.empty()
                    full_response += chunk_text
                    cleaned_preview = re.sub(r"^\s*\[PHILLZ AI\]:\s*", "", full_response)
                    response_placeholder.markdown(cleaned_preview + "▌")
                    store.set_typing(room, AI_NAME, action="typing", color=AI_COLOR, ttl_seconds=20.0)
            if not stream_succeeded and last_api_error is not None:
                raise last_api_error

            status_placeholder.empty()
            full_response = re.sub(r"^\s*\[PHILLZ AI\]:\s*", "", full_response).strip()

            # Fallback: if model still emitted {"image": "..."} text, extract it and generate the real media
            json_media_match = re.search(
                r'\{\s*"(image|video|audio)"\s*:\s*"([^"]+)"\s*\}',
                full_response,
            )
            if json_media_match and not generated_attachments:
                media_kind, media_prompt = json_media_match.group(1), json_media_match.group(2)
                full_response = (
                    full_response[: json_media_match.start()]
                    + full_response[json_media_match.end() :]
                ).strip()
                try:
                    if media_kind == "image":
                        store.set_typing(room, AI_NAME, action="painting an image", color=AI_COLOR, ttl_seconds=35.0)
                        generated_attachments.append(
                            generate_image_attachment(
                                client=st.session_state.client,
                                prompt_text=media_prompt,
                                model_name=st.session_state.image_model,
                                store=store,
                                reference_image=attached_ref_image,
                            )
                        )
                    elif media_kind == "video":
                        store.set_typing(room, AI_NAME, action="creating a video", color=AI_COLOR, ttl_seconds=35.0)
                        generated_attachments.append(
                            generate_video_attachment(
                                client=st.session_state.client,
                                prompt_text=media_prompt,
                                model_name=st.session_state.video_model,
                                aspect_ratio=st.session_state.video_aspect_ratio,
                                store=store,
                                reference_image=attached_ref_image,
                                heartbeat_fn=lambda: store.set_typing(
                                    room, AI_NAME, action="creating a video", color=AI_COLOR, ttl_seconds=35.0
                                ),
                            )
                        )
                    elif media_kind == "audio":
                        store.set_typing(room, AI_NAME, action="recording a voice note", color=AI_COLOR, ttl_seconds=35.0)
                        generated_attachments.append(
                            generate_audio_attachment(
                                client=st.session_state.client,
                                text_prompt=media_prompt,
                                model_name=st.session_state.audio_model,
                                voice_name=st.session_state.audio_voice,
                                store=store,
                            )
                        )
                except Exception as media_err:
                    tool_errors.append(f"Could not render {media_kind}: {media_err}")

            if full_response:
                response_placeholder.markdown(full_response)
            elif generated_attachments:
                full_response = "Here you go! ✨"
                response_placeholder.markdown(full_response)
            else:
                full_response = "Gemini returned no text for that prompt."
                response_placeholder.markdown(full_response)
        except APIError as error:
            status_placeholder.empty()
            response_placeholder.empty()
            st.error(f"Gemini request failed: {error}")
        except RuntimeError:
            status_placeholder.empty()
            response_placeholder.empty()
            st.session_state.client = genai.Client(api_key=api_key)
            st.warning("Connection reset. Please send your message again.")
        else:
            reply_attachments = list(generated_attachments)
            has_audio_already = any(
                (a.get("mime_type") or "").startswith("audio/") for a in reply_attachments
            )
            if st.session_state.auto_voice_replies and full_response and not has_audio_already:
                spoken_reply = _clean_text_for_tts(full_response)[:1500]
                if spoken_reply:
                    try:
                        voice_att = generate_audio_attachment(
                            client=st.session_state.client,
                            text_prompt=spoken_reply,
                            model_name=st.session_state.audio_model,
                            voice_name=st.session_state.audio_voice,
                            store=store,
                        )
                        reply_attachments.append(voice_att)
                    except Exception as voice_err:
                        tool_errors.append(
                            f"🎙️ Voice reply failed ({st.session_state.audio_model}): {voice_err}"
                        )

            if tool_errors:
                st.session_state.last_media_warning = " | ".join(tool_errors)

            store.add_message(
                room,
                {
                    "id": uuid.uuid4().hex[:12],
                    "role": "assistant",
                    "sender": AI_NAME,
                    "color": AI_COLOR,
                    "timestamp": datetime.now().strftime("%H:%M"),
                    "content": full_response,
                    "attachments": reply_attachments,
                },
            )
            store.clear_typing(room, AI_NAME)
            st.rerun()
        finally:
            store.clear_typing(room, AI_NAME)
