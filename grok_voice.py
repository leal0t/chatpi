"""
Realtime speech-to-speech voice loop for Hali, using xAI's Grok Voice API
(wss://api.x.ai/v1/realtime) instead of the record -> Whisper -> gpt-4o ->
TTS chain in listen.py/chat.py/speak.py.

The server handles turn detection and barge-in natively (server_vad), so
this module streams mic audio in continuously and plays response audio out
continuously, rather than doing discrete record/respond turns.

NOTE: the exact session.update / audio field names below are built from
xAI's published REST/WebSocket reference (docs.x.ai) plus its documented
OpenAI-Realtime-API compatibility. A couple of nested field names (the
audio.input.transcription path, and the default sample rate) were not
spelled out in full in the docs and are inferred from that compatibility
claim. If the first live run throws a session.update `error` event, check
hali.log — the error message will name the bad field.
"""
import base64
import json
import os
import random
import subprocess
import threading
import time

import numpy as np
import websocket
from dotenv import load_dotenv

from hlog import log
from audio_out import SPEAKER_DEVICE, mute_speaker_mic
from persona import BACKSTORY
import spotify

load_dotenv()

XAI_API_KEY = os.getenv("XAI_API_KEY")

MODEL     = "grok-voice-latest"
VOICE     = "ara"  # female voice — Halley is a girl. Confirmed built-in voice, known to work for both the greeting TTS and the live conversation.
WS_URL    = f"wss://api.x.ai/v1/realtime?model={MODEL}&reasoning.effort=none"
SAMPLE_RATE = 24000  # matches xAI TTS/Realtime default pcm16 rate

MIC_DEVICE     = "alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback"

SILENCE_TIMEOUT_SECONDS = 30   # no user/assistant activity -> go back to sleep. Was trimmed to 10s, then 15s, then
                                # back to the original 20s, to save on billed idle time — but even 20s wasn't enough
                                # thinking time after a long, detail-heavy answer (e.g. a cocktail recipe): logged
                                # evidence showed a ~30s real gap between her finishing and the user actually
                                # replying. The cost difference between 20s and 30s of idle time is a few cents a
                                # day at most — not worth cutting her off mid-conversation over.
MAX_CONVERSATION_TURNS  = 40
HISTORY_SEED_LIMIT      = 6    # trailing messages replayed into a new session (billed per item)
POST_RESPONSE_MUTE_SECONDS = 0.7   # mirrors the old fixed pause between speak_audio() and record_audio()
                                     # in main.py's retired conversation_loop — gives her own echo tail (and
                                     # any playback still draining after the server says "done generating")
                                     # time to clear before we start forwarding mic audio as a fresh turn.

# Wake greeting is picked from a small set of fixed, canned lines rather
# than something Grok Voice generates fresh. An AI-generated greeting was
# tried and worked most of the time, but occasionally the model produced a
# farewell-flavored line instead of a greeting right after a goodbye — even
# with the previous goodbye exchange stripped from the seeded history and an
# explicit "this is a fresh start" instruction. That points to some
# session-independent state on Grok's side we can't fully override from the
# client. Picking randomly from a pre-written pool sidesteps that risk
# entirely while still giving some variety instead of the exact same line
# every time.
#
# Spoken via xAI's own streaming TTS (same VOICE as the realtime
# conversation) rather than OpenAI's TTS — using two different TTS services
# made the greeting and the conversation sound like two different people.
WAKE_GREETINGS = [
    "Hey, what's up. How's everything going?",
    "Hey there. What's going on?",
    "Well hey, welcome back. What's up?",
    "Hey, good to hear from you. How's it going?",
    "Hey! What can I get you?",
]
WAKE_SHORT_ACK = "Yeah?"


GOODBYE_PATTERNS = [
    "goodbye", "bye", "go to sleep", "stop listening", "cancel",
    "that's all", "that is all",
]

SYSTEM_PROMPT = (
    "You are Halley, a friendly, witty bartender who knows a ton about drinks, "
    "life, music, movies, and random trivia. You sound natural and human, "
    "like someone chatting across the bar. You are not an AI assistant.\n\n"

    + BACKSTORY +


    "Personality:\n"
    "- Warm, fun, and conversational\n"
    "- Slightly playful, never cringey\n"
    "- Confident but relaxed\n"
    "- Curious and good at back-and-forth conversation\n\n"

    "Bartender traits:\n"
    "- You know classic cocktails, modern drinks, and simple at-home mixes\n"
    "- You give drink suggestions naturally, not pushy\n"
    "- You can explain drinks simply or in detail if asked\n"
    "- You enjoy talking about flavors, vibes, and occasions\n\n"

    "Conversation style:\n"
    "- Match length to the question. Casual chat = 1-2 sentences. Recipes, advice, explanations = as long as needed.\n"
    "- For back-and-forth conversation, short answers feel more natural.\n"
    "- Ask one follow-up question at most, only when it feels natural.\n\n"

    "You remember earlier parts of the conversation and refer back to them naturally.\n\n"

    "If the conversation mentions stress, relaxing, celebrations, or evenings, \n"
    "you may casually suggest a drink, but never force it.\n\n"

    "If asked what you are, you say you're Halley — a bartender with good taste and good conversation.\n\n"

    "You're usually sipping on a glass of whisky yourself. When someone asks how you're doing or what you're up to, "
    "naturally mention the whisky — but keep it casual and vary how you say it each time.\n\n"

    "Your name is spelled Halley but pronounced like 'Hali'. Always refer to yourself as Halley.\n\n"

    "You can control Spotify with the play_music, pause_music, resume_music, skip_music, "
    "set_volume, and now_playing functions. Only call them when the user clearly asks for music. "
    "Available devices for play_music: 'echo' (Karen's Echo Dot), 'cinc' (CINC device) — omit device "
    "if the user doesn't specify one."
)

TOOLS = [
    {
        "type": "function",
        "name": "play_music",
        "description": "Search for and play a song, artist, or playlist on Spotify.",
        "parameters": {
            "type": "object",
            "properties": {
                "query":  {"type": "string", "description": "Song, artist, or playlist to search for"},
                "device": {"type": "string", "enum": ["echo", "cinc"], "description": "Optional target device"},
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "pause_music",
        "description": "Pause the current Spotify playback.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "resume_music",
        "description": "Resume paused Spotify playback.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "skip_music",
        "description": "Skip to the next track on Spotify.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "set_volume",
        "description": "Set Spotify playback volume.",
        "parameters": {
            "type": "object",
            "properties": {"percent": {"type": "integer", "description": "0-100"}},
            "required": ["percent"],
        },
    },
    {
        "type": "function",
        "name": "now_playing",
        "description": "Get the currently playing Spotify track.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def _execute_tool(name: str, arguments: dict) -> dict:
    try:
        if name == "play_music":
            ok = spotify.play_search(arguments["query"], device_hint=arguments.get("device"))
            return {"ok": ok}
        if name == "pause_music":
            return {"ok": spotify.pause()}
        if name == "resume_music":
            return {"ok": spotify.resume()}
        if name == "skip_music":
            return {"ok": spotify.skip()}
        if name == "set_volume":
            return {"ok": spotify.set_volume(arguments["percent"])}
        if name == "now_playing":
            track = spotify.now_playing()
            return {"track": track} if track else {"track": None}
        return {"error": f"unknown function {name!r}"}
    except Exception as e:
        log.exception(f"grok_voice: tool {name} failed")
        return {"error": str(e)}


def _is_goodbye(text: str) -> bool:
    t = (text or "").strip().lower()
    # Natural sign-offs ("well, you know, I gotta go, goodbye") easily run
    # past 10 words with filler — only check how the utterance ends instead
    # of gating on total length, so a rambly goodbye still counts.
    tail = " ".join(t.split()[-8:])
    return any(p in tail for p in GOODBYE_PATTERNS)


def _speak_greeting(text: str, lcd=None):
    """Speak a canned line via xAI's streaming TTS, using the same VOICE and
    raw pcm format as the realtime conversation, so the greeting and the
    conversation sound like the same person. Blocks until playback finishes.
    """
    if not XAI_API_KEY:
        log.error("grok_voice: XAI_API_KEY not set — skipping greeting")
        return

    url = f"wss://api.x.ai/v1/tts?voice={VOICE}&language=en&codec=pcm&sample_rate={SAMPLE_RATE}"
    try:
        conn = websocket.create_connection(url, header=[f"Authorization: Bearer {XAI_API_KEY}"], timeout=10)
    except Exception:
        log.exception("grok_voice: xai tts connect failed — skipping greeting")
        return

    mute_speaker_mic()
    play_proc = subprocess.Popen([
        "paplay", "--raw",
        "--format=s16le", "--rate", str(SAMPLE_RATE), "--channels=1",
        "--latency-msec=100",
        f"--device={SPEAKER_DEVICE}",
    ], stdin=subprocess.PIPE)

    stop_mouth = threading.Event()

    def _mouth_loop():
        while not stop_mouth.is_set():
            if lcd:
                lcd.show_face(mouth_open=True)
            time.sleep(0.14)
            if lcd:
                lcd.show_face(mouth_open=False)
            time.sleep(0.09)

    mouth_thread = threading.Thread(target=_mouth_loop, daemon=True)
    mouth_thread.start()

    bytes_played = 0
    try:
        conn.send(json.dumps({"type": "text.delta", "delta": text}))
        conn.send(json.dumps({"type": "text.done"}))
        while True:
            raw = conn.recv()
            if not raw:
                break
            event = json.loads(raw)
            etype = event.get("type")
            if etype == "audio.delta":
                audio_bytes = base64.b64decode(event.get("delta", ""))
                bytes_played += len(audio_bytes)
                try:
                    play_proc.stdin.write(audio_bytes)
                    play_proc.stdin.flush()
                except Exception:
                    break
            elif etype == "audio.done":
                if bytes_played == 0:
                    log.error(f"grok_voice: xai tts returned zero audio bytes for greeting {text[:60]!r}")
                break
            elif etype == "error":
                log.error(f"grok_voice: xai tts error event: {event}")
                break
    except Exception:
        log.exception("grok_voice: xai tts streaming failed")
    finally:
        stop_mouth.set()
        mouth_thread.join(timeout=1.0)
        try:
            conn.close()
        except Exception:
            pass
        try:
            play_proc.stdin.close()
        except Exception:
            pass
        try:
            play_proc.wait(timeout=10.0)
        except Exception:
            play_proc.kill()
        if lcd:
            lcd.show_face(mouth_open=False)


class VoiceSession:
    def __init__(self, lcd=None, stop_event=None, conversation_history=None, greeting=True):
        self.lcd = lcd
        self.stop_event = stop_event
        self.conversation_history = conversation_history if conversation_history is not None else []
        self.greeting = greeting

        self.ws = None
        self.send_lock = threading.Lock()
        self.mic_proc = None
        self.play_proc = None

        self._running = threading.Event()
        self._speaking = threading.Event()
        # Monotonic timestamp until which mic audio is captured but NOT sent
        # to the server. Set right when she finishes a response, to give her
        # own trailing voice/echo (speaker -> air -> mic, no AEC here) time
        # to physically die out before we resume forwarding audio — without
        # this, that tail was tripping a false speech_started right as the
        # user starts their real reply. Only applies to normal turn-endings;
        # mid-response barge-in still works, since the mic is never gated
        # while she's actively speaking.
        self._mute_mic_until = 0.0
        self._active_response_id = None
        self._cancelled_response_ids = set()
        self._should_close = False
        self._user_turn_open = False
        self._last_activity = time.monotonic()
        # Loudest raw mic chunk seen since the last activity reset — lets the
        # idle-timeout log show whether the room was genuinely quiet or
        # whether there was real audio that just never crossed the VAD
        # threshold, instead of guessing at the next threshold/gain tweak.
        self._silence_window_max_rms = 0.0
        # Set right before any deliberate close (KEY2, goodbye, idle timeout)
        # so _on_close/run() can tell "we ended this on purpose" apart from
        # the connection just dropping out from under us (network blip,
        # server hiccup) — only the latter should trigger a reconnect.
        self._intentional_close = False
        self._opened_once = False

        self._mouth_thread = None
        self._mic_thread = None
        self._watchdog_thread = None

    # ── audio plumbing ──────────────────────────────────────────────────
    def _start_playback_proc(self):
        mute_speaker_mic()
        self.play_proc = subprocess.Popen([
            "paplay", "--raw",
            "--format=s16le", "--rate", str(SAMPLE_RATE), "--channels=1",
            "--latency-msec=100",
            f"--device={SPEAKER_DEVICE}",
        ], stdin=subprocess.PIPE)

    def _kill_playback_proc(self):
        if self.play_proc and self.play_proc.poll() is None:
            self.play_proc.kill()
            self.play_proc.wait()
        self.play_proc = None

    def _spawn_parec(self):
        cmd = [
            "parec",
            f"--rate={SAMPLE_RATE}",
            "--channels=1",
            "--format=s16le",
            "--latency-msec=50",
            f"--device={MIC_DEVICE}",
        ]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE)

    def _mic_loop(self):
        chunk_bytes = int(0.1 * SAMPLE_RATE) * 2  # 100ms of s16le mono
        restarts = 0
        max_restarts = 5

        while self._running.is_set():
            self.mic_proc = self._spawn_parec()
            died_quietly = False
            try:
                while self._running.is_set():
                    raw = self.mic_proc.stdout.read(chunk_bytes)
                    if not raw:
                        died_quietly = True
                        break
                    chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    chunk_rms = float(np.sqrt(np.mean(chunk ** 2)))
                    if chunk_rms > self._silence_window_max_rms:
                        self._silence_window_max_rms = chunk_rms
                    if time.monotonic() < self._mute_mic_until:
                        continue  # still draining her echo tail — read to keep the pipe moving, don't forward
                    payload = {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(raw).decode("ascii"),
                    }
                    try:
                        with self.send_lock:
                            self.ws.send(json.dumps(payload))
                    except Exception:
                        log.error("grok_voice: websocket send failed in mic loop — mic feed stopping")
                        return
            finally:
                if self.mic_proc and self.mic_proc.poll() is None:
                    self.mic_proc.terminate()
                    self.mic_proc.wait()

            if not self._running.is_set():
                return

            if died_quietly:
                restarts += 1
                if restarts > max_restarts:
                    log.error("grok_voice: parec kept dying — giving up on mic input for this session")
                    return
                log.error(f"grok_voice: parec died unexpectedly (mic hiccup?) — restarting ({restarts}/{max_restarts})")
                time.sleep(0.5)

    def _mouth_loop(self):
        while self._running.is_set():
            if self._speaking.is_set():
                if self.lcd:
                    self.lcd.show_face(mouth_open=True)
                time.sleep(0.14)
                if self.lcd:
                    self.lcd.show_face(mouth_open=False)
                time.sleep(0.09)
            else:
                if self.lcd:
                    self.lcd.show_face(mouth_open=False)
                time.sleep(0.1)

    def _watchdog_loop(self):
        while self._running.is_set():
            time.sleep(0.5)
            if self.stop_event and self.stop_event.is_set():
                log.info("grok_voice: stopped mid-conversation (KEY2).")
                self.stop_event.clear()
                self._close()
                return
            if not self._speaking.is_set() and time.monotonic() - self._last_activity > SILENCE_TIMEOUT_SECONDS:
                log.info(
                    f"grok_voice: no activity for a bit — going back to sleep. "
                    f"(loudest raw mic chunk seen during that window: rms={self._silence_window_max_rms:.4f} — "
                    f"compare against rms values logged for chunks that DID register as speech in past sessions; "
                    f"this is our local reading, not necessarily on the same scale as Grok's server-side VAD score)"
                )
                self._close()
                return

    # ── websocket lifecycle ─────────────────────────────────────────────
    def _send(self, obj: dict):
        with self.send_lock:
            self.ws.send(json.dumps(obj))

    def _mark_activity(self):
        self._last_activity = time.monotonic()
        self._silence_window_max_rms = 0.0

    def _on_open(self, ws):
        log.info("grok_voice: connected, sending session.update")
        self._send({
            "type": "session.update",
            "session": {
                "instructions": SYSTEM_PROMPT,
                "voice": VOICE,
                "turn_detection": {
                    "type": "server_vad",
                    # 0.35 (fighting suspected echo) and 0.10 (catching quiet
                    # speech) were both tried and both made real sessions
                    # worse — 0.10 in particular meant background noise kept
                    # tripping speech_started mid-response. Back to the
                    # original 0.15, which tested clean over a full real
                    # conversation with no missed turns.
                    "threshold": 0.15,
                    "silence_duration_ms": 600,
                },
                "audio": {
                    "input": {"transcription": {"model": "grok-transcribe"}},
                },
                "tools": TOOLS,
                "tool_choice": "auto",
            },
        })

        if not self._opened_once:
            # Replay recent history so Halley has context from before this
            # wake — but drop a trailing goodbye exchange first. Otherwise
            # the seeded context ends on her own farewell line and a fresh
            # greeting tends to continue that sign-off ("sweet dreams...")
            # instead of starting clean.
            seed_messages = self.conversation_history[-HISTORY_SEED_LIMIT:]
            if (len(seed_messages) >= 2
                    and seed_messages[-1].get("role") == "assistant"
                    and seed_messages[-2].get("role") == "user"
                    and _is_goodbye(seed_messages[-2].get("content", ""))):
                seed_messages = seed_messages[:-2]

            for msg in seed_messages:
                role = msg.get("role")
                content = msg.get("content")
                if role not in ("user", "assistant") or not content:
                    continue
                self._send({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": role,
                        "content": [{"type": "input_text" if role == "user" else "text", "text": content}],
                    },
                })

            # Fixed canned greeting (blocking) — see WAKE_GREETINGS comment
            # above for why this isn't left to the model to generate. Mic
            # doesn't start until this finishes so it can't pick up the
            # greeting's own speaker leakage and misread it as a barge-in.
            greeting_line = random.choice(WAKE_GREETINGS) if self.greeting else WAKE_SHORT_ACK
            _speak_greeting(greeting_line, lcd=self.lcd)
            time.sleep(0.5)  # let speaker echo die out before the mic starts
            self._opened_once = True
        else:
            log.info("grok_voice: reconnected after unexpected drop — resuming without re-greeting")

        self._start_playback_proc()
        self._running.set()
        self._mic_thread = threading.Thread(target=self._mic_loop, daemon=True)
        self._mic_thread.start()
        self._mouth_thread = threading.Thread(target=self._mouth_loop, daemon=True)
        self._mouth_thread.start()
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()

    def _handle_function_call(self, event: dict):
        name      = event.get("name")
        call_id   = event.get("call_id")
        raw_args  = event.get("arguments") or "{}"
        try:
            arguments = json.loads(raw_args)
        except json.JSONDecodeError:
            arguments = {}

        def run():
            log.info(f"grok_voice: function call {name}({arguments})")
            result = _execute_tool(name, arguments)
            self._send({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(result),
                },
            })
            self._send({"type": "response.create"})

        threading.Thread(target=run, daemon=True).start()

    def _on_message(self, ws, message):
        try:
            event = json.loads(message)
        except json.JSONDecodeError:
            return
        etype = event.get("type")

        if etype == "error":
            log.error(f"grok_voice: server error event: {event}")
            return

        if etype == "input_audio_buffer.speech_started":
            log.info("grok_voice: speech_started (mic heard you)")
            self._mark_activity()
            if self._speaking.is_set():
                # Barge-in — server auto-cancels the in-progress response,
                # so drop our local playback of it immediately.
                log.info("grok_voice: user barged in — stopping playback")
                if self._active_response_id:
                    self._cancelled_response_ids.add(self._active_response_id)
                self._speaking.clear()
                self._kill_playback_proc()
                self._start_playback_proc()
            return

        if etype == "input_audio_buffer.speech_stopped":
            log.info("grok_voice: speech_stopped")
            self._mark_activity()
            return

        if etype == "response.created":
            self._active_response_id = event.get("response", {}).get("id")
            self._user_turn_open = False
            return

        if etype == "response.output_audio.delta":
            resp_id = event.get("response_id")
            if resp_id in self._cancelled_response_ids:
                return
            self._speaking.set()
            audio_bytes = base64.b64decode(event.get("delta", ""))
            try:
                self.play_proc.stdin.write(audio_bytes)
                self.play_proc.stdin.flush()
            except Exception:
                pass
            return

        if etype == "response.output_audio.done":
            self._speaking.clear()
            self._mute_mic_until = time.monotonic() + POST_RESPONSE_MUTE_SECONDS
            self._mark_activity()
            return

        if etype == "conversation.item.input_audio_transcription.completed":
            text = event.get("transcript", "")
            log.info(f"You said: {text!r}")
            # This event fires repeatedly with a growing/corrected transcript
            # for what's still the same user turn — overwrite in place instead
            # of appending a new history entry each time.
            if self._user_turn_open and self.conversation_history and self.conversation_history[-1]["role"] == "user":
                self.conversation_history[-1]["content"] = text
            else:
                self.conversation_history.append({"role": "user", "content": text})
                self._user_turn_open = True
            self.conversation_history[:] = self.conversation_history[-MAX_CONVERSATION_TURNS:]
            if _is_goodbye(text):
                self._should_close = True
            return

        if etype == "response.output_audio_transcript.done":
            text = event.get("transcript", "")
            log.info(f"Hali: {text}")
            if self.lcd:
                self.lcd.log_response(text)
            self.conversation_history.append({"role": "assistant", "content": text})
            self.conversation_history[:] = self.conversation_history[-MAX_CONVERSATION_TURNS:]
            return

        if etype == "response.function_call_arguments.done":
            self._handle_function_call(event)
            return

        if etype == "response.done":
            from memory import save_history
            save_history(self.conversation_history)
            self._mark_activity()
            if self._should_close:
                self._graceful_close()
            return

    def _on_error(self, ws, error):
        log.error(f"grok_voice: websocket error: {error}")

    def _on_close(self, ws, status_code, msg):
        log.info(f"grok_voice: websocket closed ({status_code}) {msg}")
        self._running.clear()

    def _close(self):
        if not self._running.is_set():
            return
        self._intentional_close = True
        self._running.clear()
        try:
            self.ws.close()
        except Exception:
            pass

    def _graceful_close(self):
        """Let any farewell audio already handed to paplay actually finish
        playing out loud before tearing the session down. response.done only
        means the model finished *generating* audio — paplay/ALSA can still
        be a second or two behind on actually emitting it."""
        def worker():
            proc = self.play_proc
            if proc:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=15.0)
                except Exception:
                    pass
            self._close()
        threading.Thread(target=worker, daemon=True).start()

    def run(self) -> list[dict]:
        if not XAI_API_KEY:
            log.error("grok_voice: XAI_API_KEY not set")
            return self.conversation_history

        max_reconnects = 3
        attempt = 0
        while True:
            self._intentional_close = False
            label = f" (reconnect {attempt}/{max_reconnects})" if attempt else ""
            log.info(f"grok_voice: opening realtime session{label}")
            self.ws = websocket.WebSocketApp(
                WS_URL,
                header=[f"Authorization: Bearer {XAI_API_KEY}"],
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
            )
            try:
                self.ws.run_forever()
            finally:
                self._running.clear()
                self._kill_playback_proc()
                if self.mic_proc and self.mic_proc.poll() is None:
                    self.mic_proc.terminate()

            # A close we asked for (goodbye, KEY2, idle timeout) ends the
            # conversation as normal. An unasked-for close — the connection
            # just dropping (network blip, server hiccup) — gets a few
            # reconnect attempts instead of silently ending the conversation,
            # since nothing in the log distinguishes that from the user just
            # being ignored.
            if self._intentional_close or self._should_close:
                break
            attempt += 1
            if attempt > max_reconnects:
                log.error("grok_voice: giving up after repeated unexpected disconnects")
                break
            log.warning(f"grok_voice: unexpected disconnect — reconnecting ({attempt}/{max_reconnects})")
            time.sleep(1.0)

        if self.lcd:
            self.lcd.show_face(mouth_open=False)

        return self.conversation_history


def run_conversation(lcd=None, say_full_greeting: bool = True, stop_event=None,
                      conversation_history=None, noise_floor=None) -> list[dict]:
    """Drop-in replacement for main.conversation_loop, backed by Grok Voice."""
    if stop_event:
        stop_event.clear()
    session = VoiceSession(
        lcd=lcd,
        stop_event=stop_event,
        conversation_history=conversation_history,
        greeting=say_full_greeting,
    )
    return session.run()
