import subprocess
import time
from openai import OpenAI
import os
from dotenv import load_dotenv

from hlog import log

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=30.0)

AUDIO_DEVICE = "alsa_output.platform-fe00b840.mailbox.stereo-fallback"

def speak_audio(text, lcd=None):
    log.info(f"speak_audio: device={AUDIO_DEVICE!r} text={text[:80]!r}")
    speech = client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice="marin",
        input=text
    )

    output = "response.wav"
    with open(output, "wb") as f:
        f.write(speech.read())

    # PipeWire/PulseAudio playback — 3.5mm headphone jack
    proc     = subprocess.Popen(["paplay", f"--device={AUDIO_DEVICE}", output])
    deadline = time.time() + 60.0  # never hang more than 60s

    if lcd:
        while proc.poll() is None and time.time() < deadline:
            lcd.show_face(mouth_open=True)
            time.sleep(0.14)
            lcd.show_face(mouth_open=False)
            time.sleep(0.09)
        if proc.poll() is None:
            proc.kill()
        lcd.show_face(mouth_open=False)
    else:
        try:
            proc.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    if proc.returncode not in (0, None):
        log.error(f"paplay exited with code {proc.returncode} on device={AUDIO_DEVICE!r} — audio likely did NOT play")
