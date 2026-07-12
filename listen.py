import subprocess
import numpy as np
import wave
import io

from hlog import log

DEFAULT_NOISE_FLOOR      = 0.01   # used when no ambient estimate is available yet (e.g. manual wake)
SPEECH_MULTIPLIER        = 3.5
MAX_SPEECH_THRESHOLD     = 0.08   # ceiling — a loud idle room (TV, kids) shouldn't push the
                                   # threshold above what normal speech can actually reach
TRAILING_SILENCE_SECONDS = 1.3


def record_audio(filename="input.wav",
                 samplerate=16000,
                 max_duration=15.0,
                 noise_floor=None):
    """
    Record audio from the PulseAudio mic and return (filename, rms_level).

    noise_floor: ambient RMS measured while Hali was idle (the wake-word
                 listener's rolling average, snapshotted when it woke).
                 Sets the speech/silence threshold for this turn. Falls back
                 to DEFAULT_NOISE_FLOOR if not available.

    Recording ends early once ~TRAILING_SILENCE_SECONDS of quiet follows
    detected speech. max_duration is a hard cap regardless — if silence never
    gets detected (noisy room, bad estimate), recording still stops on time.
    """
    chunk_duration = 0.1
    chunk_samples  = int(chunk_duration * samplerate)
    chunk_bytes    = chunk_samples * 2  # s16le = 2 bytes per sample

    floor            = noise_floor if noise_floor is not None else DEFAULT_NOISE_FLOOR
    speech_threshold = min(max(floor * SPEECH_MULTIPLIER, 0.005), MAX_SPEECH_THRESHOLD)
    silence_needed   = int(TRAILING_SILENCE_SECONDS / chunk_duration)
    total_chunks     = int(max_duration / chunk_duration)

    log.info(f"Listening (max {max_duration:.1f}s, noise_floor={floor:.4f}, speech_threshold={speech_threshold:.4f})...")

    cmd = [
        "parec",
        "--rate=16000",
        "--channels=1",
        "--format=s16le",
        "--latency-msec=50",
        "--device=alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)

    try:
        frames         = []
        speech_started = False
        silence_count  = 0

        for _ in range(total_chunks):
            raw = proc.stdout.read(chunk_bytes)
            if len(raw) < chunk_bytes:
                break
            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            frames.append(chunk)

            chunk_rms = float(np.sqrt(np.mean(chunk ** 2)))
            if chunk_rms > speech_threshold:
                speech_started = True
                silence_count  = 0
            elif speech_started:
                silence_count += 1
                if silence_count >= silence_needed:
                    break

    finally:
        proc.terminate()
        proc.wait()

    audio = np.concatenate(frames) if frames else np.zeros(chunk_samples, dtype=np.float32)
    rms   = float(np.sqrt(np.mean(audio ** 2)))

    with wave.open(filename, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes((audio * 32767).astype(np.int16).tobytes())

    return filename, rms
