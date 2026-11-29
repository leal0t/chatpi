"""Shared speaker settings for speak.py and grok_voice.py."""
import subprocess

from hlog import log

# USB "PC Mode" speaker. It only shows up in PulseAudio once it's switched on.
SPEAKER_DEVICE = "alsa_output.usb-Generic_USB2.0_Device_20170726905969-01.analog-stereo"

# The speaker has a built-in mic. While that mic is live, the speaker's own
# processing adds a crunchy, digital tail after every word. Hali uses the
# C-Media mic instead, so we keep the speaker's mic muted.
SPEAKER_CARD_NAME = "USB2.0 Device"


def _speaker_card_index():
    try:
        with open("/proc/asound/cards") as f:
            for line in f:
                if SPEAKER_CARD_NAME in line and "[" in line:
                    return line.split("[")[0].strip()
    except OSError:
        pass
    return None


def mute_speaker_mic():
    """Mute the speaker's built-in mic. Cheap and safe to call before every
    playback, which also covers the speaker being switched on after Hali starts."""
    card = _speaker_card_index()
    if card is None:
        log.warning("mute_speaker_mic: USB speaker not found — is it switched on?")
        return
    for ctl, val in (("Mic Capture Switch", "off"), ("Mic Capture Volume", "0")):
        subprocess.run(["amixer", "-q", "-c", card, "cset", f"name={ctl}", val],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
