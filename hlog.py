import logging
from logging.handlers import RotatingFileHandler

LOG_FILE = "/home/pi/chatpi/hali.log"

log = logging.getLogger("hali")
log.setLevel(logging.DEBUG)

_formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")

# Persistent, rotating, append-only — survives service restarts and reboots.
_file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=5)
_file_handler.setLevel(logging.INFO)
_file_handler.setFormatter(_formatter)
log.addHandler(_file_handler)

# Live view when SSH'd in / tailing the journal. DEBUG here catches the
# high-frequency wake-word frames that are intentionally kept out of the file.
_console_handler = logging.StreamHandler()
_console_handler.setLevel(logging.DEBUG)
_console_handler.setFormatter(_formatter)
log.addHandler(_console_handler)
