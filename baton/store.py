import hashlib
import os
import secrets
import tempfile
from pathlib import Path

import rfc8785

HOME = Path(os.environ.get("BATON_HOME", Path.home() / ".local/share/baton")).resolve()
BLOBS = HOME / "objects"
SCRATCH = HOME / "scratch"
LIMIT = int(os.getenv("BATON_UPLOAD_BYTES", 2 * 1024**3))


class Problem(Exception):
    def __init__(self, message, code="invalid_range", status=422):
        self.message, self.code, self.status = message, code, status
        super().__init__(message)


def require(ok, message, code="invalid_range", status=422):
    if not ok:
        raise Problem(message, code, status)


def uid():
    return secrets.token_hex(16)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(rfc8785.dumps({"schema_version": "1.0", "data": value}))


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    for directory in (HOME, BLOBS, SCRATCH):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)


def path_for(key):
    require(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "Invalid object hash")
    return BLOBS / key[:2] / key


def verified(key):
    path = path_for(key)
    require(
        path.is_file() and checksum(path) == key,
        "Object missing or corrupt. Restore from backup.",
        "artifact_missing",
        409,
    )
    return path


def publish(file, expected=None):
    file.flush()
    os.fsync(file.fileno())
    key = checksum(Path(file.name))
    require(expected is None or key == expected, "Checksum mismatch", "output_invalid")
    dest = path_for(key)
    dest.parent.mkdir(mode=0o700, exist_ok=True)
    os.fchmod(file.fileno(), 0o400)
    try:
        os.link(file.name, dest)
    except FileExistsError:
        verified(key)
    else:
        fd = os.open(dest.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return key


def put(data):
    with tempfile.NamedTemporaryFile(dir=SCRATCH) as f:
        f.write(data)
        return publish(f)


def keep(path):
    with path.open("rb") as f:
        return publish(f)
