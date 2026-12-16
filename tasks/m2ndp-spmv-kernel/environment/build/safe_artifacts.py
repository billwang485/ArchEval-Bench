"""Display public artifact metadata without URL queries, fragments or credentials."""
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

URL = re.compile(r'''https?://[^\s"'<>]+''')

def public_url(value):
    parts = urlsplit(value)
    if parts.username is not None or parts.password is not None:
        raise ValueError('Credential-bearing URL suppressed; security review required')
    return urlunsplit((parts.scheme, parts.netloc, parts.path, '', ''))

def redact_text(value):
    return URL.sub(lambda match: public_url(match.group()), value)

def redact_metadata(value):
    if isinstance(value, dict):
        return {key: ('[redacted]' if key.lower() in {'access_token','authorization','password','secret','signature','sig','jwt'} else redact_metadata(item)) for key,item in value.items()}
    if isinstance(value, list):
        return [redact_metadata(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value

def redact_log_line(value):
    try:
        parsed = json.loads(value)
    except ValueError:
        return redact_text(value)
    return json.dumps(redact_metadata(parsed), ensure_ascii=False)

def main():
    import workflow as w
    if len(sys.argv) != 2:
        raise ValueError('Supply one project JSON receipt path')
    path=Path(sys.argv[1]).resolve()
    if not any(path.is_relative_to(w.ROOT/p) for p in ['jobs','state']):
        raise ValueError('Only own ordinary jobs/state JSON receipts may be displayed')
    if path.suffix != '.json' or path.stat().st_size > 5*1024*1024:
        raise ValueError('Expected a bounded JSON receipt')
    print(w.safe_text(json.dumps(redact_metadata(json.loads(path.read_text())),indent=2)))

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as exc:
        print(type(exc).__name__+': safe artifact display refused',file=sys.stderr)
        raise SystemExit(1)
