"""Anonymous HTTPS downloads with bounded reads and safe receipt/error defaults."""
import hashlib
from pathlib import Path
from urllib.parse import urlsplit
import urllib.request
from safe_artifacts import public_url, redact_log_line, redact_text

class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != 'https':
            raise ValueError('Non-HTTPS redirect refused')
        public_url(newurl)  # Reject URL userinfo; do not silently accept credentials.
        return super().redirect_request(req, fp, code, msg, headers, newurl)

class PublicResponse:
    def __init__(self,response): self._response=response
    @property
    def url(self): return public_url(self._response.url)
    def geturl(self): return self.url
    def __getattr__(self,name): return getattr(self._response,name)
    def __enter__(self): return self
    def __exit__(self,*args): return self._response.__exit__(*args)
    def read(self,*args):
        try: return self._response.read(*args)
        except Exception as exc:
            raise RuntimeError(type(exc).__name__+': '+redact_text(str(exc))) from None

def open_public(request, timeout=30):
    if isinstance(request,str):
        request=urllib.request.Request(request,headers={'User-Agent':'ndp_device-private-feasibility'})
    if urlsplit(request.full_url).scheme!='https':
        raise ValueError('Only public HTTPS downloads are permitted')
    public_url(request.full_url)
    if request.data is not None or request.get_method()!='GET' or any(key.lower() not in {'user-agent','accept','accept-encoding','range'} for key,value in request.header_items()):
        raise ValueError('Public downloader accepts anonymous GET requests only')
    try:
        return PublicResponse(urllib.request.build_opener(HTTPSOnly()).open(request,timeout=timeout))
    except Exception as exc:
        raise RuntimeError(type(exc).__name__+': '+redact_text(str(exc))) from None

def download(url,destination,max_bytes,expected_sha256=None,timeout=30):
    """For future matrix/corpus payloads: no final query ever enters the receipt."""
    destination=Path(destination)
    if max_bytes<=0 or destination.exists():
        raise ValueError('Positive size bound and a new destination are required')
    partial=destination.with_suffix(destination.suffix+'.partial')
    if partial.exists(): raise ValueError('Prior partial download exists; preserve/review it')
    digest=hashlib.sha256(); total=0
    try:
        with open_public(url,timeout) as response, partial.open('xb') as out:
            if response.status!=200: raise ValueError('Unexpected download status')
            final=public_url(response.url)
            if int(response.headers.get('Content-Length','0'))>max_bytes:
                raise ValueError('Download exceeds byte budget')
            while True:
                block=response.read(min(1024*1024,max_bytes-total+1))
                if not block: break
                total+=len(block)
                if total>max_bytes: raise ValueError('Download exceeds byte budget')
                out.write(block); digest.update(block)
        checksum=digest.hexdigest()
        if expected_sha256 is not None and checksum!=expected_sha256:
            raise ValueError('Download checksum mismatch')
        partial.replace(destination)
        return {'url':public_url(url),'final_url':final,'status':200,'bytes':total,'sha256':checksum}
    except Exception as exc:
        # Preserve partial bytes for review; never echo redirect-query values.
        raise RuntimeError(type(exc).__name__+': '+redact_text(str(exc))) from None

def sanitize_completed_log(path):
    """Call after the subprocess closes its log, before final receipt hashing."""
    path=Path(path)
    if path.stat().st_size>16*1024*1024:
        raise ValueError('Completed download log exceeds review budget')
    cleaned='\n'.join(redact_log_line(line) for line in path.read_text(errors='replace').splitlines())+'\n'
    temporary=path.with_suffix(path.suffix+'.sanitized')
    temporary.write_text(cleaned)
    temporary.chmod(0o600)
    temporary.replace(path)
