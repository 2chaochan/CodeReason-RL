"""Chat Completions-compatible HTTP client, with bounded retries and no redirects.

Protocol reference: https://developers.openai.com/api/reference/resources/chat
No API request is made until the CLI is run without --dry-run/--check.
"""
import json
import io
import os
import shutil
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener, ProxyHandler
from urllib.parse import urlsplit


class APIError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, config):
        config.validate_api()
        self.config = config
        self.opener = build_opener(NoRedirect()) if config.use_system_proxy else build_opener(ProxyHandler({}), NoRedirect())

    def curl_response(self,payload,headers):
        """Native Windows TLS transport; credentials travel over stdin, never argv/files.

        Python's TLS connection can be terminated on long POST requests by this
        Windows network environment, while native curl succeeds on the same request.
        No redirects, shell expansion, verbose headers, or disabled TLS validation.
        """
        def quote(value):
            return '"'+value.replace('\\','\\\\').replace('"','\\"').replace('\n','\\n').replace('\r','\\r')+'"'
        config=['url = '+quote(self.config.endpoint),'request = "POST"','noproxy = "*"',
                'max-time = '+str(self.config.timeout),'connect-timeout = 15','max-filesize = 1048576',
                'silent','show-error','write-out = "\\n__CODEREASON_HTTP__%{http_code}"',
                'data = '+quote(json.dumps(payload))]
        config.extend('header = '+quote(k+': '+v) for k,v in headers.items())
        process=subprocess.run(['curl.exe','--http1.1','--config','-'],input='\n'.join(config),
                               text=True,encoding='utf-8',capture_output=True,
                               timeout=self.config.timeout+10,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if process.returncode:
            if process.returncode==28:raise TimeoutError('Native HTTPS transport timed out')
            raise ConnectionError('Native HTTPS transport error '+str(process.returncode))
        body,marker,status=process.stdout.rpartition('\n__CODEREASON_HTTP__')
        if not marker or not status.isdigit():raise APIError('Native HTTPS status missing')
        if int(status)!=200:raise HTTPError(self.config.endpoint,int(status),'API request failed',None,None)
        raw=body.encode('utf-8')
        if len(raw)>1024*1024:raise APIError('API response exceeded 1 MiB')
        if body.lstrip().startswith('data:'):
            raw=json.dumps(self.read_stream(io.BytesIO(raw))).encode('utf-8')
        return raw

    def requests_response(self,payload,headers):
        """Optional pooled HTTPS transport on Windows; never follows redirects."""
        import requests
        try:
            with requests.Session() as session:
                session.trust_env=self.config.use_system_proxy
                request_headers={k:v for k,v in headers.items() if k.lower() in ('authorization','content-type')}
                # This Windows route resets long Content-Length POSTs; identical
                # JSON sent with HTTP chunked framing succeeds. Never log bytes.
                raw_payload=json.dumps(payload).encode('utf-8')
                chunks=(raw_payload[i:i+512] for i in range(0,len(raw_payload),512))
                with session.post(self.config.endpoint,data=chunks,headers=request_headers,timeout=self.config.timeout,allow_redirects=False,stream=True) as response:
                    if response.status_code!=200:raise HTTPError(self.config.endpoint,response.status_code,'API request failed',None,None)
                    if 'text/event-stream' in response.headers.get('Content-Type',''):
                        return json.dumps(self.read_stream(response.iter_lines())).encode('utf-8')
                    chunks=[];size=0
                    for chunk in response.iter_content(8192):
                        size+=len(chunk)
                        if size>1024*1024:raise APIError('API response exceeded 1 MiB')
                        chunks.append(chunk)
                    return b''.join(chunks)
        except requests.exceptions.Timeout:raise TimeoutError('Pooled HTTPS transport timed out') from None
        except requests.exceptions.RequestException:raise ConnectionError('Pooled HTTPS transport failed') from None

    def read_stream(self, response):
        parts, usage, size, finished = [], {}, 0, False
        for raw in response:
            size += len(raw)
            if size > 1024 * 1024:
                raise APIError('API stream exceeded 1 MiB')
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                finished = True
                break
            try:
                event = json.loads(payload)
                usage = event.get('usage') or usage
                for choice in event.get('choices', []):
                    if choice.get('finish_reason') not in (None, 'stop'):
                        raise APIError('API generation did not finish normally')
                    if choice.get('finish_reason') == 'stop':
                        finished = True
                    content = choice.get('delta', {}).get('content')
                    if isinstance(content, str):
                        parts.append(content)
            except (ValueError, TypeError, AttributeError):
                raise APIError('Malformed API stream') from None
        if not finished or not parts:
            raise APIError('Incomplete API stream')
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': ''.join(parts)}}], 'usage': usage}

    def complete(self, messages):
        c = self.config
        payload = {'model': c.model, 'messages': messages, c.token_parameter: c.max_output_tokens, 'stream': c.stream}
        if c.temperature is not None:
            payload['temperature'] = c.temperature
        if c.thinking:
            payload['thinking'] = {'type': c.thinking}
        if c.json_mode:
            payload['response_format'] = {'type': 'json_object'}
        headers = {'Content-Type': 'application/json', 'User-Agent':'CodeReason-RL-Judge/1.0', 'Accept':'*/*', 'Connection':'keep-alive'}
        if c.api_key:
            headers['Authorization'] = 'Bearer ' + c.api_key
        for attempt in range(c.retries + 1):
            try:
                if os.name=='nt' and not c.use_system_proxy and urlsplit(c.endpoint).hostname not in ('localhost','127.0.0.1','::1') and shutil.which('curl.exe'):
                    try:
                        import requests
                    except ImportError:raw=self.curl_response(payload,headers)
                    else:raw=self.requests_response(payload,headers)
                else:
                    request = Request(c.endpoint, json.dumps(payload).encode(), headers=headers, method='POST')
                    with self.opener.open(request, timeout=c.timeout) as response:
                        if 'text/event-stream' in response.headers.get('Content-Type', ''):
                            raw = json.dumps(self.read_stream(response)).encode('utf-8')
                        else:
                            raw = response.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise APIError('API response exceeded 1 MiB')
                try:
                    data = json.loads(raw)
                    choice = data['choices'][0]
                    if choice.get('finish_reason') not in ('stop', None):
                        raise APIError('API generation did not finish normally')
                    content = choice['message']['content']
                    if not isinstance(content, str) or not content.strip():
                        raise APIError('API returned no textual JSON content')
                except (ValueError, KeyError, IndexError, TypeError, RecursionError):
                    raise APIError('API response does not match Chat Completions format') from None
                usage = data.get('usage', {})
                usage = {k: v for k, v in usage.items() if k in ('prompt_tokens', 'completion_tokens', 'total_tokens') and isinstance(v, int)} if isinstance(usage, dict) else {}
                return content, usage
            except HTTPError as error:
                code = error.code
                error.close()
                if code not in (408, 429, 500, 502, 503, 504) or attempt == c.retries:
                    # Do not echo headers/body: providers can include credentials.
                    raise APIError(f'API HTTP {code}') from None
            except (URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as error:
                if attempt == c.retries:
                    reason_type = type(error.reason).__name__ if isinstance(error, URLError) else type(error).__name__
                    raise APIError('API connection failed or timed out (' + reason_type + ')') from None
            time.sleep(min(2 ** attempt, 8))
        raise APIError('API request failed')
