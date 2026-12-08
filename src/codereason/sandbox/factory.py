"""Production evaluation defaults; legacy Docker is explicit, never a fallback."""
import os

def engine(value=None):
    value=value or os.environ.get('CODEREASON_SANDBOX_BACKEND','sandboxfusion')
    if value not in ('sandboxfusion','docker'):raise ValueError('Unknown execution backend')
    return value

def function_sandbox(limits=None,backend=None,url=None):
    if engine(backend)=='docker':
        from .client import DockerSandbox
        return DockerSandbox(limits)
    from .fusion import FusionSandbox
    return FusionSandbox(limits,url)

def stdio_sandbox(backend=None,url=None):
    if engine(backend)=='docker':
        from .stdio import DockerStdioSandbox
        return DockerStdioSandbox()
    from .fusion import FusionStdioSandbox
    return FusionStdioSandbox(url=url)
