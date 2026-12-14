"""Persistent AGY workers. The runner semaphore bounds concurrent leases."""
import atexit
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time


class Worker:
    def __init__(self, command, root):
        self.events = queue.Queue()
        self.sessions = set()
        self.seq = 0
        self.workspace = tempfile.TemporaryDirectory(dir=root)
        try:
            self.cwd = str(Path(self.workspace.name).resolve())
            if os.name != 'nt' and command[0].lower().endswith('.exe'):
                self.cwd = subprocess.check_output(
                    ['wslpath', '-w', self.cwd], text=True, timeout=5).strip()
            self.proc = subprocess.Popen(command, cwd=self.workspace.name,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        except BaseException:
            self.workspace.cleanup()
            raise
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        # Close the subprocess before TemporaryDirectory finalizers run on Windows.
        atexit.register(self.close)

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.events.put(json.loads(line))
        except ValueError:
            self.events.put({'error': 'Invalid ACP stream'})
        finally:
            self.events.put(None)

    def close(self):
        atexit.unregister(self.close)
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(timeout=1)
        self.proc.stdout.close()
        self.workspace.cleanup()

    def _rpc(self, deadline, method, **params):
        self.seq += 1
        msg = dict(jsonrpc='2.0', id=self.seq, method=method, params=params)
        self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + '\n').encode())
        self.proc.stdin.flush()
        chunks = []
        while True:
            try:
                event = self.events.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f'ACP timeout in {method}') from None
            if event is None:
                raise RuntimeError(f'ACP EOF in {method}')
            if 'method' in event:
                if 'id' in event:
                    raise RuntimeError('ACP client requests disabled')
                info = event.get('params', {})
                if event['method'] != 'session/update' or info.get('sessionId') != params.get('sessionId'):
                    continue
                update = info['update']
                kind = update['sessionUpdate']
                if kind in ('tool_call', 'tool_call_update'):
                    raise RuntimeError('ACP tool calls disabled')
                if kind == 'agent_message_chunk' and method == 'session/prompt':
                    chunks.append(update['content'].get('text', ''))
                continue
            if 'error' in event:
                raise RuntimeError(f"ACP {method}: {str(event['error'])[:500]}")
            if event.get('id') != self.seq:
                raise RuntimeError('ACP response ID mismatch')
            return event['result'], ''.join(chunks)

    def ask(self, model, prompt, deadline):
        if not self.seq:
            self._rpc(deadline, 'initialize', protocolVersion=1, clientCapabilities={})
        session, _ = self._rpc(deadline, 'session/new', cwd=self.cwd, mcpServers=[])
        sid = session['sessionId']
        if not sid or sid in self.sessions:
            raise RuntimeError('ACP session reused')
        self.sessions.add(sid)
        self._rpc(deadline, 'session/set_model', sessionId=sid, modelId=model)
        result, text = self._rpc(deadline, 'session/prompt', sessionId=sid,
                                 prompt=[dict(type='text', text=prompt)])
        if result.get('stopReason') != 'end_turn':
            raise RuntimeError(f"ACP stopped: {result.get('stopReason')}")
        text = text.strip()
        if not text or text.startswith('⚠'):
            raise RuntimeError(f'ACP generation failed: {text[:500]}')
        return text


class Pool:
    def __init__(self):
        self.idle = queue.LifoQueue()

    def ask(self, command, root, model, prompt, timeout):
        deadline = time.monotonic() + timeout
        try:
            worker = self.idle.get_nowait()
        except queue.Empty:
            worker = Worker(command, root)
        try:
            text = worker.ask(model, prompt, deadline)
        except BaseException:
            worker.close()
            raise
        # Bound retained session state even on servers without session/close.
        if len(worker.sessions) >= 64:
            worker.close()
        else:
            self.idle.put(worker)
        return text

    def close(self):
        while True:
            try:
                worker = self.idle.get_nowait()
            except queue.Empty:
                return
            worker.close()


pool = Pool()
