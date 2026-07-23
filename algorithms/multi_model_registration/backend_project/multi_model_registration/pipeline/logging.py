import os
import sys


class SuppressPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._devnull = open(os.devnull, "w")
        sys.stdout = self._devnull

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self._original_stdout
        self._devnull.close()


class HiddenPrints:
    def __enter__(self):
        def get_fd(stream, default_stream):
            try:
                return stream.fileno()
            except AttributeError:
                if hasattr(stream, "terminal"):
                    try:
                        return stream.terminal.fileno()
                    except AttributeError:
                        pass
                try:
                    return default_stream.fileno()
                except AttributeError:
                    return None

        self.stdout_fd = get_fd(sys.stdout, sys.__stdout__)
        self.stderr_fd = get_fd(sys.stderr, sys.__stderr__)

        def safe_flush(stream):
            if hasattr(stream, "flush"):
                try:
                    stream.flush()
                except Exception:
                    pass

        safe_flush(sys.stdout)
        safe_flush(sys.stderr)

        self._original_stdout_fd = None
        self._original_stderr_fd = None
        self._devnull = None

        if self.stdout_fd is not None and self.stderr_fd is not None:
            try:
                self._original_stdout_fd = os.dup(self.stdout_fd)
                self._original_stderr_fd = os.dup(self.stderr_fd)
                self._devnull = os.open(os.devnull, os.O_WRONLY)

                os.dup2(self._devnull, self.stdout_fd)
                os.dup2(self._devnull, self.stderr_fd)
            except OSError:
                pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        def safe_flush(stream):
            if hasattr(stream, "flush"):
                try:
                    stream.flush()
                except Exception:
                    pass

        safe_flush(sys.stdout)
        safe_flush(sys.stderr)

        if self._original_stdout_fd is not None and self.stdout_fd is not None:
            try:
                os.dup2(self._original_stdout_fd, self.stdout_fd)
                os.close(self._original_stdout_fd)
            except OSError:
                pass

        if self._original_stderr_fd is not None and self.stderr_fd is not None:
            try:
                os.dup2(self._original_stderr_fd, self.stderr_fd)
                os.close(self._original_stderr_fd)
            except OSError:
                pass

        if self._devnull is not None:
            try:
                os.close(self._devnull)
            except OSError:
                pass


class DualLogger:
    def __init__(self, filename, stream):
        self.terminal = stream
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        if hasattr(self.terminal, "isatty"):
            return self.terminal.isatty()
        return False

    def __getattr__(self, attr):
        return getattr(self.terminal, attr)
