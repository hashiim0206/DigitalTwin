"""Start the Streamlit dashboard on port 8501, or the next free port, and open the browser.

Usage: python src/launch_dashboard.py
"""
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path


def free_port(start=8501, end=8600):
    for port in range(start, end):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1', port)) != 0:
                return port
    raise RuntimeError(f'No free port between {start} and {end}')


def main():
    port = free_port()
    url = f'http://localhost:{port}'
    print(f'Dashboard: {url}   (close this window or press Ctrl+C to stop it)')
    threading.Thread(target=lambda: (time.sleep(3), webbrowser.open(url)), daemon=True).start()
    app = Path(__file__).resolve().parent / 'app.py'
    return subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(app),
                            '--server.port', str(port)])


if __name__ == '__main__':
    sys.exit(main())
