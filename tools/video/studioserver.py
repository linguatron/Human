#!/usr/bin/env python3
"""Gives the YouTube packages (out/youtube/…) to the YouTube Studio tab of the built-in browser.

  python3 tools/video/studioserver.py [en|ru] [--port 5830]

The browser cannot pick files from the disk, so studio.js fetches them from here. The server listens on the loopback
interface only and serves only the package files of one language, only to https://studio.youtube.com.
"""
import argparse, http.server, os, re, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGIN = 'https://studio.youtube.com'
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('lang', nargs='?', default='en')
ap.add_argument('--port', type=int, default=5830)
A = ap.parse_args()
ROOT = os.path.join(HERE, '..', '..', 'out', 'youtube', *([] if A.lang == 'ru' else [A.lang]))
FILE = re.compile(r'^/(0[1-9]_[a-z_]+)/(title\.txt|description\.txt|tags\.txt|thumbnail\.jpg|\1\.mp4|\1\.[a-z]{2}\.srt)$')


class H(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        p = urllib.parse.urlsplit(path).path
        return os.path.join(ROOT, p[1:]) if FILE.match(p) else os.path.join(ROOT, 'no such file')

    def send_head(self):
        if self.headers.get('Host', '').split(':')[0] not in ('127.0.0.1', 'localhost') or self.headers.get('Origin') not in (None, ORIGIN):
            self.send_error(403)
            return None
        return super().send_head()

    def end_headers(self):
        if self.headers.get('Origin') == ORIGIN:
            self.send_header('Access-Control-Allow-Origin', ORIGIN)
            self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
            self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    http.server.ThreadingHTTPServer(('127.0.0.1', A.port), H).serve_forever()
