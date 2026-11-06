"""Đọc file zip nằm trên mạng (có thể bị cắt thành nhiều phần aa, ab...) mà KHÔNG tải cả file.

Ghép các phần thành một "file ảo" và chỉ tải đúng đoạn byte cần thiết bằng HTTP Range.
zipfile đọc mục lục ở cuối file trước, rồi mới nhảy tới từng file cần giải nén.
"""
import bisect
import urllib.request
import zipfile


class RemoteParts:
    def __init__(self, urls, block=8 << 20):
        self.orig_urls = urls
        self._resolve()
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.size, self.pos, self.block = sum(self.sizes), 0, block
        self.buf_start, self.buf = 0, b""

    def _resolve(self):
        """Lấy URL CDN sau chuyển hướng (có hạn dùng) và kích thước từng phần."""
        self.urls, self.sizes = [], []
        for u in self.orig_urls:
            req = urllib.request.Request(u, headers={"Range": "bytes=0-0", "User-Agent": "x"})
            with urllib.request.urlopen(req, timeout=60) as r:
                self.urls.append(r.url)
                self.sizes.append(int(r.headers["Content-Range"].split("/")[1]))

    def _fetch(self, start, end):  # [start, end) trên file ảo, có thể vắt qua 2 phần
        out = b""
        while start < end:
            i = bisect.bisect_right(self.starts, start) - 1
            a, b = start - self.starts[i], min(end, self.starts[i] + self.sizes[i]) - self.starts[i]
            for attempt in range(6):
                req = urllib.request.Request(self.urls[i], headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "x"})
                try:
                    with urllib.request.urlopen(req, timeout=300) as r:
                        chunk = r.read()
                    break
                except Exception:
                    if attempt >= 1:
                        try:
                            self._resolve()  # URL CDN có thể đã hết hạn
                        except Exception:
                            pass
            else:
                raise IOError(f"Không tải được {self.urls[i]} [{a},{b})")
            out += chunk
            start += len(chunk)
        return out

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if not (self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf)):
            self.buf_start = self.pos
            self.buf = self._fetch(self.pos, min(self.size, self.pos + max(n, self.block)))
        o = self.pos - self.buf_start
        self.pos += n
        return self.buf[o:o + n]

    def seek(self, off, whence=0):
        self.pos = [off, self.pos + off, self.size + off][whence]
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True


def open_remote_zip(urls):
    return zipfile.ZipFile(RemoteParts(urls))
