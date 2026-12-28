"""Fetch one MOT15 training sequence with HTTP ranges, not the whole archive."""
import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

URL = "https://motchallenge.net/data/2DMOT2015.zip"

class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.cache = url, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset + (self.pos if whence == 1 else self.size if whence == 2 else 0)
        return self.pos
    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos+n)
        result = bytearray()
        blocksize = 1024*1024
        while self.pos < end:
            block = self.pos // blocksize
            if block not in self.cache:
                start, stop = block*blocksize, min(self.size, (block+1)*blocksize)-1
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{stop}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise RuntimeError("Server did not honor partial download; refusing full archive")
                    data = r.read()
                if len(data) != stop-start+1:
                    raise RuntimeError("Incomplete range download")
                self.cache[block] = data
            data = self.cache[block]
            offset = self.pos % blocksize
            count = min(end-self.pos, len(data)-offset)
            result.extend(data[offset:offset+count])
            self.pos += count
        return bytes(result)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence', choices=['TUD-Stadtmitte','PETS09-S2L1','TUD-Campus'], default='TUD-Stadtmitte')
    p.add_argument('--destination', type=Path, default=Path('../data/mot15'))
    args = p.parse_args()
    target = args.destination.resolve() / args.sequence
    target.mkdir(parents=True, exist_ok=True)
    remote = RemoteZip(URL)
    with zipfile.ZipFile(remote) as z:
        selected = [i for i in z.infolist() if f'train/{args.sequence}/' in i.filename and not i.is_dir()]
        if not selected: raise RuntimeError('Sequence not found')
        print(f'Downloading {len(selected)} files, {sum(i.compress_size for i in selected)/1e6:.1f} MB compressed', flush=True)
        for i, info in enumerate(selected):
            relative = info.filename.split(f'train/{args.sequence}/',1)[1]
            path = (target / relative).resolve()
            if not path.is_relative_to(target): raise RuntimeError('Unsafe archive path')
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists(): path.write_bytes(z.read(info))
            if i % 100 == 0: print(f'{i}/{len(selected)}', flush=True)
    (target/'SOURCE.json').write_text(json.dumps({'url':URL,'sequence':args.sequence,'split':'train','note':'MOTChallenge benchmark footage. Attribute the original dataset; dataset terms are separate from this code.'},indent=2))
    print(f'Saved {target}; downloaded {sum(map(len,remote.cache.values()))/1e6:.1f} MB',flush=True)

if __name__ == '__main__': main()
