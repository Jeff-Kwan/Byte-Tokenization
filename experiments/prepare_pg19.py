"""Download canonical PG19 books and reproduce the byte/offset files used here."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import tempfile
import urllib.parse
import urllib.request

import numpy as np

REFERENCE = Path(__file__).with_name('pg19-source.json')
BUCKET = 'deepmind-gutenberg'
SPLITS = ('train', 'validation', 'test')


def digest(path, algorithm='sha256'):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).digest()


def catalog_digest(objects):
    payload = json.dumps(objects, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def list_books(split):
    objects, token = [], None
    while True:
        query = dict(prefix=split+'/', maxResults=1000,
                     fields='items(name,size,md5Hash,generation),nextPageToken')
        if token:
            query['pageToken'] = token
        url = f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?'
        with urllib.request.urlopen(url+urllib.parse.urlencode(query), timeout=30) as stream:
            page = json.load(stream)
        objects.extend(dict(name=x['name'], size=int(x['size']), md5=x['md5Hash'],
                            generation=x['generation']) for x in page.get('items', [])
                       if re.fullmatch(split+r'/[0-9]+\.txt', x['name']))
        token = page.get('nextPageToken')
        if not token:
            break
    return sorted(objects, key=lambda x: x['name'])


def fetch_book(obj, cache):
    """Resume through verified raw-book cache entries; never retain book futures in RAM."""
    path = cache/obj['name']
    if path.exists() and path.stat().st_size == obj['size']:
        if base64.b64encode(digest(path, 'md5')).decode() == obj['md5']:
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://storage.googleapis.com/{BUCKET}/{obj["name"]}?generation={obj["generation"]}'
    # Temporary files are unique, so interrupted/concurrent downloads cannot
    # publish a partial raw book. A rerun reuses only complete checked entries.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.'+path.name, delete=False) as out:
        temporary = Path(out.name)
        try:
            with urllib.request.urlopen(url, timeout=30) as source:
                while chunk := source.read(1024*1024):
                    out.write(chunk)
            out.close()
            if temporary.stat().st_size != obj['size'] or base64.b64encode(digest(temporary, 'md5')).decode() != obj['md5']:
                raise ValueError(f'PG19 source checksum mismatch: {obj["name"]}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def write_split(output, split, objects, load):
    """Strict UTF-8, universal newlines, lexical book order, no inserted separator."""
    offsets = [0]
    with (output/f'{split}.bin').open('wb') as stream:
        for path in load(objects):
            text = path.read_bytes().decode('utf-8').replace('\r\n', '\n').replace('\r', '\n')
            stream.write(text.encode('utf-8'))
            offsets.append(stream.tell())
    np.save(output/f'{split}_offsets.npy', np.asarray(offsets, dtype='<i8'), allow_pickle=False)
    return len(offsets)-1


def verify_split(output, expected):
    for name, info in expected['files'].items():
        path = output/name
        if path.stat().st_size != info['bytes'] or digest(path).hex() != info['sha256']:
            raise ValueError(f'PG19 prepared checksum mismatch: {name}')


def prepare(output, cache, splits=SPLITS, workers=4):
    output, cache = Path(output).resolve(), Path(cache).resolve()
    reference_bytes = REFERENCE.read_bytes()
    reference = json.loads(reference_bytes)
    if workers < 1:
        raise ValueError('workers must be positive')
    if output.exists():
        raise FileExistsError(f'{output} already exists; use --verify or choose a new output')
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = {}
    # Publication is atomic across all requested splits. A failed preparation
    # cleans its output staging area, retaining only resumable raw downloads.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.pg19-preparing-') as tmp:
        staging = Path(tmp)/'bytes'
        staging.mkdir()
        for split in splits:
            objects = list_books(split)
            expected = reference['splits'][split]
            if len(objects) != expected['books'] or catalog_digest(objects) != expected['catalog_sha256']:
                raise ValueError(f'PG19 source catalog changed: {split}; pinned preparation refused')
            print(f'{split}: {len(objects)} books', flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                def load(items):
                    # Bounded batches avoid queuing the whole corpus or
                    # continuing thousands of downloads after a failure.
                    for i in range(0, len(items), 2*workers):
                        yield from pool.map(lambda x: fetch_book(x, cache), items[i:i+2*workers])
                if write_split(staging, split, objects, load) != expected['books']:
                    raise ValueError(f'PG19 book count mismatch: {split}')
            verify_split(staging, expected)
            sources[split] = objects
            print(f'{split}: prepared files match pinned SHA256', flush=True)
        manifest = dict(format_version=1, reference=reference,
                        reference_sha256=hashlib.sha256(reference_bytes).hexdigest(), source_objects=sources)
        (staging/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/pg19/bytes'))
    parser.add_argument('--cache', type=Path, default=Path('cache/pg19'))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true', help='verify existing files without network or writes')
    args = parser.parse_args()
    if args.verify:
        reference = json.loads(REFERENCE.read_text())
        for split in args.splits:
            verify_split(args.output, reference['splits'][split])
            print(f'{split}: prepared files match pinned SHA256')
    else:
        prepare(args.output, args.cache, tuple(dict.fromkeys(args.splits)), args.workers)


if __name__ == '__main__':
    main()
