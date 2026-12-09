"""Tiny offline fixtures for the public PG19 preparation contract."""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from experiments import prepare_pg19 as pg19


def object_info(name, raw):
    return dict(name=name, size=len(raw), generation='123',
                md5=base64.b64encode(hashlib.md5(raw).digest()).decode())


def test_catalog_pagination_sort_and_generation_checked_cache(tmp_path, monkeypatch):
    raw=b'Book\r\ntext\x00'
    obj=object_info('train/10.txt',raw)
    pages=[dict(items=[dict(name=obj['name'],size=str(len(raw)),md5Hash=obj['md5'],generation='123')],nextPageToken='next'),
           dict(items=[dict(name='train/2.txt',size='0',md5Hash='',generation='1')])]
    urls=[]
    def request(url, **kwargs):
        urls.append(url)
        return io.BytesIO(json.dumps(pages.pop(0)).encode() if '/storage/v1/' in url else raw)
    monkeypatch.setattr(pg19.urllib.request,'urlopen',request)
    books=pg19.list_books('train')
    assert [b['name'] for b in books]==['train/10.txt','train/2.txt']
    assert 'pageToken=next' in urls[1]
    path=pg19.fetch_book(obj,tmp_path)
    assert path.read_bytes()==raw and 'generation=123' in urls[-1]
    before=len(urls)
    assert pg19.fetch_book(obj,tmp_path)==path and len(urls)==before
    path.write_bytes(b'X'*len(raw))
    assert pg19.fetch_book(obj,tmp_path).read_bytes()==raw
    path.unlink()
    monkeypatch.setattr(pg19.urllib.request,'urlopen',lambda *a,**k:io.BytesIO(b'bad'))
    with pytest.raises(ValueError,match='source checksum'):
        pg19.fetch_book(obj,tmp_path)
    assert not path.exists() and not list(path.parent.glob('.10.txt*'))


def test_preparation_matches_bytes_offsets_and_manifest_without_overwrite(tmp_path, monkeypatch):
    raw=[b'A\r\n\xc3\xa9\rB\x00',b'',b'next']
    objects=[object_info(f'train/{i}.txt',book) for i,book in enumerate(raw)]
    expected=b'A\n\xc3\xa9\nB\x00next'
    golden=tmp_path/'golden';golden.mkdir()
    (golden/'train.bin').write_bytes(expected)
    np.save(golden/'train_offsets.npy',np.array([0,7,7,11],dtype='<i8'),allow_pickle=False)
    reference=dict(format_version=1,splits=dict(train=dict(books=3,
        catalog_sha256=pg19.catalog_digest(objects),files={p.name:dict(bytes=p.stat().st_size,sha256=pg19.digest(p).hex()) for p in golden.iterdir()})))
    ref=tmp_path/'reference.json';ref.write_text(json.dumps(reference))
    monkeypatch.setattr(pg19,'REFERENCE',ref)
    monkeypatch.setattr(pg19,'list_books',lambda split:objects)
    def fetch(obj, cache):
        path=tmp_path/Path(obj['name']).name
        path.write_bytes(raw[int(path.stem)])
        return path
    monkeypatch.setattr(pg19,'fetch_book',fetch)
    output=pg19.prepare(tmp_path/'prepared',tmp_path/'cache',('train',),workers=2)
    assert (output/'train.bin').read_bytes()==expected
    np.testing.assert_array_equal(np.load(output/'train_offsets.npy'),[0,7,7,11])
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['reference_sha256']==pg19.digest(ref).hex()
    assert manifest['source_objects']['train']==objects
    with pytest.raises(FileExistsError):pg19.prepare(output,tmp_path/'cache',('train',))
    (output/'train.bin').write_bytes(b'bad')
    with pytest.raises(ValueError,match='prepared checksum'):pg19.verify_split(output,reference['splits']['train'])
    reference['splits']['train']['catalog_sha256']='0'*64
    ref.write_text(json.dumps(reference))
    with pytest.raises(ValueError,match='catalog changed'):
        pg19.prepare(tmp_path/'failed',tmp_path/'cache',('train',))
    assert not (tmp_path/'failed').exists()
    assert not list(tmp_path.glob('.pg19-preparing-*'))
