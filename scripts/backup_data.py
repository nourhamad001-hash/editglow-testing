"""Offline backups of accounts, credit/payment history and media; no credentials.
Stop EditGlow before create/restore. Restore writes into a NEW directory only.
"""
import argparse, hashlib, io, json, os, shutil, sqlite3, tarfile, tempfile, time
from pathlib import Path, PurePosixPath

VERSION=1

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def inside(child,parent):
    return child==parent or parent in child.parents

def create(data_dir,output):
    data=Path(data_dir).resolve();out=Path(output).resolve()
    if not (data/'reelforge.db').is_file():raise ValueError('No reelforge.db in the data directory.')
    if inside(out,data):raise ValueError('Save backups outside the data directory.')
    if out.exists():raise ValueError('Output already exists; choose a new filename.')
    out.parent.mkdir(parents=True,exist_ok=True)
    # A SQLite backup captures all committed WAL data without copying a live WAL file.
    with tempfile.TemporaryDirectory(prefix='editglow-db-') as tmp:
        snapshot=Path(tmp)/'reelforge.db'
        source=sqlite3.connect((data/'reelforge.db').as_uri()+'?mode=ro',uri=True)
        target=sqlite3.connect(snapshot)
        try:
            source.backup(target)
            if target.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Database integrity check failed.')
        finally:source.close();target.close()
        entries=[(snapshot,'reelforge.db')]
        for p in sorted(data.rglob('*')):
            if p.is_symlink():raise ValueError('Symlinks are not supported in a data backup.')
            if not p.is_file() or p.name in ('reelforge.db','reelforge.db-wal','reelforge.db-shm'):continue
            if p.name.endswith(('.env','.key','.pem')):raise ValueError('Unexpected credentials file inside data; move it outside before backup.')
            entries.append((p,p.relative_to(data).as_posix()))
        manifest={'version':VERSION,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'files':{}}
        fd,tempname=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent)
        try:
            with os.fdopen(fd,'wb') as fh,tarfile.open(fileobj=fh,mode='w:gz') as tar:
                for p,rel in entries:
                    manifest['files'][rel]={'sha256':sha(p),'size':p.stat().st_size}
                    tar.add(p,arcname='data/'+rel,recursive=False)
                raw=json.dumps(manifest,indent=2).encode()
                info=tarfile.TarInfo('manifest.json');info.size=len(raw);info.mode=0o600
                tar.addfile(info,io.BytesIO(raw))
            os.replace(tempname,out)
        finally:
            if Path(tempname).exists():Path(tempname).unlink()
    return {'backup':str(out),'files':len(entries),'bytes':out.stat().st_size}

def restore(archive,destination):
    dest=Path(destination).resolve()
    if dest.exists():raise ValueError('Restore destination must not exist. Existing data is never overwritten.')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.editglow-restore-',dir=dest.parent))
    try:
        with tarfile.open(archive,'r:gz') as tar:
            members=tar.getmembers();names=set()
            for m in members:
                name=PurePosixPath(m.name)
                if m.name in names or name.is_absolute() or '..' in name.parts or '\\' in m.name or not m.isfile():
                    raise ValueError('Invalid or unsafe archive member.')
                names.add(m.name)
                if m.name!='manifest.json' and not m.name.startswith('data/'):raise ValueError('Unexpected archive member.')
            if 'manifest.json' not in names:raise ValueError('Missing backup manifest.')
            member=tar.getmember('manifest.json')
            if member.size>16*1024*1024:raise ValueError('Manifest too large.')
            manifest=json.load(tar.extractfile(member))
            if manifest.get('version')!=VERSION or not isinstance(manifest.get('files'),dict):raise ValueError('Unsupported backup format.')
            expected={'manifest.json'}|{'data/'+r for r in manifest['files']}
            if names!=expected or 'reelforge.db' not in manifest['files']:raise ValueError('Backup file list does not match manifest.')
            for rel,details in manifest['files'].items():
                p=stage/rel
                if not inside(p.resolve(),stage.resolve()):raise ValueError('Unsafe file path.')
                p.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile('data/'+rel) as src,p.open('xb') as out:shutil.copyfileobj(src,out)
                p.chmod(0o600)
                if p.stat().st_size!=details['size'] or sha(p)!=details['sha256']:raise ValueError('Backup integrity verification failed.')
        db=sqlite3.connect((stage/'reelforge.db').as_uri()+'?mode=ro',uri=True)
        try:
            if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Restored database integrity check failed.')
        finally:db.close()
        os.rename(stage,dest)
        return {'restored_to':str(dest),'files':len(manifest['files'])}
    finally:
        if stage.exists():shutil.rmtree(stage)

def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    subs=ap.add_subparsers(dest='command',required=True)
    c=subs.add_parser('create');c.add_argument('--data-dir',required=True);c.add_argument('--output',required=True)
    c.add_argument('--stopped',action='store_true',required=True,help='Confirm the app is stopped so media and DB agree.')
    r=subs.add_parser('restore');r.add_argument('--archive',required=True);r.add_argument('--destination',required=True)
    a=ap.parse_args()
    try:
        result=create(a.data_dir,a.output) if a.command=='create' else restore(a.archive,a.destination)
        print(json.dumps(result,indent=2))
    except (OSError,ValueError,sqlite3.Error,tarfile.TarError,KeyError,TypeError) as e:
        ap.exit(1,'Backup operation failed: '+str(e)+'\n')
if __name__=='__main__':main()
