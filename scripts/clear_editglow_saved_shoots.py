"""Remove one admin account's Saved shoots from the app, retaining a private recovery backup.
Run on Render: python deploy/clear_editglow_saved_shoots.py --email CURRENT_ADMIN_EMAIL
Repeat with --apply after reviewing the inventory. Does not change the email or My reels.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

SID = re.compile(r"[0-9a-f]{12}")
RID = re.compile(r"([0-9a-f]{12})-[0-9a-f]{16}")


def safe(path, root):
    path=Path(os.path.abspath(path))
    if not path.is_relative_to(root):
        raise RuntimeError("Storage path is outside the configured data folder.")
    current=path
    while current != root:
        if current.is_symlink():raise RuntimeError("A storage path is a symlink; inspection is required.")
        current=current.parent
    return path


def inventory(data, sessions, uid):
    saved=safe(data/'saved-shoots'/str(uid),data)
    records=[]
    if saved.exists():
        for p in saved.glob('*.json'):
            match=RID.fullmatch(p.stem)
            if match:
                row=json.loads(p.read_text(encoding='utf-8'))
                if row.get('id') != p.stem or row.get('session_id') != match[1]:
                    raise RuntimeError('Unexpected saved-shoot metadata; nothing changed.')
                records.append(row)
    linked={row['session_id'] for row in records}
    filming=[]
    if sessions.exists():
        for folder in sorted(sessions.iterdir()):
            if not SID.fullmatch(folder.name):continue
            safe(folder,data)
            owner=folder/'editglow-owner.json'
            if not owner.is_file():continue
            row=json.loads(owner.read_text(encoding='utf-8'))
            if row.get('owner_id') != uid:continue
            complete=False
            meta=folder/'meta.json'
            if meta.is_file():
                state=json.loads(meta.read_text(encoding='utf-8'))
                flags=state.get('steps_completed',[])
                complete=bool(flags) and all(x is True for x in flags)
            if folder.name in linked or complete:filming.append(folder)
    paths=([saved] if saved.exists() else [])+filming
    total=0;files=0
    for folder in paths:
        if not folder.is_dir():raise RuntimeError('Unexpected storage entry; nothing changed.')
        for p in folder.rglob('*'):
            safe(p,data)
            if p.is_file():files+=1;total+=p.stat().st_size
    return {'records':records,'paths':paths,'filming':filming,'files':files,'bytes':total}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--email',required=True)
    parser.add_argument('--data',type=Path,default=Path(os.environ.get('REELFORGE_DATA','/data')))
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args();email=args.email.strip().lower();data=args.data.expanduser().resolve()
    database=data/'reelforge.db'
    if not database.is_file():parser.error('Existing database not found. No new database will be created.')
    sessions=Path(os.environ.get('SESSIONS_DIR',str(data/'guided-sessions'))).expanduser().absolute()
    sessions=safe(sessions,data)
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
    try:
        rows=db.execute('SELECT id,is_admin FROM users WHERE email=? AND deleted IS NULL',(email,)).fetchall()
        if len(rows)!=1 or not rows[0][1]:parser.error('That email is not an active admin. Use its CURRENT login email.')
        uid=rows[0][0]
        active=db.execute("SELECT COUNT(*) FROM jobs WHERE user_id=? AND status NOT IN ('done','failed','interrupted','reference_blocked','expired','deleted')",(uid,)).fetchone()[0]
        reels=db.execute('SELECT COUNT(*) FROM jobs WHERE user_id=?',(uid,)).fetchone()[0]
        if active:parser.error('An edit is still active for this account. Let it finish before cleanup.')
        plan=inventory(data,sessions,uid)
        print('Account:',email,'(ID',str(uid)+')')
        print('Saved shoot versions:',len(plan['records']))
        for row in plan['records']:print(' -',row.get('topic','Guided shoot'),'['+row['id']+']')
        print('Associated completed/saved filming sessions:',len(plan['filming']))
        print('Files to move into a private backup:',plan['files'],'('+str(round(plan['bytes']/1048576,2))+' MiB)')
        print('My reels entries kept:',reels)
        print('Password, account email, credits, API settings and other accounts: unchanged.')
        if not args.apply:
            print('PREVIEW ONLY. Nothing changed. Close filming tabs and wait for all saving to finish before running with --apply.');return
        if not plan['paths']:print('Saved shoots are already empty. Nothing changed.');return
        backups=safe(data/'.handover-backups',data);backups.mkdir(exist_ok=True,mode=0o700)
        backup=backups/(datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')+'-account-'+str(uid));backup.mkdir(mode=0o700)
        manifest={'email':email,'account_id':uid,'created':datetime.now(timezone.utc).isoformat(),'moves':[]}
        manifest['planned_moves']=[{'from':str(source),'backup':str(backup/str(index))} for index,source in enumerate(plan['paths'])]
        (backup/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        moved=[];markers=[]
        try:
            # Same-volume renames avoid loading or copying the video contents.
            for index,source in enumerate(plan['paths']):
                target=backup/str(index)
                if source.stat().st_dev != backup.stat().st_dev:raise RuntimeError('Storage is on a different volume; no copy will be attempted.')
                if source in plan['filming']:
                    owner=json.loads((source/'editglow-owner.json').read_text(encoding='utf-8'))
                    if owner.get('owner_id') != uid:raise RuntimeError('A filming-session owner changed; cleanup stopped.')
                source.rename(target);moved.append((source,target))
                manifest['moves'].append({'from':str(source),'backup':str(target)})
                if source in plan['filming']:
                    source.mkdir(mode=0o755)
                    markers.append(source)
                    marker=source/'editglow-owner.json'
                    marker.write_text(json.dumps({'owner_id':'archived-for-handover:'+backup.name}),encoding='utf-8')
                    os.chmod(marker,0o644)
            (backup/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        except BaseException:
            for folder in reversed(markers):
                (folder/'editglow-owner.json').unlink(missing_ok=True)
                folder.rmdir()
            for source,target in reversed(moved):
                if target.exists():target.rename(source)
            raise
        print('Saved shoots removed from this account’s active gallery.')
        print('Private recovery backup:',backup)
        print('The backup is outside the served media folders. No permanent deletion was performed.')
        print('Refresh EditGlow. Do not run cleanup while filming or saving; keep the printed backup path for recovery.')
    finally:db.close()


if __name__=='__main__':
    try:main()
    except (RuntimeError,OSError,ValueError,sqlite3.Error) as error:
        print('Cleanup stopped:',str(error),file=sys.stderr);sys.exit(1)
