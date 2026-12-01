"""只读扫描正式产物和图件，清单写入独立审计目录。"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def files(root:Path)->dict[str,Path]:
    targets={}
    for directory in ('outputs/models','outputs/calibration','fig'):
        for path in (root/directory).rglob('*'):
            if path.is_file():targets[str(path.relative_to(root))]=path
    for name in subprocess.check_output(['git','ls-files','outputs'],cwd=root,text=True).splitlines():
        path=root/name
        if path.is_file():targets[name]=path
    return targets


def snapshot(root:Path,destination:Path)->dict:
    targets=files(root)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w') as stream:
        for relative,path in sorted(targets.items()):
            h=hashlib.sha256()
            with path.open('rb') as source:
                for block in iter(lambda:source.read(4*1024*1024),b''):h.update(block)
            record={'path':relative,'bytes':path.stat().st_size,'sha256':h.hexdigest()}
            if path.name in ('manifest.json','external_manifest.json'):
                try:
                    data=json.loads(path.read_text())
                    record['source_identity']=data.get('fit_id') or data.get('prediction_id') or data.get('analysis_id')
                except Exception:pass
            elif relative.startswith('outputs/calibration/') and path.suffix=='.json':
                try:record['source_identity']=json.loads(path.read_text()).get('calibration_id')
                except Exception:pass
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    return {'files':len(targets),'snapshot':str(destination),'utc':dt.datetime.now(dt.timezone.utc).isoformat()}


def compare(before:Path,after:Path)->dict:
    def read(path):return {row['path']:row for row in (json.loads(line) for line in path.read_text().splitlines())}
    a,b=read(before),read(after)
    added=sorted(set(b)-set(a));removed=sorted(set(a)-set(b))
    changed=sorted(path for path in set(a)&set(b) if a[path]!=b[path])
    return {'status':'identical' if not (added or removed or changed) else 'changed',
            'before_files':len(a),'after_files':len(b),'added':added,'removed':removed,'changed':changed}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--compare',type=Path)
    args=parser.parse_args()
    root=args.root.resolve();out=args.snapshot.resolve()
    if root/'outputs' in out.parents:raise ValueError('审计清单必须与正式输出隔离')
    result=snapshot(root,out)
    if args.compare:
        result['comparison']=compare(args.compare,out)
    print(json.dumps(result,ensure_ascii=False))
    if result.get('comparison',{}).get('status')=='changed':raise SystemExit(2)

if __name__=='__main__':main()
