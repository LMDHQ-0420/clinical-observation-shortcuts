"""阻止过时专项写入已扩展的正式分析目录。"""
from __future__ import annotations
import json
from pathlib import Path

REPLACEMENT = '请使用 scripts/specialty_expand.py 的对应专项阶段；已发布结果请使用 scripts/repair_closeout.py --stage validate-published。'


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def check_legacy_write(root: Path, operation: str, protocol: dict | None = None,
                       *, published_only: bool = False) -> None:
    """在创建目录或写文件之前，按目标冻结身份决定是否拒绝旧写入。"""
    root = Path(root).resolve()
    frozen = _read_json(root / 'analysis_protocol.json')
    release = _read_json(root / 'formal_release_manifest.json')
    if frozen and protocol:
        for field in ('analysis_id', 'specialty_expansion'):
            if frozen.get(field) != protocol.get(field):
                raise RuntimeError(f'目标冻结协议与传入配置的 {field} 冲突，拒绝{operation}。{REPLACEMENT}')
    requested = (protocol or {}).get('specialty_expansion', {})
    target = (frozen or {}).get('specialty_expansion', {})
    published_id = (release or {}).get('specialty_analysis_id')
    if published_id and target and published_id != target.get('analysis_id'):
        raise RuntimeError(f'发布清单与冻结协议身份冲突，拒绝{operation}。{REPLACEMENT}')
    if published_id and requested and published_id != requested.get('analysis_id'):
        raise RuntimeError(f'发布身份与传入专项配置冲突，拒绝{operation}。{REPLACEMENT}')
    if (published_id or not published_only and (requested or target)):
        raise RuntimeError(f'旧入口的{operation}会覆盖五任务五算法专项结果，已在写入前拒绝。{REPLACEMENT}')
