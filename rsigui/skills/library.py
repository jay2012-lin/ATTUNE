from __future__ import annotations

import json
import re
from pathlib import Path

from skillev.r2flow_evolution.types import LibraryVersion, SkillSpec

GUI_FAMILIES = ('gui-mobile',)
SLOTS_PER_FAMILY = 2

def empty_library(families=GUI_FAMILIES, slots: int = SLOTS_PER_FAMILY) -> LibraryVersion:
    skills = tuple(SkillSpec(skill_id=f'skill-{f}-slot-{i}', name=f'skill-{f}-slot-{i}',
                             description='Empty skill slot: no procedure yet.', body='', families=(f,), version=1)
                   for f in families for i in range(1, slots + 1))
    return LibraryVersion(version=0, skills=skills)

def visible(lib: LibraryVersion) -> list[SkillSpec]:
    return [s for s in lib.skills if not s.is_empty_slot]

def render_md(s: SkillSpec) -> str:
    head = {'name': s.name, 'description': s.description, 'version': s.version, 'families': list(s.families)}
    if s.parent_id:
        head['parent_id'] = s.parent_id
    fm = '\n'.join(f'{k}: {json.dumps(v, ensure_ascii=False)}' for k, v in head.items())
    return f'---\n{fm}\n---\n{s.body.strip()}\n'

def parse_md(skill_id: str, text: str) -> SkillSpec:
    m = re.match(r'---\n(.*?)\n---\n?(.*)', text, re.S)
    if not m:
        raise ValueError(f'{skill_id}: missing frontmatter')
    head = {k.strip(): json.loads(v) for k, v in (line.split(':', 1) for line in m.group(1).splitlines() if ':' in line)}
    return SkillSpec(skill_id=skill_id, name=head['name'], description=head.get('description', ''),
                     body=m.group(2).strip(), families=tuple(head.get('families', GUI_FAMILIES)),
                     version=int(head.get('version', 0)), parent_id=head.get('parent_id'))

def save(lib: LibraryVersion, root: Path) -> Path:
    d = Path(root) / f'v{lib.version}'
    d.mkdir(parents=True, exist_ok=True)
    for s in lib.skills:
        (d / f'{s.skill_id}.md').write_text(render_md(s))
    return d

def load(root: Path, version: int) -> LibraryVersion:
    d = Path(root) / f'v{version}'
    skills = tuple(parse_md(p.stem, p.read_text()) for p in sorted(d.glob('*.md')))
    return LibraryVersion(version=version, skills=skills)
