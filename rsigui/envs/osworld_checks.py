from __future__ import annotations

import base64
import re

PASS, FAIL = 'RSIG_PASS', 'RSIG_FAIL'

def _norm(s) -> str:
    return re.sub(r'\s+', ' ', str(s if s is not None else '')).strip().casefold()

def _same(a, b, tol: float = 0.01) -> bool:
    if b is None or b == '':
        return a is None or a == ''
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= max(tol, 1e-3 * abs(fb))
    except (TypeError, ValueError):
        return _norm(a) == _norm(b)

def _cell(wb, ref: str):
    sheet, _, addr = ref.rpartition('!')
    ws = wb[sheet.strip("'")] if sheet else wb.worksheets[0]
    return ws[addr]

def rsig_xlsx(path, cells=None, sheets=None, sheets_absent=None, bold=None, freeze=None, **_) -> float:
    import openpyxl
    if not path:
        return 0.0
    try:
        wb = openpyxl.load_workbook(path, data_only=True)
    except Exception:
        return 0.0
    try:
        for ref, want in (cells or {}).items():
            if not _same(_cell(wb, ref).value, want):
                return 0.0
        names = [_norm(n) for n in wb.sheetnames]
        if any(_norm(s) not in names for s in sheets or []):
            return 0.0
        if any(_norm(s) in names for s in sheets_absent or []):
            return 0.0
        if any(not _cell(wb, ref).font.b for ref in bold or []):
            return 0.0
        for sheet, top_left in (freeze or {}).items():
            if (wb[sheet].freeze_panes or '').upper() != top_left.upper():
                return 0.0
    except KeyError:
        return 0.0
    return 1.0

def _flagged_spans(doc, attr: str) -> list[str]:
    out = []
    for p in doc.paragraphs:
        out.append(''.join(r.text if getattr(r.font, attr) else '\0' * len(r.text) for r in p.runs))
    return out

def _doc_text(doc) -> str:
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            parts += [c.text for c in row.cells]
    return '\n'.join(parts)

def rsig_docx(path, contains=None, not_contains=None, bold=None, italic=None, underline=None,
              heading=None, align=None, **_) -> float:
    import docx
    if not path:
        return 0.0
    try:
        doc = docx.Document(path)
    except Exception:
        return 0.0
    text = _norm(_doc_text(doc))
    if any(_norm(s) not in text for s in contains or []):
        return 0.0
    if any(_norm(s) in text for s in not_contains or []):
        return 0.0
    for attr, wants in (('bold', bold), ('italic', italic), ('underline', underline)):
        if wants:
            spans = [s.casefold() for s in _flagged_spans(doc, attr)]
            if any(not any(w.strip().casefold() in s for s in spans) for w in wants):
                return 0.0

    def para(t):
        return [p for p in doc.paragraphs if _norm(t) in _norm(p.text)]
    for t, level in (heading or {}).items():
        if not any(_norm(p.style.name) in (f'heading {level}', f'heading{level}') for p in para(t)):
            return 0.0
    names = {0: 'left', 1: 'center', 2: 'right', 3: 'justify'}
    for t, want in (align or {}).items():
        def al(p):
            a = p.paragraph_format.alignment
            a = a if a is not None else p.style.paragraph_format.alignment
            return names.get(int(a) if a is not None else 0, 'other')
        if not any(al(p) == want.lower() for p in para(t)):
            return 0.0
    return 1.0

def _slide_texts(prs) -> list[tuple[str, str, str]]:
    out = []
    for s in prs.slides:
        title = s.shapes.title.text if s.shapes.title is not None else ''
        txt = '\n'.join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame)
        notes = s.notes_slide.notes_text_frame.text if s.has_notes_slide and s.notes_slide.notes_text_frame else ''
        out.append((title, txt, notes))
    return out

def rsig_pptx(path, n_slides=None, contains=None, not_contains=None, slide_contains=None, slide_title=None,
              notes_contains=None, **_) -> float:
    import pptx
    if not path:
        return 0.0
    try:
        slides = _slide_texts(pptx.Presentation(path))
    except Exception:
        return 0.0
    if n_slides is not None and len(slides) != int(n_slides):
        return 0.0
    allt = _norm('\n'.join(t for _, t, _ in slides))
    if any(_norm(s) not in allt for s in contains or []) or any(_norm(s) in allt for s in not_contains or []):
        return 0.0
    for k, wants in (slide_contains or {}).items():
        i = int(k) - 1
        if not 0 <= i < len(slides) or any(_norm(w) not in _norm(slides[i][1]) for w in wants):
            return 0.0
    for k, want in (slide_title or {}).items():
        i = int(k) - 1
        if not 0 <= i < len(slides) or _norm(slides[i][0]) != _norm(want):
            return 0.0
    for k, wants in (notes_contains or {}).items():
        i = int(k) - 1
        if not 0 <= i < len(slides) or any(_norm(w) not in _norm(slides[i][2]) for w in wants):
            return 0.0
    return 1.0

PRELUDE = r'''
import os, json, glob, re, subprocess, mailbox, sqlite3
from email.header import decode_header, make_header
def P(x): return os.path.expanduser(x)
def exists(x): return os.path.exists(P(x))
def isdir(x): return os.path.isdir(P(x))
def isfile(x): return os.path.isfile(P(x))
def ls(x):
    try: return sorted(os.listdir(P(x)))
    except OSError: return []
def read(x):
    try: return open(P(x), errors='replace').read()
    except OSError: return ''
def mode(x):
    try: return oct(os.stat(P(x)).st_mode & 0o7777)[2:].zfill(3)
    except OSError: return ''
def sh(cmd): return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout
def jget(d, dotted, default=None):
    for k in dotted.split('.'):
        if not isinstance(d, dict) or k not in d: return default
        d = d[k]
    return d
def chrome_prefs():
    try: return json.load(open(P('~/.config/google-chrome/Default/Preferences')))
    except Exception: return {}
def chrome_bookmarks():
    """[{'folder': 'Bookmarks bar/Sub', 'name': ..., 'url': ...}] (folders listed with url=None)."""
    try: roots = json.load(open(P('~/.config/google-chrome/Default/Bookmarks')))['roots']
    except Exception: return []
    out = []
    def walk(n, path):
        for c in n.get('children', []):
            out.append({'folder': path, 'name': c.get('name', ''), 'url': c.get('url')})
            if c.get('type') == 'folder': walk(c, path + '/' + c.get('name', ''))
    for k, title in (('bookmark_bar', 'Bookmarks bar'), ('other', 'Other bookmarks')):
        if k in roots: walk(roots[k], title)
    return out
def _tb():
    g = glob.glob(P('~/.thunderbird/*.default-release'))
    return g[0] if g else P('~/.thunderbird/none')
def tb_prefs():
    out = {}
    for line in read(_tb() + '/prefs.js').splitlines():
        m = re.match(r'user_pref\("([^"]+)",\s*(.*)\);\s*$', line)
        if m:
            try: out[m.group(1)] = json.loads(m.group(2))
            except Exception: out[m.group(1)] = m.group(2)
    return out
def _lf(): return _tb() + '/Mail/Local Folders'
def tb_folders():
    """Mail folders under Local Folders, nested as 'Parent/Child'."""
    out = []
    def walk(d, pre):
        for f in ls(d):
            q = os.path.join(d, f)
            if f.endswith('.sbd') and os.path.isdir(q): walk(q, pre + f[:-4] + '/')
            elif os.path.isfile(q) and '.' not in f and f != 'msgFilterRules': out.append(pre + f)
    walk(_lf(), '')
    return sorted(out)
def _h(v):
    """Decoded header text (RFC 2047 encoded-words, e.g. non-ASCII subjects)."""
    try: return re.sub(r'\s+', ' ', str(make_header(decode_header(str(v or ''))))).strip()
    except Exception: return str(v or '')
def tb_messages(folder):
    """Non-deleted messages of a Local Folders folder ('Parent/Child' for subfolders)."""
    parts = folder.split('/')
    path = os.path.join(_lf(), *[p + '.sbd' for p in parts[:-1]], parts[-1])
    if not os.path.isfile(path): return []
    out = []
    for m in mailbox.mbox(path):
        try: st = int(m.get('X-Mozilla-Status', '0'), 16)
        except ValueError: st = 0
        if st & 0x0008: continue
        body = m.get_payload(decode=True) if not m.is_multipart() else b''.join(
            (x.get_payload(decode=True) or b'') for x in m.walk() if x.get_content_type() == 'text/plain')
        out.append({'subject': _h(m.get('Subject')), 'from': _h(m.get('From')), 'to': _h(m.get('To')),
                    'cc': _h(m.get('Cc')), 'body': (body or b'').decode('utf-8', 'replace'),
                    'read': bool(st & 0x0001), 'flagged': bool(st & 0x0004),
                    'tags': str(m.get('X-Mozilla-Keys', '')).split()})
    return out
def tb_subjects(folder): return [m['subject'] for m in tb_messages(folder)]
def tb_contacts():
    """[{'name': DisplayName, 'first': ..., 'last': ..., 'email': PrimaryEmail, ...}] from all address books."""
    out = []
    for db in glob.glob(_tb() + '/abook*.sqlite'):
        try:
            con = sqlite3.connect('file:' + db + '?mode=ro', uri=True)
            cards = {}
            for card, name, value in con.execute('select card, name, value from properties'):
                cards.setdefault(card, {})[name] = value
            con.close()
        except Exception: continue
        for c in cards.values():
            out.append({'name': c.get('DisplayName', ''), 'first': c.get('FirstName', ''), 'last': c.get('LastName', ''),
                        'email': c.get('PrimaryEmail', ''), 'phone': c.get('CellularNumber', '') or c.get('WorkPhone', ''),
                        **c})
    return out
def tb_filters(): return read(_lf() + '/msgFilterRules.dat')
'''

HELPERS_DOC = """Helpers available to vm_python checks (stdlib Python 3.10 inside the VM, user 'user', HOME=/home/user):
  exists(p), isdir(p), isfile(p), ls(dir) -> sorted names ([] if missing), read(p) -> text ('' if missing),
  mode(p) -> e.g. '755', sh(cmd) -> stdout of a shell command, jget(dict, 'a.b.c', default)
  chrome_prefs() -> dict of ~/.config/google-chrome/Default/Preferences ({} if missing)
  chrome_bookmarks() -> [{'folder': 'Bookmarks bar' | 'Bookmarks bar/Sub' | 'Other bookmarks', 'name', 'url'}]
  tb_prefs() -> dict of Thunderbird prefs.js; tb_folders() -> ['Inbox', 'Projects', 'Projects/Alpha', ...]
  tb_messages(folder) -> [{'subject','from','to','cc','body','read','flagged','tags'}] (deleted ones excluded)
  tb_subjects(folder) -> [subject, ...]; tb_contacts() -> [{'name','first','last','email','phone'}]
  tb_filters() -> text of Local Folders/msgFilterRules.dat (lines like name="..." action="Move to folder" ...)
Paths may start with '~'. Write plain statements; every requirement must be an `assert`."""

def vm_python_command(snippet: str) -> list[str]:
    body = '\n'.join('    ' + ln for ln in snippet.strip().splitlines()) or '    pass'
    code = (PRELUDE + '\ntry:\n' + body + f'\n    print("{PASS}")\nexcept Exception as _e:\n'
            f'    print("{FAIL}", type(_e).__name__, repr(_e)[:200])\n')
    return ['python3', '-c', code]

def vm_python_evaluator(snippet: str, postconfig: list | None = None) -> dict:
    return {'postconfig': postconfig or [], 'func': 'check_include_exclude',
            'result': {'type': 'vm_command_line', 'command': vm_python_command(snippet), 'shell': False},
            'expected': {'type': 'rule', 'rules': {'include': [PASS], 'exclude': [FAIL]}}}

JUDGE_PROMPT = ("You are checking whether a computer-use task was completed. Look at the final screenshot of the "
                "Ubuntu desktop.\nTask: {task}\nQuestion: {question}\nAnswer with exactly one word: yes or no.")

def get_rsig_screenshot(env, config) -> bytes:
    return env.controller.get_screenshot()

def make_vlm_judge(base_url: str = 'http://localhost:8001/v1', model: str = 'qwen3.8-27b-author'):
    def rsig_vlm_judge(png: bytes, question: str = '', task: str = '', votes: int = 3, **_) -> float:
        from openai import OpenAI
        if not png:
            return 0.0
        client = OpenAI(base_url=base_url, api_key='EMPTY', timeout=300)
        url = 'data:image/png;base64,' + base64.b64encode(png).decode()
        yes = 0
        for _i in range(votes):
            r = client.chat.completions.create(
                model=model, temperature=0.7, max_tokens=2048, extra_body={'reasoning_effort': 'low'},
                messages=[{'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {'url': url}},
                    {'type': 'text', 'text': JUDGE_PROMPT.format(task=task, question=question)}]}])
            ans = (r.choices[0].message.content or '').strip().lower()
            yes += ans.startswith('yes') or ans.rstrip('.').endswith('yes')
        return float(yes * 2 > votes)
    return rsig_vlm_judge

def vlm_judge_evaluator(question: str, task: str, postconfig: list | None = None) -> dict:
    return {'postconfig': postconfig or [], 'func': 'rsig_vlm_judge', 'result': {'type': 'rsig_screenshot'},
            'options': {'question': question, 'task': task, 'votes': 3}}

def register(metrics_mod, getters_mod, judge_url: str = 'http://localhost:8001/v1',
             judge_model: str = 'qwen3.8-27b-author') -> None:
    for fn in (rsig_xlsx, rsig_docx, rsig_pptx):
        setattr(metrics_mod, fn.__name__, fn)
    setattr(metrics_mod, 'rsig_vlm_judge', make_vlm_judge(judge_url, judge_model))
    setattr(getters_mod, 'get_rsig_screenshot', get_rsig_screenshot)
