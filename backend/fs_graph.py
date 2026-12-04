import datetime
import difflib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".next",
    ".cache",
    "dist",
    "build",
    "AppData",
    "$Recycle.Bin",
    "System Volume Information",
}

CODE_EXTS = {".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".json", ".ps1", ".sh", ".bat", ".sql", ".c", ".cpp", ".java", ".go", ".rs"}
DOC_EXTS = {".md", ".txt", ".pdf", ".doc", ".docx", ".xlsx", ".xls", ".csv", ".pptx", ".log", ".yaml", ".yml", ".toml", ".env"}
MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".mp4", ".mov", ".avi", ".mp3", ".wav", ".ogg", ".ico"}
PREVIEWABLE_EXTS = CODE_EXTS | {".md", ".txt", ".csv", ".log", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".env", ".gitignore"}

USER_HOME = Path.home()
DEFAULT_ROOT = USER_HOME / "Desktop" if (USER_HOME / "Desktop").exists() else USER_HOME

QUICK_ROOTS = [
    {"label": "Inicio", "path": str(DEFAULT_ROOT)},
    {"label": "Escritorio", "path": str(USER_HOME / "Desktop")},
    {"label": "Documentos", "path": str(USER_HOME / "Documents")},
    {"label": "Descargas", "path": str(USER_HOME / "Downloads")},
    {"label": "Usuario", "path": str(USER_HOME)},
]


def _classify(path: Path, is_dir: bool) -> str:
    if is_dir:
        return "dir"
    ext = path.suffix.lower()
    if ext in CODE_EXTS:
        return "code"
    if ext in DOC_EXTS:
        return "doc"
    if ext in MEDIA_EXTS:
        return "media"
    return "other"


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024**3:
        return f"{size_bytes / (1024**2):.1f} MB"
    return f"{size_bytes / (1024**3):.2f} GB"


def build_fs_graph(
    root_path: Optional[str] = None,
    max_depth: int = 2,
    max_nodes: int = 260,
) -> Dict[str, Any]:
    root = Path(root_path).resolve() if root_path else DEFAULT_ROOT.resolve()
    if not root.exists() or not root.is_dir():
        root = DEFAULT_ROOT.resolve()

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, int]] = []
    id_counter = 0

    def add_node(p: Path, is_dir: bool, depth: int, parent_id: Optional[int]) -> int:
        nonlocal id_counter
        nid = id_counter
        id_counter += 1
        try:
            st = p.stat()
            size = 0 if is_dir else st.st_size
            modified = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        except Exception:
            size = 0
            modified = ""

        nodes.append(
            {
                "id": nid,
                "name": p.name or str(p),
                "path": str(p),
                "is_dir": is_dir,
                "category": "root" if depth == 0 else _classify(p, is_dir),
                "ext": "" if is_dir else p.suffix.lower(),
                "size": size,
                "size_str": "Carpeta" if is_dir else _format_size(size),
                "modified": modified,
                "depth": depth,
                "parent_id": parent_id,
            }
        )
        if parent_id is not None:
            edges.append({"source": parent_id, "target": nid})
        return nid

    root_id = add_node(root, True, 0, None)
    queue: List[tuple[Path, int, int]] = [(root, root_id, 0)]

    while queue and len(nodes) < max_nodes:
        current_dir, parent_id, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        try:
            entries = sorted(
                current_dir.iterdir(),
                key=lambda e: (not e.is_dir(), e.name.lower()),
            )
        except Exception:
            continue

        # Limit items per single folder so one giant folder doesn't starve siblings
        per_dir_limit = 45 if depth == 0 else 24
        count = 0
        for entry in entries:
            if len(nodes) >= max_nodes or count >= per_dir_limit:
                break
            name = entry.name
            if name in SKIP_DIRS or name.startswith("~$"):
                continue
            try:
                is_dir = entry.is_dir()
            except Exception:
                continue
            child_id = add_node(entry, is_dir, depth + 1, parent_id)
            count += 1
            if is_dir and depth + 1 < max_depth:
                queue.append((entry, child_id, depth + 1))

    parent_path = str(root.parent) if root.parent != root else None
    return {
        "root": str(root),
        "root_name": root.name or str(root),
        "parent": parent_path,
        "quick_roots": [q for q in QUICK_ROOTS if Path(q["path"]).exists()],
        "total_nodes": len(nodes),
        "nodes": nodes,
        "edges": edges,
    }


def read_file_preview(file_path: str, max_chars: int = 4500) -> Dict[str, Any]:
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return {"ok": False, "error": "Archivo no encontrado."}
    ext = p.suffix.lower()
    if ext not in PREVIEWABLE_EXTS and p.stat().st_size > 200_000:
        return {"ok": False, "previewable": False, "error": "Archivo binario o demasiado grande para vista previa."}
    try:
        content = p.read_text(encoding="utf-8", errors="replace")
        truncated = len(content) > max_chars
        return {
            "ok": True,
            "previewable": True,
            "name": p.name,
            "path": str(p),
            "content": content[:max_chars],
            "truncated": truncated,
        }
    except Exception as exc:
        return {"ok": False, "previewable": False, "error": str(exc)}


def open_in_os(target_path: str) -> Dict[str, Any]:
    p = Path(target_path)
    if not p.exists():
        return {"ok": False, "error": "Ruta no encontrada."}
    try:
        os.startfile(str(p))
        return {"ok": True, "path": str(p)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def search_files(query: str, root_path: Optional[str] = None, max_results: int = 25) -> List[Dict[str, Any]]:
    q = query.strip().lower()
    if not q:
        return []
    root = Path(root_path).resolve() if root_path else DEFAULT_ROOT.resolve()
    if not root.exists():
        root = USER_HOME
    results: List[Dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for d in dirnames:
            if q in d.lower():
                full = Path(dirpath) / d
                results.append({"name": d, "path": str(full), "is_dir": True, "category": "dir"})
                if len(results) >= max_results:
                    return results
        for f in filenames:
            if q in f.lower():
                full = Path(dirpath) / f
                results.append({"name": f, "path": str(full), "is_dir": False, "category": _classify(full, False)})
                if len(results) >= max_results:
                    return results
    return results


def resolve_folder_path(folder_query: str, current_root: Optional[str] = None) -> Optional[str]:
    q = folder_query.strip().lower()
    if not q:
        return None

    aliases = {
        "inicio": DEFAULT_ROOT,
        "principal": DEFAULT_ROOT,
        "escritorio": USER_HOME / "Desktop",
        "desktop": USER_HOME / "Desktop",
        "documentos": USER_HOME / "Documents",
        "documents": USER_HOME / "Documents",
        "descargas": USER_HOME / "Downloads",
        "downloads": USER_HOME / "Downloads",
        "usuario": USER_HOME,
        "home": USER_HOME,
    }
    if q in aliases and aliases[q].exists():
        return str(aliases[q].resolve())

    direct = Path(folder_query.strip())
    if direct.exists() and direct.is_dir():
        return str(direct.resolve())

    # 1. Check direct subfolders of current_root
    search_bases = []
    if current_root and Path(current_root).exists():
        search_bases.append(Path(current_root))
    if DEFAULT_ROOT.exists():
        search_bases.append(DEFAULT_ROOT)

    for base in search_bases:
        try:
            for entry in base.iterdir():
                if entry.is_dir() and entry.name.lower() == q:
                    return str(entry.resolve())
        except Exception:
            pass

    for base in search_bases:
        try:
            for entry in base.iterdir():
                if entry.is_dir() and q in entry.name.lower():
                    return str(entry.resolve())
        except Exception:
            pass

    # 2. Fuzzy match against aliases and direct subfolders of current_root / DEFAULT_ROOT
    alias_keys = list(aliases.keys())
    close_alias = difflib.get_close_matches(q, alias_keys, n=1, cutoff=0.55)
    if close_alias and aliases[close_alias[0]].exists():
        return str(aliases[close_alias[0]].resolve())

    candidates: Dict[str, Path] = {}
    for base in search_bases:
        try:
            for entry in base.iterdir():
                if entry.is_dir() and entry.name not in SKIP_DIRS:
                    candidates[entry.name.lower()] = entry
        except Exception:
            pass
    if candidates:
        close_dir = difflib.get_close_matches(q, list(candidates.keys()), n=1, cutoff=0.55)
        if close_dir:
            return str(candidates[close_dir[0]].resolve())

    # 3. Recursive search in DEFAULT_ROOT / USER_HOME Desktop / Documents
    for base in [DEFAULT_ROOT, USER_HOME / "Desktop", USER_HOME / "Documents"]:
        if not base.exists():
            continue
        hits = search_files(folder_query, str(base), max_results=15)
        for h in hits:
            if h["is_dir"]:
                return str(Path(h["path"]).resolve())

    return None
    return results


def resolve_folder_path(folder_query: str, current_root: Optional[str] = None) -> Optional[str]:
    q = folder_query.strip().lower()
    if not q:
        return None

    aliases = {
        "inicio": DEFAULT_ROOT,
        "principal": DEFAULT_ROOT,
        "escritorio": USER_HOME / "Desktop",
        "desktop": USER_HOME / "Desktop",
        "documentos": USER_HOME / "Documents",
        "documents": USER_HOME / "Documents",
        "descargas": USER_HOME / "Downloads",
        "downloads": USER_HOME / "Downloads",
        "usuario": USER_HOME,
        "home": USER_HOME,
    }
    if q in aliases and aliases[q].exists():
        return str(aliases[q].resolve())

    direct = Path(folder_query.strip())
    if direct.exists() and direct.is_dir():
        return str(direct.resolve())

    # 1. Check direct subfolders of current_root
    search_bases = []
    if current_root and Path(current_root).exists():
        search_bases.append(Path(current_root))
    if DEFAULT_ROOT.exists():
        search_bases.append(DEFAULT_ROOT)

    for base in search_bases:
        try:
            for entry in base.iterdir():
                if entry.is_dir() and entry.name.lower() == q:
                    return str(entry.resolve())
        except Exception:
            pass

    for base in search_bases:
        try:
            for entry in base.iterdir():
                if entry.is_dir() and q in entry.name.lower():
                    return str(entry.resolve())
        except Exception:
            pass

    # 2. Fuzzy match against aliases and direct subfolders of current_root / DEFAULT_ROOT
    alias_keys = list(aliases.keys())
    close_alias = difflib.get_close_matches(q, alias_keys, n=1, cutoff=0.55)
    if close_alias and aliases[close_alias[0]].exists():
        return str(aliases[close_alias[0]].resolve())

    candidates: Dict[str, Path] = {}
    for base in search_bases:
        try:
            for entry in base.iterdir():
                if entry.is_dir() and entry.name not in SKIP_DIRS:
                    candidates[entry.name.lower()] = entry
        except Exception:
            pass
    if candidates:
        close_dir = difflib.get_close_matches(q, list(candidates.keys()), n=1, cutoff=0.55)
        if close_dir:
            return str(candidates[close_dir[0]].resolve())

    # 3. Recursive search in DEFAULT_ROOT / USER_HOME Desktop / Documents
    for base in [DEFAULT_ROOT, USER_HOME / "Desktop", USER_HOME / "Documents"]:
        if not base.exists():
            continue
        hits = search_files(folder_query, str(base), max_results=15)
        for h in hits:
            if h["is_dir"]:
                return str(Path(h["path"]).resolve())

    return None
