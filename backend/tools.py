import datetime
import os
import subprocess
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import psutil

from .fs_graph import DEFAULT_ROOT, build_fs_graph, open_in_os, resolve_folder_path, search_files

_UI_EVENT_CALLBACK: Optional[Callable[[dict], None]] = None
_CURRENT_FS_ROOT: str = str(DEFAULT_ROOT)


def set_ui_bridge(callback: Callable[[dict], None]) -> None:
    global _UI_EVENT_CALLBACK
    _UI_EVENT_CALLBACK = callback


def set_current_fs_root(path: str) -> None:
    global _CURRENT_FS_ROOT
    _CURRENT_FS_ROOT = path


def get_current_fs_root() -> str:
    return _CURRENT_FS_ROOT


def _emit_ui(payload: dict) -> None:
    if _UI_EVENT_CALLBACK is not None:
        _UI_EVENT_CALLBACK(payload)


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Obtiene la hora y fecha actual del sistema.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Obtiene el uso actual de CPU, memoria RAM y batería de la computadora.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_website",
            "description": "Abre un sitio web en el navegador predeterminado.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL completa a abrir, por ejemplo https://www.youtube.com",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_application",
            "description": "Abre una aplicación común en Windows (notepad, calc, explorer, cmd, vscode, chrome).",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Nombre de la aplicación: notepad, calc, explorer, cmd, vscode o chrome.",
                    }
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_pc_files",
            "description": "Busca archivos o carpetas en la computadora del usuario por nombre.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Nombre o parte del nombre del archivo o carpeta a buscar.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_pc_folder",
            "description": "Lista las carpetas y archivos dentro de una ruta de la computadora.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Ruta opcional de la carpeta (si se omite, lista la carpeta principal del usuario).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate_neural_folder",
            "description": "Entra a una carpeta en la red neuronal 3D para mostrar únicamente los archivos y subcarpetas de esa carpeta.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder_name": {
                        "type": "string",
                        "description": "Nombre o ruta de la carpeta a la que se desea entrar (ej. JARVIS, meta_bot, Documentos, Descargas, backend).",
                    }
                },
                "required": ["folder_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "go_up_neural_folder",
            "description": "Sube a la carpeta padre o anterior en la red neuronal 3D.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "focus_neural_file",
            "description": "Busca y resalta un archivo en la red neuronal 3D y abre su vista previa en el inspector.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_name": {
                        "type": "string",
                        "description": "Nombre o parte del nombre del archivo a mostrar.",
                    }
                },
                "required": ["file_name"],
            },
        },
    },
]


def get_system_telemetry() -> Dict[str, Any]:
    cpu = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    battery = psutil.sensors_battery()
    return {
        "cpu": round(cpu, 1),
        "ram_percent": round(mem.percent, 1),
        "ram_used_gb": round(mem.used / (1024**3), 1),
        "ram_total_gb": round(mem.total / (1024**3), 1),
        "battery": round(battery.percent, 0) if battery else None,
        "plugged": battery.power_plugged if battery else None,
    }


def execute_tool(name: str, arguments: Dict[str, Any]) -> str:
    try:
        if name == "get_current_time":
            now = datetime.datetime.now()
            return f"Fecha actual: {now.strftime('%d/%m/%Y')}, hora actual: {now.strftime('%H:%M:%S')}."

        if name == "get_system_status":
            t = get_system_telemetry()
            bat_str = f", batería al {int(t['battery'])}%" if t["battery"] is not None else ""
            return (
                f"CPU al {t['cpu']}%, memoria RAM al {t['ram_percent']}% "
                f"({t['ram_used_gb']} de {t['ram_total_gb']} GB){bat_str}."
            )

        if name == "open_website":
            url = str(arguments.get("url", "")).strip()
            if url and not url.startswith(("http://", "https://")):
                url = "https://" + url
            if url:
                webbrowser.open(url)
                return f"Sitio web abierto: {url}"
            return "No se proporcionó una URL válida."

        if name == "open_application":
            app = str(arguments.get("app_name", "")).strip().lower()
            app_map = {
                "notepad": ["notepad.exe"],
                "bloc de notas": ["notepad.exe"],
                "calc": ["calc.exe"],
                "calculadora": ["calc.exe"],
                "explorer": ["explorer.exe"],
                "archivos": ["explorer.exe"],
                "cmd": ["cmd.exe"],
                "terminal": ["wt.exe"],
                "vscode": ["code"],
                "chrome": ["cmd", "/c", "start", "chrome"],
            }
            cmd = app_map.get(app)
            if cmd:
                subprocess.Popen(cmd, shell=False)
                return f"Aplicación iniciada: {app}"
            return f"Aplicación no reconocida: {app}"

        if name == "search_pc_files":
            query = str(arguments.get("query", "")).strip()
            hits = search_files(query, str(DEFAULT_ROOT), max_results=10)
            if not hits:
                return f"No encontré archivos ni carpetas que coincidan con '{query}'."
            lines = [f"- {h['name']} ({'carpeta' if h['is_dir'] else 'archivo'}): {h['path']}" for h in hits]
            return "Resultados encontrados:\n" + "\n".join(lines)

        if name == "list_pc_folder":
            folder = str(arguments.get("path", "")).strip() or _CURRENT_FS_ROOT
            g = build_fs_graph(folder, max_depth=1, max_nodes=30)
            items = [n["name"] + ("/" if n["is_dir"] else "") for n in g["nodes"][1:]]
            return f"Contenido de {g['root']} ({len(items)} elementos): " + ", ".join(items[:25])

        if name == "navigate_neural_folder":
            folder_name = str(arguments.get("folder_name", "")).strip()
            target = resolve_folder_path(folder_name, _CURRENT_FS_ROOT)
            if not target:
                return f"No encontré la carpeta '{folder_name}'."
            set_current_fs_root(target)
            _emit_ui({"type": "ui_navigate", "path": target})
            g = build_fs_graph(target, max_depth=1, max_nodes=40)
            items = [n["name"] for n in g["nodes"][1:]]
            return f"Entré a la carpeta {Path(target).name} en la red neuronal. Contiene {len(items)} elementos: " + ", ".join(items[:15])

        if name == "go_up_neural_folder":
            curr = Path(_CURRENT_FS_ROOT)
            parent = curr.parent if curr.parent != curr else curr
            target = str(parent)
            set_current_fs_root(target)
            _emit_ui({"type": "ui_navigate", "path": target})
            return f"Subí a la carpeta {parent.name or target} en la red neuronal."

        if name == "focus_neural_file":
            file_name = str(arguments.get("file_name", "")).strip()
            hits = search_files(file_name, _CURRENT_FS_ROOT, max_results=5)
            if not hits:
                hits = search_files(file_name, str(DEFAULT_ROOT), max_results=5)
            file_hit = next((h for h in hits if not h["is_dir"]), None)
            if not file_hit:
                return f"No encontré ningún archivo llamado '{file_name}'."
            parent_dir = str(Path(file_hit["path"]).parent)
            set_current_fs_root(parent_dir)
            _emit_ui({"type": "ui_inspect", "path": file_hit["path"], "parent": parent_dir, "name": file_hit["name"]})
            return f"Mostrando el archivo {file_hit['name']} en el inspector de la red neuronal."

        return f"Herramienta desconocida: {name}"
    except Exception as exc:
        return f"Error al ejecutar herramienta {name}: {exc}"
