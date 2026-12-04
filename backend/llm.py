import json
import re
from typing import AsyncGenerator, Dict, List, Optional

import httpx

from .config import DEFAULT_OLLAMA_MODEL, OLLAMA_BASE_URL, SYSTEM_PROMPT
from .tools import TOOL_DEFINITIONS, execute_tool


class OllamaBrain:
    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL):
        self.model = model
        self.history: List[Dict] = []
        self.max_history_messages = 16

    async def list_models(self) -> List[str]:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    async def ensure_model_selected(self) -> str:
        models = await self.list_models()
        if models and self.model not in models:
            self.model = models[0]
        return self.model

    def clear_history(self) -> None:
        self.history.clear()

    def _trim_history(self) -> None:
        if len(self.history) > self.max_history_messages:
            self.history = self.history[-self.max_history_messages :]

    def _try_local_navigation_intent(self, user_text: str) -> Optional[str]:
        raw = user_text.strip()
        low = raw.lower()

        # 1. Go up / back to parent folder
        if re.search(r"\b(sube|subir|regresa|regresar|vuelve|volver|atr[aá]s|carpeta anterior|salir de)\b", low):
            if any(w in low for w in ("carpeta", "directorio", "atr", "regres", "sube", "subir", "vuelv")):
                return execute_tool("go_up_neural_folder", {})

        # 2. Inspect specific file
        m_file = re.search(
            r"(?:mu[eé]strame|abre|abrir|inspecciona|inspeccionar|ver|busca|buscar)\s+(?:el\s+)?archivo\s+[\"']?([^\n\"'?,!]+)[\"']?",
            low,
        )
        if m_file:
            target = m_file.group(1).strip(" .")
            if target:
                return execute_tool("focus_neural_file", {"file_name": target})

        # 3. Enter / open / view folder
        m_folder = re.search(
            r"(?:entra|entrar|ingresa|ingresar|accede|acceder|m[eé]tete|meterte|abre|abrir|ve|ir|cambia|cambiar|mu[eé]strame|mostrar|ense[nñ]ame)\s+(?:a\s+la\s+|a\s+los\s+|a\s+mi\s+|en\s+la\s+|a\s+|en\s+|al\s+|mis\s+|mi\s+|la\s+)?(?:carpeta\s+|directorio\s+)?(?:de\s+|llamada\s+)?[\"']?([a-zA-Z0-9áéíóúüñÁÉÍÓÚÜÑ_\-\.\\/: ]+)[\"']?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_folder:
            candidate = m_folder.group(1).strip(" .?,!")
            candidate = re.sub(
                r"\s+(?:por favor|en la red neuronal|en el mapa|de mi compu|de la compu)$",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip()
            app_or_web = {"chrome", "google", "youtube", "calculadora", "calc", "notepad", "bloc de notas", "vscode"}
            if candidate and candidate.lower() not in app_or_web:
                # Always return the real filesystem result (even if not found) so the LLM never hallucinates entering
                return execute_tool("navigate_neural_folder", {"folder_name": candidate})

        return None

    async def stream_response(self, user_text: str) -> AsyncGenerator[str, None]:
        await self.ensure_model_selected()
        self.history.append({"role": "user", "content": user_text})
        self._trim_history()

        # Deterministic real-time UI navigation before LLM (works with any Ollama model)
        nav_result = self._try_local_navigation_intent(user_text)
        if nav_result:
            self.history.append({"role": "assistant", "content": nav_result})
            self._trim_history()
            yield nav_result
            return

        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history

        # First pass: check if the model wants to call a local tool (non-streaming if tools supported, else fallback)
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": TOOL_DEFINITIONS,
            "stream": False,
            "options": {"temperature": 0.6},
        }

        assistant_full = ""
        used_tools = False

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    msg = data.get("message", {})
                    tool_calls = msg.get("tool_calls") or []
                    if tool_calls:
                        used_tools = True
                        messages.append(msg)
                        for call in tool_calls:
                            fn = call.get("function", {})
                            fn_name = fn.get("name", "")
                            fn_args = fn.get("arguments", {})
                            if isinstance(fn_args, str):
                                try:
                                    fn_args = json.loads(fn_args)
                                except Exception:
                                    fn_args = {}
                            result = execute_tool(fn_name, fn_args)
                            messages.append({"role": "tool", "content": result})
                    else:
                        content = msg.get("content", "").strip()
                        if content:
                            self.history.append({"role": "assistant", "content": content})
                            self._trim_history()
                            yield content
                            return
        except Exception:
            used_tools = False

        # Streaming pass (either after tool execution or if model doesn't support tools)
        stream_payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.6},
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=stream_payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        assistant_full += token
                        yield token
                    if chunk.get("done"):
                        break

        if assistant_full.strip():
            self.history.append({"role": "assistant", "content": assistant_full.strip()})
            self._trim_history()
