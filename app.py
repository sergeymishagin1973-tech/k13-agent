# -*- coding: utf-8 -*-
"""
K13 — агент разбора отзывов клиентов (Streamlit).

Как работает:
  загрузил csv/xlsx с отзывами → код чистит данные, прогоняет 10 проверок,
  размечает темы и считает приоритеты → собирает «пакет фактов» →
  LLM пишет разбор словами (числа не выдумывает) → можно задать вопрос.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

import analyzer
import llm

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demo"
ICON = {"OK": "✅", "WARN": "⚠️", "FAIL": "❌"}

st.set_page_config(page_title="K13 — агент разбора отзывов", page_icon="💬", layout="wide")


# ------------------------------------------------------------------ настройки

def _secret(name: str):
    """Секрет из Streamlit Cloud, а если нет — переменная окружения."""
    try:
        v = st.secrets.get(name)
        if v:
            return v
    except Exception:
        pass
    return os.getenv(name)


def _llm_settings():
    key = _secret("GIGACHAT_KEY")
    ollama = _secret("OLLAMA_URL")
    model = _secret("GIGACHAT_MODEL") or "GigaChat"
    return key, ollama, model


@st.cache_data(show_spinner="Читаю отзывы и считаю темы…")
def analyze_bytes(data: bytes, name: str) -> dict:
    return analyzer.analyze_reviews(data, name)


def _table(df: pd.DataFrame):
    """Совместимость: в новых Streamlit width='stretch', в старых use_container_width."""
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ сайдбар

key, ollama, model = _llm_settings()
mode = llm.llm_ready(key, ollama)

with st.sidebar:
    st.header("Отзывы K13")
    up = st.file_uploader("Загрузите файл с отзывами (CSV или XLSX)", type=["csv", "xlsx"])
    demo = st.button("▶ Разобрать демо-отзывы")
    st.divider()
    if mode == "gigachat":
        st.success(f"LLM: GigaChat API · {model}")
    elif mode == "ollama":
        st.success(f"LLM: Ollama · {ollama}")
    else:
        st.warning("LLM не подключён — покажу проверки и факты, без текста")


# ------------------------------------------------------------------ загрузка

def _load(data: bytes, src: str):
    """Разобрать файл. Если не получилось — понятное сообщение, а не красная ошибка."""
    try:
        st.session_state["res"] = analyze_bytes(data, src)
        st.session_state["src"] = src
        st.session_state.pop("analysis", None)
        st.session_state.pop("err", None)
        st.session_state["chat"] = []
    except Exception as e:  # noqa: BLE001
        st.session_state.pop("res", None)
        st.session_state["err"] = (
            f"Не получилось разобрать файл «{src}». Нужен CSV или XLSX с отзывами: "
            f"колонка с текстом («текст» / «отзыв» / «комментарий»), по желанию — "
            f"id, дата, источник, категория, оценка. Подробность: {type(e).__name__}: {e}")


if up is not None:
    _load(up.getvalue(), up.name)
elif demo:
    demo_files = sorted(DEMO_DIR.glob("*.csv")) if DEMO_DIR.exists() else []
    if demo_files:
        _load(demo_files[0].read_bytes(), "демо-отзывы")
    else:
        st.session_state["err"] = ("Демо-файл не найден. Загрузите файл с отзывами вручную "
                                   "или верните папку demo в репозиторий.")

if st.session_state.get("err"):
    st.error(st.session_state["err"])

res = st.session_state.get("res")

if not res:
    st.title("K13 — агент разбора отзывов клиентов")
    st.write("Загрузите файл с отзывами слева — или нажмите «▶ Разобрать демо-отзывы».")
    st.caption("Код читает отзывы, чистит данные, размечает темы и считает приоритеты. "
               "LLM объясняет цифры словами.")
    st.stop()

facts = res["facts"]
total = facts["total"]
lv = facts["check_levels"]

# ------------------------------------------------------------------ верхние цифры

c1, c2, c3, c4 = st.columns(4)
c1.metric("Отзывов после чистки", total["n"],
          delta=f"из {facts['rows_in']} в файле", delta_color="off")
c2.metric("Средняя оценка", f"{total['mean']:.2f} из 5" if total["mean"] is not None else "—")
c3.metric("NPS", f"{total['nps']:+d}")
c4.metric("Темы покрывают", f"{facts['coverage_pct']}%")
st.caption(f"Проверки: ✅ {lv.get('OK', 0)} · ⚠️ {lv.get('WARN', 0)} · ❌ {lv.get('FAIL', 0)}"
           f" · файл: {st.session_state.get('src', '')}")

tab_summary, tab_checks, tab_explain, tab_ask, tab_facts = st.tabs(
    ["📊 Сводка", "✅ Проверки", "🧠 Разбор", "💬 Спросить", "📄 Факты"])

# ------------------------------------------------------------------ вкладка 1: сводка

with tab_summary:
    st.subheader("Темы по приоритету")
    st.caption("Приоритет = упоминаний × доля негатива / 100. Чем выше — тем раньше чинить.")
    th_rows = [{
        "Тема": t["name"],
        "Упоминаний": t["mentions"],
        "Ср. оценка": t["mean"],
        "Негатив, %": t["neg_share"],
        "Приоритет": t["priority"],
    } for t in facts["themes"]]
    _table(pd.DataFrame(th_rows))

    st.subheader("Категории")
    cat_rows = [{
        "Категория": c["name"], "Отзывов": c["n"], "Ср. оценка": c["mean"],
        "Негатив, %": c["neg_share"],
        "Главные темы": ", ".join(f"{n} ({p})" for n, p, _ in c["top"]),
    } for c in facts["categories"]]
    _table(pd.DataFrame(cat_rows))

    st.subheader("Источники")
    _table(pd.DataFrame([{
        "Источник": s["name"], "Отзывов": s["n"], "Ср. оценка": s["mean"], "Негатив, %": s["neg_share"],
    } for s in facts["sources"]]))

# ------------------------------------------------------------------ вкладка 2: проверки

with tab_checks:
    st.subheader("10 проверок качества данных")
    rows = [{"№": c.n, "Проверка": c.name,
             "Статус": f"{ICON[c.level]} {c.level}",
             "Что нашли": c.detail} for c in res["checks"]]
    _table(pd.DataFrame(rows))
    st.caption("Проверки считает код — LLM в них не участвует.")

# ------------------------------------------------------------------ вкладка 3: разбор

with tab_explain:
    st.subheader("Что говорят отзывы")
    if mode is None:
        st.info("LLM не подключён. Добавьте секрет GIGACHAT_KEY (или OLLAMA_URL) — "
                "и здесь появится разбор словами. Пока смотрите вкладку «Факты».")
    else:
        if st.button("🧠 Объяснить отзывы", key="btn_explain"):
            with st.spinner("Пишу разбор…"):
                try:
                    st.session_state["analysis"] = llm.ask(
                        llm.SYSTEM_ANALYST, res["fact_text"],
                        gigachat_key=key, ollama_url=ollama, model=model)
                except llm.LLMError as e:
                    st.error(f"LLM не ответил: {e}")
        if st.session_state.get("analysis"):
            st.markdown(st.session_state["analysis"])
            st.caption("Текст написан LLM по «пакету фактов». Числа — из кода.")

# ------------------------------------------------------------------ вкладка 4: спросить

with tab_ask:
    st.subheader("Спросить отзывы")
    if mode is None:
        st.info("Для вопросов нужен LLM: добавьте секрет GIGACHAT_KEY.")
    else:
        for q, a in st.session_state.get("chat", []):
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                st.markdown(a)

        q = st.chat_input("Например: какие темы дают больше всего негатива?")
        if q:
            history = st.session_state.get("chat", [])
            ctx = "\n".join(f"- Вопрос: {qq}\n  Ответ: {aa}" for qq, aa in history[-3:])
            user = f"ПАКЕТ ФАКТОВ:\n{res['fact_text']}\n"
            if ctx:
                user += f"\nПРЕДЫДУЩИЕ ВОПРОСЫ:\n{ctx}\n"
            user += f"\nВОПРОС: {q}"
            with st.spinner("Думаю…"):
                try:
                    a = llm.ask(llm.SYSTEM_CHAT, user,
                                gigachat_key=key, ollama_url=ollama, model=model)
                except llm.LLMError as e:
                    a = f"LLM не ответил: {e}"
            history.append((q, a))
            st.session_state["chat"] = history
            st.rerun()

# ------------------------------------------------------------------ вкладка 5: факты

with tab_facts:
    st.subheader("Пакет фактов — то, что видит LLM")
    st.code(res["fact_text"], language="markdown")
    st.download_button("⬇️ Скачать пакет фактов (.md)",
                       res["fact_text"].encode("utf-8"),
                       file_name="K13_факты.md", mime="text/markdown")
