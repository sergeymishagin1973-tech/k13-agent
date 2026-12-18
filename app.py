# -*- coding: utf-8 -*-
"""
K13 — агент разбора отзывов клиентов (Streamlit).

Как работает:
  загрузил csv/xlsx с отзывами → код чистит данные, прогоняет 10 проверок,
  размечает темы и считает приоритеты → собирает «пакет фактов» →
  LLM пишет разбор словами (числа не выдумывает) → можно задать вопрос.
"""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path

import pandas as pd
import streamlit as st

try:  # altair идёт в комплекте со streamlit — но подстрахуемся
    import altair as alt
except Exception:  # pragma: no cover
    alt = None

import analyzer
import llm

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demo"
ICON = {"OK": "✅", "WARN": "⚠️", "FAIL": "❌"}
DEMO_NAME = "демо-отзывы"
C_OK, C_MID, C_BAD = "#2e7d32", "#9e9e9e", "#c62828"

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


def _show_chart(obj):
    """Показать график Altair (или запасной вариант — таблицу-столбики)."""
    if obj is None:
        return
    if isinstance(obj, pd.DataFrame):
        st.bar_chart(obj.set_index(obj.columns[0]))
        return
    try:
        params = inspect.signature(st.altair_chart).parameters
        if "width" in params:
            st.altair_chart(obj, width="stretch")
        else:
            st.altair_chart(obj, use_container_width=True)
    except Exception:  # noqa: BLE001 — график не должен ломать страницу
        st.caption("Не получилось нарисовать график — смотрите таблицу ниже.")


# ------------------------------------------------------------------ графики

def _themes_chart(themes: list[dict]):
    """Горизонтальные столбики: приоритет темы (чем длиннее — тем раньше чинить)."""
    rows = [{
        "Тема": t["name"], "Приоритет": t["priority"], "Упоминаний": t["mentions"],
        "Негатив %": t["neg_share"], "Средняя оценка": t["mean"],
    } for t in themes]
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    if alt is None:
        return df[["Тема", "Приоритет"]]
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Приоритет:Q", title="Приоритет = упоминаний × доля негатива / 100"),
            y=alt.Y("Тема:N", sort="-x", title=None),
            color=alt.Color("Приоритет:Q", scale=alt.Scale(scheme="greens"), legend=None),
            tooltip=["Тема", "Приоритет", "Упоминаний", "Негатив %", "Средняя оценка"],
        )
        .properties(height=max(280, 26 * len(df)), title="Темы по приоритету")
    )


def _tone_chart(total: dict):
    """Кольцо: сколько отзывов позитивных, нейтральных и негативных."""
    df = pd.DataFrame([
        {"Тон": "Позитив (4–5)", "Отзывов": total.get("positive", 0)},
        {"Тон": "Нейтрально (3)", "Отзывов": total.get("neutral", 0)},
        {"Тон": "Негатив (1–2)", "Отзывов": total.get("negative", 0)},
    ])
    if df["Отзывов"].sum() == 0:
        return None
    df["Доля %"] = (df["Отзывов"] / df["Отзывов"].sum() * 100).round(1)
    if alt is None:
        return df[["Тон", "Отзывов"]]
    return (
        alt.Chart(df)
        .mark_arc(innerRadius=55, outerRadius=100)
        .encode(
            theta=alt.Theta("Отзывов:Q"),
            color=alt.Color(
                "Тон:N",
                scale=alt.Scale(
                    domain=["Позитив (4–5)", "Нейтрально (3)", "Негатив (1–2)"],
                    range=[C_OK, C_MID, C_BAD],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Тон", "Отзывов", "Доля %"],
        )
        .properties(height=300, title="Тон отзывов")
    )


def _ratings_chart(total: dict):
    """Столбики: сколько отзывов с каждой оценкой — от 1★ до 5★."""
    dist = total.get("dist") or {}
    if not dist:
        return None
    items = sorted(((int(k), v) for k, v in dist.items()), key=lambda x: x[0])
    df = pd.DataFrame([{"Оценка": f"{k}★", "Отзывов": v} for k, v in items])
    if alt is None:
        return df
    colors = ["#c62828", "#e57373", "#9e9e9e", "#81c784", "#2e7d32"]
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Оценка:N", title="Оценка", sort=[f"{k}★" for k, _ in items]),
            y=alt.Y("Отзывов:Q", title="Отзывов"),
            color=alt.Color(
                "Оценка:N",
                scale=alt.Scale(domain=[f"{k}★" for k, _ in items], range=colors[: len(items)]),
                legend=None,
            ),
            tooltip=["Оценка", "Отзывов"],
        )
        .properties(height=270, title="Распределение оценок")
    )


def _months_mean_chart(months: list[dict]):
    """Линия: как менялась средняя оценка по месяцам."""
    if not months:
        return None
    df = pd.DataFrame(months).rename(columns={"month": "Месяц", "n": "Отзывов", "mean": "Средняя оценка"})
    order = list(df["Месяц"])
    df = df.dropna(subset=["Средняя оценка"])
    if df.empty:
        return None
    if alt is None:
        return df[["Месяц", "Средняя оценка"]]
    return (
        alt.Chart(df)
        .mark_line(point=True, color="#1565c0", strokeWidth=2)
        .encode(
            x=alt.X("Месяц:N", sort=order, title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("Средняя оценка:Q", scale=alt.Scale(domain=[1, 5]), title="Средняя оценка"),
            tooltip=["Месяц", "Средняя оценка", "Отзывов"],
        )
        .properties(height=270, title="Средняя оценка по месяцам")
    )


def _months_count_chart(months: list[dict]):
    """Столбики: сколько отзывов пришло в каждом месяце."""
    if not months:
        return None
    df = pd.DataFrame(months).rename(columns={"month": "Месяц", "n": "Отзывов"})
    if alt is None:
        return df[["Месяц", "Отзывов"]]
    return (
        alt.Chart(df)
        .mark_bar(color="#7b8fb5", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Месяц:N", sort=list(df["Месяц"]), title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("Отзывов:Q", title="Отзывов"),
            tooltip=["Месяц", "Отзывов"],
        )
        .properties(height=220, title="Сколько отзывов пришло в каждом месяце")
    )


# ------------------------------------------------------------------ сайдбар

key, ollama, model = _llm_settings()
mode = llm.llm_ready(key, ollama)

if "up_key" not in st.session_state:
    st.session_state["up_key"] = 0

with st.sidebar:
    st.header("Отзывы K13")
    up = st.file_uploader(
        "Загрузите файл с отзывами (CSV или XLSX)", type=["csv", "xlsx"],
        key=f"uploader_{st.session_state['up_key']}",
    )
    if up is not None:
        st.caption(f"Загружен файл: **{up.name}** — он главнее демо.")
        if st.button("🗑 Убрать загруженный файл и вернуться к демо"):
            st.session_state["up_key"] += 1
            st.session_state["pending_demo"] = True
            st.rerun()
    demo = st.button("▶ Разобрать демо-отзывы")
    st.divider()
    if mode == "gigachat":
        st.success(f"LLM: GigaChat API · {model}")
    elif mode == "ollama":
        st.success(f"LLM: Ollama · {ollama}")
    else:
        st.warning("LLM не подключён — покажу проверки и факты, без текста")
    if st.session_state.get("res"):
        cur = st.session_state.get("src", "")
        st.caption(f"Сейчас разобран: {'демо-файл' if cur == DEMO_NAME else 'ваш файл'} — {cur}")


# ------------------------------------------------------------------ загрузка

def _load(data: bytes, src: str):
    """Разобрать файл. Если не получилось — понятное сообщение, а не красная ошибка.

    Повторный запуск с тем же файлом ничего не сбрасывает: чат и разбор остаются.
    """
    sig = hashlib.sha1(data).hexdigest() + "|" + src
    if st.session_state.get("sig") == sig and st.session_state.get("res") is not None:
        return
    try:
        st.session_state["res"] = analyze_bytes(data, src)
        st.session_state["src"] = src
        st.session_state["sig"] = sig
        st.session_state.pop("analysis", None)
        st.session_state.pop("err", None)
        st.session_state["chat"] = []
    except Exception as e:  # noqa: BLE001
        st.session_state.pop("res", None)
        st.session_state.pop("sig", None)
        st.session_state["err"] = (
            f"Не получилось разобрать файл «{src}». Нужен CSV или XLSX с отзывами: "
            f"колонка с текстом («текст» / «отзыв» / «комментарий»), по желанию — "
            f"id, дата, источник, категория, оценка. Подробность: {type(e).__name__}: {e}")


pending_demo = st.session_state.pop("pending_demo", False)
if up is not None:
    _load(up.getvalue(), up.name)
elif pending_demo or demo:
    demo_files = sorted(DEMO_DIR.glob("*.csv")) if DEMO_DIR.exists() else []
    if demo_files:
        _load(demo_files[0].read_bytes(), DEMO_NAME)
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
src_now = st.session_state.get("src", "")

# ------------------------------------------------------------------ верхние цифры

c1, c2, c3, c4 = st.columns(4)
c1.metric("Отзывов после чистки", total["n"],
          delta=f"из {facts['rows_in']} в файле", delta_color="off")
c2.metric("Средняя оценка", f"{total['mean']:.2f} из 5" if total["mean"] is not None else "—")
c3.metric("NPS", f"{total['nps']:+d}")
c4.metric("Темы покрывают", f"{facts['coverage_pct']}%")
st.caption(f"Проверки: ✅ {lv.get('OK', 0)} · ⚠️ {lv.get('WARN', 0)} · ❌ {lv.get('FAIL', 0)}"
           f" · файл: {src_now} ({'демо' if src_now == DEMO_NAME else 'ваш файл'})")

tab_summary, tab_checks, tab_explain, tab_ask, tab_facts = st.tabs(
    ["📊 Сводка", "✅ Проверки", "🧠 Разбор", "💬 Спросить", "📄 Факты"])

# ------------------------------------------------------------------ вкладка 1: сводка

with tab_summary:
    st.subheader("Графики")
    g_left, g_right = st.columns([1.5, 1])
    with g_left:
        _show_chart(_themes_chart(facts["themes"]))
    with g_right:
        _show_chart(_tone_chart(total))
        if total.get("n"):
            st.caption(f"Позитив {total.get('positive_pct', 0)}% · нейтрально "
                       f"{total.get('neutral_pct', 0)}% · негатив {total.get('negative_pct', 0)}%")

    g1, g2 = st.columns(2)
    with g1:
        _show_chart(_ratings_chart(total))
    with g2:
        m_chart = _months_mean_chart(facts.get("months") or [])
        if m_chart is None:
            st.info("В файле нет дат — график по месяцам не построить.")
        else:
            _show_chart(m_chart)

    if facts.get("months"):
        _show_chart(_months_count_chart(facts["months"]))

    st.divider()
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
