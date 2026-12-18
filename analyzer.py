# -*- coding: utf-8 -*-
"""
K13 — ядро агента разбора отзывов клиентов.

Что делает:
  1) читает файл с отзывами (CSV или XLSX) и сам находит колонки;
  2) чистит данные: пустой текст и только эмодзи, дубли, КАПС → норма;
  3) прогоняет 10 проверок качества данных (OK / WARN / FAIL);
  4) лемматизирует текст (pymorphy3) и размечает 11 тем по словарю основ;
  5) считает тональность по оценке, приоритеты тем, срезы по категориям и источникам;
  6) собирает «пакет фактов» — готовые числа и наблюдения для LLM.

LLM здесь не вызывается: все цифры считает только код.
"""
from __future__ import annotations

import io
import re
import warnings
from dataclasses import dataclass
from typing import Any

import pandas as pd

try:
    import pymorphy3
except Exception:  # pragma: no cover — библиотека необязательна для чтения файла
    pymorphy3 = None


# ------------------------------------------------------------------ настройки

COLUMN_ALIASES: dict[str, list[str]] = {
    "id": ["id", "ид", "№", "номер", "no", "n"],
    "date": ["дата", "date", "дата отзыва", "дата публикации"],
    "source": ["источник", "source", "канал", "площадка"],
    "category": ["категория", "category", "бизнес", "направление", "продукт", "категория бизнеса"],
    "rating": ["оценка", "рейтинг", "rating", "балл", "звезды", "оценка клиента"],
    "text": ["текст", "отзыв", "комментарий", "text", "текст отзыва", "сообщение"],
}

# 11 тем: название -> основы (тема срабатывает, если лемма начинается с основы)
THEMES: dict[str, list[str]] = {
    "Скорость и сроки": [
        "минут", "час", "опозд", "задерж", "долго", "ждать", "быстр",
        "срок", "расписан", "перенос", "сразу", "привезти", "приехать",
    ],
    "Качество продукта": [
        "вкусн", "еда", "пицц", "порци", "свеж", "горяч", "холодн",
        "товар", "брак", "царапин", "контент", "урок", "суп", "соус",
        "материал", "хорош",
    ],
    "Соответствие заказу": [
        "путать", "блюд", "цвет", "объём", "памят", "соответств",
        "описание", "ошибк", "перепутать",
    ],
    "Цена и скидки": [
        "цена", "дорог", "дешев", "скидк", "акци", "промокод", "рассрочк",
        "переплат", "деньг", "бесплатн", "недорог", "доставк", "выраст",
    ],
    "Упаковка и сохранность": [
        "упаковк", "коробк", "плотн", "пролить", "протечь", "поврежд",
        "помят", "вскрыт", "аккуратн",
    ],
    "Персонал и сервис": [
        "курьер", "вежлив", "груб", "менеджер", "преподавател", "куратор",
        "сотрудник", "молодец", "команд", "хамств", "приятн",
    ],
    "Поддержка и решение проблем": [
        "поддержк", "чат", "бот", "ответ", "возврат", "обмен", "гаранти",
        "жалоб", "претензи", "помог", "обещать", "вопрос", "оплат",
    ],
    "Приложение, сайт, платформа": [
        "приложени", "сайт", "интерфейс", "платформ", "фильтр", "статус",
        "адрес", "глючит", "падает", "оплата", "оформлени",
    ],
    "Ассортимент и наличие": [
        "ассортимент", "меню", "выбор", "наличи", "опци", "вегетариан", "разнообраз",
    ],
    "Обучение и практика": [
        "практик", "домашн", "задани", "проверк", "трудоустройств", "резюме",
        "сертификат", "вебинар", "курс", "глубин", "продвинут", "пробел", "знан", "учить",
    ],
    "Лояльность и рекомендации": [
        "рекоменд", "заказывать", "постоянн", "любим", "лучш", "спасибо",
        "доволен", "вернусь", "понравить",
    ],
}

STOP_WORDS = set(
    "и в во не что он на я с со как а то все всё она так его но да ты к у же вы за бы по "
    "только ее её мне было вот от меня еще ещё нет о из ему теперь когда даже ну вдруг ли если "
    "уже или ни при быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может "
    "они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под "
    "будет ж тогда кто этот того потому этого какой совсем ним здесь эту сказать всех никогда "
    "сегодня можно наконец два об другой хоть после над больше тот через эти нас про всего них "
    "какая много разве сказал три моя впрочем свою этой перед иногда лучше чуть том нельзя такой "
    "им более всегда конечно всю между это чтобы".split()
)

LETTERS = re.compile(r"[A-Za-zА-Яа-яЁё]")
CYR = re.compile(r"[А-Яа-яЁё]")
LAT = re.compile(r"[A-Za-z]")
WORD = re.compile(r"[а-яёa-z]+")

SENTIMENT = {"positive": "позитив", "neutral": "нейтрально", "negative": "негатив", "unknown": "без оценки"}


# ------------------------------------------------------------------ чтение

def _norm_col(name: Any) -> str:
    return re.sub(r"[\s_\-]+", "", str(name).strip().lower().replace("ё", "е"))


def _map_columns(df: pd.DataFrame) -> dict[str, str]:
    """Найти колонки по названиям. Возвращает {канон: исходное имя}."""
    found: dict[str, str] = {}
    cols = {_norm_col(c): c for c in df.columns}
    for canon, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            key = _norm_col(a)
            if key in cols and cols[key] not in found.values():
                found[canon] = cols[key]
                break
    if "text" not in found:
        raise ValueError(
            "В файле не нашёл колонку с текстом отзыва. Нужна колонка «текст» "
            "(подойдут «отзыв», «комментарий», «text»). Найдены колонки: "
            + ", ".join(map(str, df.columns))
        )
    return found


def _read_xlsx(data: bytes) -> pd.DataFrame:
    xls = pd.ExcelFile(io.BytesIO(data))
    return pd.read_excel(xls, sheet_name=xls.sheet_names[0])


def _read_bytes(data: bytes, filename: str = "") -> pd.DataFrame:
    low = (filename or "").lower()
    if low.endswith((".xlsx", ".xls")):
        return _read_xlsx(data)
    if low.endswith((".csv", ".txt")):
        last_err = None
        for enc in ("utf-8-sig", "utf-8", "cp1251"):
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python")
                if df is not None and len(df.columns) >= 1:
                    return df
            except Exception as e:  # noqa: BLE001
                last_err = e
        if last_err:
            raise ValueError(f"Не получилось прочитать CSV: {last_err}")
    # неизвестное расширение: пробуем xlsx, потом csv
    try:
        return _read_xlsx(data)
    except Exception:
        return _read_bytes(data, "file.csv")


def _to_rating(v: Any) -> float:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return float("nan")
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).replace(",", ".").replace(" ", "").replace("\xa0", "").strip()
    if s in ("", "—", "–", "-"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _parse_dates(raw) -> pd.Series:
    """Дата однозначно: сначала строгий «год-месяц-день», потом «день.месяц.год».

    Нужно, чтобы «2025-06-01» читалось как 1 июня 2025 на любой версии pandas:
    pandas 2.x с dayfirst=True читает такую строку как 6 января 2025.
    """
    s = pd.Series(raw, dtype="object")
    s = s.map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip())
    s = s.replace({"": None, "nan": None, "None": None})
    if s.notna().sum() == 0:
        return pd.Series(pd.NaT, index=s.index)
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.to_datetime(s, format=fmt, errors="coerce")
        if d.notna().sum() == s.notna().sum():
            return d
    for fmt in ("%d.%m.%Y", "%d.%m.%Y %H:%M", "%d/%m/%Y"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.to_datetime(s, format=fmt, errors="coerce")
        if d.notna().sum() == s.notna().sum():
            return d
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True)
        except (TypeError, ValueError):
            return pd.to_datetime(s, errors="coerce", dayfirst=True)


def _load_frame(df: pd.DataFrame) -> pd.DataFrame:
    mapping = _map_columns(df)
    out = pd.DataFrame(index=df.index)
    out["id"] = df[mapping["id"]] if "id" in mapping else (df.index + 1)
    out["date_raw"] = df[mapping["date"]] if "date" in mapping else None
    out["source"] = df[mapping["source"]].astype(str).str.strip() if "source" in mapping else ""
    out["category"] = df[mapping["category"]].astype(str).str.strip() if "category" in mapping else ""
    out["rating_raw"] = df[mapping["rating"]] if "rating" in mapping else None
    out["text"] = df[mapping["text"]]
    out["rating"] = out["rating_raw"].map(_to_rating)
    out["date"] = _parse_dates(out["date_raw"]) if "date" in mapping else pd.Series(pd.NaT, index=out.index)
    return out


# ------------------------------------------------------------------ проверки

@dataclass
class Check:
    n: int
    name: str
    level: str      # OK | WARN | FAIL
    detail: str


def _ids(df: pd.DataFrame, mask, limit: int = 8) -> str:
    ids = [str(x) for x in df.loc[mask, "id"].tolist()]
    if len(ids) > limit:
        return ", ".join(ids[:limit]) + f" … (+{len(ids) - limit})"
    return ", ".join(ids)


def run_checks(df: pd.DataFrame) -> list[Check]:
    checks: list[Check] = []
    n = len(df)

    checks.append(Check(
        1, "Файл прочитан",
        "OK",
        f"{n} строк, колонки: {', '.join(df.attrs.get('source_columns', [])) or 'найдены по названиям'}",
    ))

    # 2. пустые ячейки
    empties = {}
    for col, label in (("source", "источник"), ("category", "категория"), ("text", "текст"),
                       ("date_raw", "дата"), ("rating_raw", "оценка")):
        m = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if m.any():
            empties[f"{label}"] = (int(m.sum()), _ids(df, m))
    if empties:
        detail = "; ".join(f"{k}: {v[0]} (id {v[1]})" for k, v in empties.items())
        checks.append(Check(2, "Пустые ячейки", "WARN", f"пропуски — {detail}"))
    else:
        checks.append(Check(2, "Пустые ячейки", "OK", "пропусков нет"))

    # 3. оценки
    r = df["rating"]
    no_rating = r.isna()
    bad_rating = (~no_rating) & ((r < 1) | (r > 5) | (r % 1 != 0))
    if bad_rating.any():
        checks.append(Check(3, "Оценки в шкале 1–5", "FAIL",
                             f"вне шкалы: {int(bad_rating.sum())} (id {_ids(df, bad_rating)})"))
    elif no_rating.any():
        checks.append(Check(3, "Оценки в шкале 1–5", "WARN",
                             f"без оценки: {int(no_rating.sum())} (id {_ids(df, no_rating)}); "
                             f"остальные оценки — целые 1–5"))
    else:
        checks.append(Check(3, "Оценки в шкале 1–5", "OK", "все оценки — целые числа 1–5"))

    # 4. даты
    bad_date = df["date"].isna() & df["date_raw"].notna() & (df["date_raw"].astype(str).str.strip() != "")
    if bad_date.any():
        checks.append(Check(4, "Даты читаются", "WARN",
                             f"не разобрал: {int(bad_date.sum())} (id {_ids(df, bad_date)})"))
    elif df["date"].isna().all():
        checks.append(Check(4, "Даты читаются", "WARN", "колонки с датами нет или она пустая"))
    else:
        checks.append(Check(4, "Даты читаются", "OK",
                             f"период: {df['date'].min():%d.%m.%Y} — {df['date'].max():%d.%m.%Y}"))

    # 5. отзывы без букв
    no_letters = ~df["text"].fillna("").astype(str).str.contains(LETTERS)
    if no_letters.any():
        ids = _ids(df, no_letters)
        checks.append(Check(5, "Отзывы без букв", "WARN",
                             f"{int(no_letters.sum())} шт. (id {ids}): пустой текст или только эмодзи — удалены"))
    else:
        checks.append(Check(5, "Отзывы без букв", "OK", "у всех отзывов есть текст из букв"))

    # 6. дубликаты
    key = (df["text"].astype(str).str.lower()
           .str.replace(r"\s+", " ", regex=True).str.strip())
    dup = key.duplicated(keep="first")
    if dup.any():
        firsts = {}
        for i in df.index[dup]:
            j = key[key == key[i]].index[0]
            firsts[str(df.at[i, "id"])] = str(df.at[j, "id"])
        pairs = ", ".join(f"id {k} = id {v}" for k, v in firsts.items())
        checks.append(Check(6, "Полные дубликаты", "WARN",
                             f"{int(dup.sum())} повторов текста ({pairs}) — лишние удалены"))
    else:
        checks.append(Check(6, "Полные дубликаты", "OK", "повторов текста нет"))

    # 7. латиница
    lat = df["text"].fillna("").map(lambda t: len(LAT.findall(str(t))) > len(CYR.findall(str(t))))
    if lat.any():
        checks.append(Check(7, "Латинские буквы", "WARN",
                             f"не русскоязычных отзывов: {int(lat.sum())} (id {_ids(df, lat)}) — "
                             f"остаются в данных, но темы по ним не ищутся"))
    else:
        checks.append(Check(7, "Латинские буквы", "OK", "все отзывы на кириллице"))

    # 8. КАПС
    def _caps(t: str) -> bool:
        letters = re.sub(r"[^A-Za-zА-Яа-яЁё]", "", str(t))
        return len(letters) >= 4 and letters.isupper()
    caps = df["text"].map(_caps)
    if caps.any():
        checks.append(Check(8, "Текст капсом", "WARN",
                             f"{int(caps.sum())} отзыв(ов) (id {_ids(df, caps)}) — капс приведён к норме"))
    else:
        checks.append(Check(8, "Текст капсом", "OK", "капсом никто не пишет"))

    # 9. категории и источники
    cats = [c for c in df["category"].unique() if str(c).strip() not in ("", "nan")]
    srcs = [s for s in df["source"].unique() if str(s).strip() not in ("", "nan")]
    empty_cat = (df["category"].astype(str).str.strip().isin(["", "nan"])).sum()
    empty_src = (df["source"].astype(str).str.strip().isin(["", "nan"])).sum()
    if empty_cat or empty_src:
        checks.append(Check(9, "Категории и источники", "WARN",
                             f"пустых категорий: {int(empty_cat)}, пустых источников: {int(empty_src)}"))
    else:
        checks.append(Check(9, "Категории и источники", "OK",
                             f"категорий: {len(cats)} ({', '.join(map(str, cats))}); источников: {len(srcs)}"))

    return checks


# ------------------------------------------------------------------ лемматизация и темы

_MORPH = None
_LEMMA_CACHE: dict[str, str] = {}


def _morph():
    global _MORPH
    if _MORPH is None:
        if pymorphy3 is None:
            raise RuntimeError("Нужна библиотека pymorphy3: pip install pymorphy3")
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


def lemmas(text: str) -> list[str]:
    out = []
    for w in WORD.findall(str(text).lower()):
        if len(w) < 3:
            continue
        if w not in _LEMMA_CACHE:
            _LEMMA_CACHE[w] = _morph().parse(w)[0].normal_form
        n = _LEMMA_CACHE[w]
        if n in STOP_WORDS:
            continue
        out.append(n)
    return out


def theme_hits(lem: list[str]) -> list[str]:
    hits = []
    for theme, stems in THEMES.items():
        if any(l.startswith(s) for s in stems for l in lem):
            hits.append(theme)
    return hits


# ------------------------------------------------------------------ чистка

def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Чистка: убрать отзывы без букв и дубли, капс → норма."""
    log: dict[str, Any] = {"removed": [], "caps": [], "rows_in": len(df)}
    d = df.copy()
    d["text"] = (d["text"].fillna("").astype(str)
                 .str.replace(r"\s+", " ", regex=True).str.strip())

    # 1) без букв (пустой текст или только эмодзи)
    has_letters = d["text"].str.contains(LETTERS)
    for i in d.index[~has_letters]:
        t = d.at[i, "text"]
        reason = "пустой текст" if not t else "только эмодзи/знаки, без букв"
        log["removed"].append({"id": d.at[i, "id"], "reason": reason, "text": t})
    d = d[has_letters].copy()

    # 2) капс → норма (первая буква заглавная, остальное строчное)
    def _caps(t: str) -> bool:
        letters = re.sub(r"[^A-Za-zА-Яа-яЁё]", "", t)
        return len(letters) >= 4 and letters.isupper()

    caps_mask = d["text"].map(_caps)
    for i in d.index[caps_mask]:
        log["caps"].append({"id": d.at[i, "id"], "was": d.at[i, "text"]})
    d.loc[caps_mask, "text"] = d.loc[caps_mask, "text"].str.lower().str.capitalize()

    # 3) дубликаты (без учёта регистра и лишних пробелов)
    d["_key"] = (d["text"].str.lower()
                 .str.replace(r"\s+", " ", regex=True).str.strip())
    dup_mask = d["_key"].duplicated(keep="first")
    if dup_mask.any():
        for i in d.index[dup_mask]:
            first_i = d.index[d["_key"] == d.at[i, "_key"]][0]
            log["removed"].append({
                "id": d.at[i, "id"],
                "reason": f"дубль отзыва id {d.at[first_i, 'id']}",
                "text": d.at[i, "text"],
            })
    d = d[~dup_mask].drop(columns="_key").reset_index(drop=True)

    log["rows_out"] = len(d)
    return d, log


# ------------------------------------------------------------------ метрики

def _neg_share(sub: pd.DataFrame) -> float:
    """Доля негатива (1–2) от всех отзывов в срезе, % — как в отчёте K13."""
    if not len(sub):
        return 0.0
    r = sub["rating"].dropna()
    return float((r <= 2).sum()) / len(sub) * 100.0 if len(r) else 0.0


def _priority(mentions: int, neg_share: float) -> float:
    return round(mentions * neg_share / 100.0, 1)


def build_metrics(df: pd.DataFrame) -> dict:
    r = df["rating"]
    rated = r.dropna()
    n_rated = int(rated.size)
    pos = int((rated >= 4).sum())
    neu = int((rated == 3).sum())
    neg = int((rated <= 2).sum())
    nps = round((pos - neg) / n_rated * 100.0) if n_rated else 0

    total = {
        "n": int(len(df)),
        "n_rated": n_rated,
        "mean": round(float(rated.mean()), 2) if n_rated else None,
        "positive": pos, "neutral": neu, "negative": neg,
        "positive_pct": round(pos / n_rated * 100) if n_rated else 0,
        "neutral_pct": round(neu / n_rated * 100) if n_rated else 0,
        "negative_pct": round(neg / n_rated * 100) if n_rated else 0,
        "nps": nps,
        "dist": {int(k): int(v) for k, v in rated.astype(int).value_counts().sort_index().items()},
    }

    # темы
    themes = []
    for theme, stems in THEMES.items():
        mask = df["lem_theme"].map(lambda ts, th=theme: th in ts)
        sub = df[mask]
        rr = sub["rating"].dropna()
        shares = _neg_share(sub)
        themes.append({
            "name": theme,
            "mentions": int(len(sub)),
            "mean": round(float(rr.mean()), 2) if len(rr) else None,
            "neg_share": round(shares, 1),
            "neg_n": int((rr <= 2).sum()),
            "priority": _priority(len(sub), shares),
            "stems": len(stems),
        })
    themes.sort(key=lambda x: (-x["priority"], -x["mentions"]))
    covered = int(df["lem_theme"].map(len).gt(0).sum())

    # категории
    categories = []
    for cat, g in df.groupby("category", dropna=False):
        if str(cat).strip() in ("", "nan"):
            continue
        rr = g["rating"].dropna()
        themes_in = []
        for theme in THEMES:
            sub = g[g["lem_theme"].map(lambda ts, th=theme: th in ts)]
            if len(sub):
                themes_in.append((theme, _priority(len(sub), _neg_share(sub)), len(sub)))
        themes_in.sort(key=lambda x: (-x[1], -x[2]))
        categories.append({
            "name": str(cat),
            "n": int(len(g)),
            "mean": round(float(rr.mean()), 2) if len(rr) else None,
            "neg_share": round(_neg_share(g), 1),
            "neg_n": int((rr <= 2).sum()),
            "top": themes_in[:2],
        })
    categories.sort(key=lambda x: -x["n"])

    # источники
    sources = []
    for src, g in df.groupby("source", dropna=False):
        if str(src).strip() in ("", "nan"):
            continue
        rr = g["rating"].dropna()
        sources.append({
            "name": str(src), "n": int(len(g)),
            "mean": round(float(rr.mean()), 2) if len(rr) else None,
            "neg_share": round(_neg_share(g), 1),
        })
    sources.sort(key=lambda x: -x["n"])

    # месяцы
    months = []
    if df["date"].notna().any():
        d2 = df[df["date"].notna()].copy()
        d2["month"] = d2["date"].dt.strftime("%Y-%m")
        for m, g in d2.groupby("month"):
            rr = g["rating"].dropna()
            months.append({"month": m, "n": int(len(g)),
                           "mean": round(float(rr.mean()), 2) if len(rr) else None})
        months.sort(key=lambda x: x["month"])

    # цитаты: самые негативные и самые позитивные
    quotes_neg = (df[df["rating"] <= 2].sort_values("rating").head(5)
                  [["id", "rating", "category", "text"]].to_dict("records"))
    quotes_pos = (df[df["rating"] >= 5].sort_values("rating", ascending=False).head(3)
                  [["id", "rating", "category", "text"]].to_dict("records"))

    return {
        "total": total,
        "themes": themes,
        "categories": categories,
        "sources": sources,
        "months": months,
        "covered": covered,
        "coverage_pct": round(covered / len(df) * 100) if len(df) else 0,
        "quotes_neg": quotes_neg,
        "quotes_pos": quotes_pos,
        "stems_total": sum(len(v) for v in THEMES.values()),
        "mentions_total": int(sum(t["mentions"] for t in themes)),
    }


# ------------------------------------------------------------------ факты

def _pct(x: float) -> str:
    return f"{x:.0f}%".replace(".", ",")


def build_facts(df: pd.DataFrame, raw_df: pd.DataFrame, log: dict,
                checks: list[Check], metrics: dict) -> dict:
    t = metrics["total"]
    period = None
    if df["date"].notna().any():
        period = (df["date"].min().strftime("%d.%m.%Y"), df["date"].max().strftime("%d.%m.%Y"))

    facts = {
        "rows_in": int(len(raw_df)),
        "rows_out": int(len(df)),
        "period": period,
        "total": t,
        "themes": metrics["themes"],
        "categories": metrics["categories"],
        "sources": metrics["sources"],
        "months": metrics["months"],
        "covered": metrics["covered"],
        "coverage_pct": metrics["coverage_pct"],
        "stems_total": metrics["stems_total"],
        "mentions_total": metrics["mentions_total"],
        "cleaning": log,
        "check_levels": {lvl: sum(1 for c in checks if c.level == lvl) for lvl in ("OK", "WARN", "FAIL")},
        "quotes_neg": metrics["quotes_neg"],
        "quotes_pos": metrics["quotes_pos"],
    }
    return facts


def build_fact_text(facts: dict) -> str:
    t = facts["total"]
    lines: list[str] = []
    lines.append("# ПАКЕТ ФАКТОВ — отзывы клиентов (K13)")
    lines.append("")
    lines.append("## Охват")
    lines.append(f"- Строк в файле: {facts['rows_in']}. После чистки: {facts['rows_out']} отзывов.")
    if facts["period"]:
        lines.append(f"- Период: {facts['period'][0]} — {facts['period'][1]}")
    lines.append(f"- Категорий: {len(facts['categories'])} · Источников: {len(facts['sources'])}")
    lines.append("")
    lines.append("## Оценки")
    if t["mean"] is not None:
        lines.append(f"- Средняя оценка: {t['mean']:.2f} из 5 "
                     f"(оценено {t['n_rated']} из {t['n']}; без оценки: {t['n'] - t['n_rated']})")
    lines.append(f"- NPS (доля 4–5 минус доля 1–2): {t['nps']:+d}")
    lines.append(f"- Позитив (4–5): {t['positive']} ({t['positive_pct']}%) · "
                 f"нейтрально (3): {t['neutral']} ({t['neutral_pct']}%) · "
                 f"негатив (1–2): {t['negative']} ({t['negative_pct']}%)")
    dist = " · ".join(f"{k}★ {v}" for k, v in sorted(t["dist"].items()))
    lines.append(f"- Распределение оценок: {dist}")
    lines.append("")
    lines.append("## Темы (по убыванию приоритета)")
    lines.append("Приоритет = упоминаний × доля негатива / 100.")
    lines.append("")
    lines.append("| Тема | Упоминаний | Ср. оценка | Негатив, % | Приоритет |")
    lines.append("|---|---|---|---|---|")
    for th in facts["themes"]:
        mean = f"{th['mean']:.2f}".replace(".", ",") if th["mean"] is not None else "—"
        lines.append(f"| {th['name']} | {th['mentions']} | {mean} | "
                     f"{str(th['neg_share']).replace('.', ',')} | {str(th['priority']).replace('.', ',')} |")
    lines.append("")
    lines.append(f"Темы найдены у {facts['covered']} из {facts['rows_out']} отзывов "
                 f"({facts['coverage_pct']}%); словарь — {facts['stems_total']} основ, "
                 f"{facts['mentions_total']} упоминаний.")
    lines.append("")
    lines.append("## Категории")
    for c in facts["categories"]:
        mean = f"{c['mean']:.2f}".replace(".", ",") if c["mean"] is not None else "—"
        top = ", ".join(f"{name} ({str(p).replace('.', ',')})" for name, p, _ in c["top"])
        lines.append(f"- {c['name']}: {c['n']} отзывов, ср. оценка {mean}, негатив {c['neg_share']:.0f}%; "
                     f"главные темы: {top or '—'}")
    lines.append("")
    lines.append("## Источники")
    for s in facts["sources"]:
        mean = f"{s['mean']:.2f}".replace(".", ",") if s["mean"] is not None else "—"
        lines.append(f"- {s['name']}: {s['n']} отзывов, ср. оценка {mean}, негатив {s['neg_share']:.0f}%")
    lines.append("")
    if facts["months"]:
        lines.append("## Динамика по месяцам")
        lines.append(" · ".join(
            f"{m['month']}: {m['n']} отз., ср. " + (f"{m['mean']:.2f}".replace(".", ",") if m["mean"] is not None else "—")
            for m in facts["months"]))
        lines.append("")

    lines.append("## Что почищено")
    removed = facts["cleaning"].get("removed", [])
    if removed:
        lines.append(f"- Удалено строк: {len(removed)}")
        for x in removed:
            lines.append(f"  - id {x['id']}: {x['reason']}")
    else:
        lines.append("- Ничего не удалялось")
    if facts["cleaning"].get("caps"):
        lines.append("- КАПС приведён к норме: id " + ", ".join(str(x["id"]) for x in facts["cleaning"]["caps"]))
    lines.append("")
    lines.append("## Проверки данных")
    lv = facts["check_levels"]
    lines.append(f"✅ OK: {lv.get('OK', 0)} · ⚠️ WARN: {lv.get('WARN', 0)} · ❌ FAIL: {lv.get('FAIL', 0)}")
    lines.append("")
    lines.append("## Цитаты")
    lines.append("Самые негативные:")
    for q in facts["quotes_neg"]:
        lines.append(f"- «{q['text']}» — {int(q['rating'])}★, {q['category']}")
    lines.append("Самые позитивные:")
    for q in facts["quotes_pos"]:
        lines.append(f"- «{q['text']}» — {int(q['rating'])}★, {q['category']}")
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ точка входа

def analyze_reviews(data: bytes, filename: str = "") -> dict:
    """Полный проход: байты файла → таблица → чистка → проверки → темы → факты."""
    raw = _read_bytes(data, filename)
    raw_columns = [str(c) for c in raw.columns]
    df = _load_frame(raw)
    df.attrs["source_columns"] = raw_columns

    checks = run_checks(df)
    df, log = clean(df)

    if pymorphy3 is None:
        raise RuntimeError("Нужна библиотека pymorphy3: pip install pymorphy3")

    df["леммы"] = df["text"].map(lemmas)
    df["lem_theme"] = df["леммы"].map(theme_hits)

    metrics = build_metrics(df)

    # 10-я проверка — покрытие темами (считается после разметки)
    cov = metrics["coverage_pct"]
    checks.append(Check(
        10, "Покрытие темами", "OK" if cov >= 80 else ("WARN" if cov >= 50 else "FAIL"),
        f"тема найдена у {metrics['covered']} из {len(df)} отзывов ({cov}%); "
        f"словарь — {metrics['stems_total']} основ",
    ))

    facts = build_facts(df, raw, log, checks, metrics)
    return {
        "data": df,
        "raw_columns": raw_columns,
        "checks": checks,
        "facts": facts,
        "fact_text": build_fact_text(facts),
        "metrics": metrics,
        "log": log,
    }


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "demo/demo_otzyvy.csv"
    with open(path, "rb") as f:
        res = analyze_reviews(f.read(), path)
    for c in res["checks"]:
        print(f"[{c.level:4}] {c.n:>2}. {c.name}: {c.detail}")
    print()
    print(res["fact_text"])
