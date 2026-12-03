#!/usr/bin/env python3
"""02_typical_behavior.py - статистика нормального поведения заданий.

Вход:  data/raw/students.csv (разделитель ',', кодировка utf-8-sig)
Выход: outputs/summary_tables/durations.md

Считает длительность задания = закрытие - создание по тому же TaskId.
Отдельно - календарное время и РАБОЧЕЕ время.

Рабочее время: Пн-Пт, 09:00-18:00, без учета праздников и обеда.
Функция calculate_working_hours(start, end) -> float.

Сводные таблицы по каждому ActivityName: n, медиана, p90, максимум.
Отдельно для календарного и рабочего времени.

Только дефис (-), никогда длинное тире.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

# ------------------------------ конфигурация ------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "students.csv"
OUT_DIR = BASE_DIR / "outputs" / "summary_tables"
OUT_PATH = OUT_DIR / "durations.md"

TZ = "Europe/Moscow"  # UTC+3

WORK_START = time(9, 0)   # начало рабочего дня
WORK_END = time(18, 0)    # конец рабочего дня
WORK_WEEKDAYS = {0, 1, 2, 3, 4}  # Пн=0 ... Пт=4; без праздников и обеда

EXPECTED_COLUMNS = [
    "ProcessInstanceId", "EventId", "EventIndex", "EventType", "ActivityId",
    "ActivityName", "TaskId", "Timestamp", "UserId", "Role", "Status",
    "Result", "RequestType", "Amount", "TemplateVersion",
]


# ------------------------------ рабочее время ------------------------------


def _to_moscow(value) -> pd.Timestamp:
    """Привести метку времени к tz-aware Europe/Moscow (UTC+3)."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(TZ)
    return ts.tz_convert(TZ)


def _window(day: date, t: time) -> pd.Timestamp:
    """Граница рабочего окна в заданный день (Europe/Moscow)."""
    return pd.Timestamp(datetime.combine(day, t), tz=TZ)


def calculate_working_hours(start, end) -> float:
    """Рабочие часы между start и end.

    Рабочий день: Пн-Пт 09:00-18:00 (Europe/Moscow, UTC+3), без праздников и
    обеда. Считается пересечение интервала [start, end] с рабочими окнами;
    нерабочие дни и время вне 09:00-18:00 не учитываются.

    Возвращает float (часы). Если end <= start - 0.0. Если метка пустая
    (None/NaT) или не разбирается - float('nan').
    """
    if start is None or end is None:
        return float("nan")
    try:
        start_ts = _to_moscow(start)
        end_ts = _to_moscow(end)
    except (ValueError, TypeError, OverflowError):
        return float("nan")
    if pd.isna(start_ts) or pd.isna(end_ts):
        return float("nan")
    if end_ts <= start_ts:
        return 0.0

    total_seconds = 0.0
    day = start_ts.date()
    last_day = end_ts.date()
    one_day = timedelta(days=1)
    while day <= last_day:
        if day.weekday() in WORK_WEEKDAYS:
            win_start = _window(day, WORK_START)
            win_end = _window(day, WORK_END)
            seg_start = max(start_ts, win_start)
            seg_end = min(end_ts, win_end)
            if seg_end > seg_start:
                total_seconds += (seg_end - seg_start).total_seconds()
        day += one_day

    return total_seconds / 3600.0


# ------------------------------ загрузка ------------------------------


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep=",", encoding="utf-8-sig", dtype=str, keep_default_na=False,
    )
    try:
        ts = pd.to_datetime(df["Timestamp"].astype(str).str.strip(), errors="coerce", utc=True, format="ISO8601")
    except (ValueError, TypeError):
        ts = pd.to_datetime(df["Timestamp"].astype(str).str.strip(), errors="coerce", utc=True)
    df["Timestamp"] = ts.dt.tz_convert(TZ)
    df["EventIndex"] = pd.to_numeric(df["EventIndex"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    for col in ("ProcessInstanceId", "EventId", "EventType", "ActivityName", "TaskId", "Role", "RequestType"):
        df[col] = df[col].astype(str).str.strip()
    return df.sort_values(
        ["ProcessInstanceId", "EventIndex", "Timestamp"], kind="mergesort", na_position="last",
    ).reset_index(drop=True)


def is_blank(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype(str).str.strip().eq("")


def match_tasks(df: pd.DataFrame) -> pd.DataFrame:
    """Сопоставить task_created/task_completed по TaskId -> длительности заданий.

    Берутся чистые пары (есть и создание, и закрытие). Первое создание и первое
    закрытие на TaskId. ActivityName - с task_created.
    """
    created = df[df["EventType"].eq("task_created")].copy()
    completed = df[df["EventType"].eq("task_completed")].copy()

    created = created[~is_blank(created["TaskId"])]
    completed = completed[~is_blank(completed["TaskId"])]

    first_created = (
        created.sort_values(["TaskId", "Timestamp", "EventIndex"], kind="mergesort")
        .drop_duplicates(subset=["TaskId"], keep="first")
    )
    first_completed = (
        completed.sort_values(["TaskId", "Timestamp", "EventIndex"], kind="mergesort")
        .drop_duplicates(subset=["TaskId"], keep="first")
    )

    c = first_created.set_index("TaskId")
    d = first_completed.set_index("TaskId")
    common = sorted(set(c.index) & set(d.index))

    rows = []
    for tid in common:
        created_ts = c.loc[tid, "Timestamp"]
        completed_ts = d.loc[tid, "Timestamp"]
        calendar_hours = (completed_ts - created_ts).total_seconds() / 3600.0
        working_hours = calculate_working_hours(created_ts, completed_ts)
        rows.append({
            "ProcessInstanceId": c.loc[tid, "ProcessInstanceId"],
            "TaskId": tid,
            "ActivityName": c.loc[tid, "ActivityName"],
            "created_ts": created_ts,
            "completed_ts": completed_ts,
            "calendar_hours": calendar_hours,
            "working_hours": working_hours,
        })

    cols = ["ProcessInstanceId", "TaskId", "ActivityName", "created_ts",
            "completed_ts", "calendar_hours", "working_hours"]
    return pd.DataFrame(rows, columns=cols)


# ------------------------------ Markdown ------------------------------


def md_cell(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    s = str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ").strip()
    return s if s else "-"


def md_table(headers, rows) -> str:
    rows = list(rows)
    lines = [
        "| " + " | ".join(md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    if not rows:
        lines.append("| " + " | ".join(["_нет данных_"] + ["-"] * (len(headers) - 1)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(md_cell(v) for v in row) + " |")
    return "\n".join(lines)


def fmt_num(value, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:.{digits}f}"


def summarize(values: pd.Series) -> tuple[int, float, float, float]:
    v = pd.to_numeric(values, errors="coerce").dropna()
    n = int(len(v))
    if n == 0:
        return 0, float("nan"), float("nan"), float("nan")
    return n, float(v.median()), float(v.quantile(0.9)), float(v.max())


# ------------------------------ отчёт ------------------------------


def build_report(tasks: pd.DataFrame, n_total_tasks: int) -> str:
    sections: list[str] = []
    sections.append("# Длительности заданий: статистика нормального поведения")
    sections.append(
        "**Источник:** `data/raw/students.csv`.  \n"
        "**Длительность задания** = `Timestamp(task_completed) - Timestamp(task_created)` по тому же `TaskId`.  \n"
        "Сопоставление по `TaskId`; чистые пары (есть и создание, и закрытие); первое создание + первое закрытие.  \n"
        f"Заданий всего с парой создание+закрытие: **{n_total_tasks}**; "
        f"с ненулевой/корректной длительностью учтено в статистике ниже.  \n"
        "**Календарное время** - просто разница меток, включая ожидание, выходные и нерабочее время.  \n"
        "**Рабочее время** - `calculate_working_hours(start, end)`: пересечение интервала с окнами "
        "**Пн-Пт 09:00-18:00** (Europe/Moscow, UTC+3), без праздников и обеда; `Europe/Moscow`.  \n"
        "**Часы.** Медиана `median`, `p90` = квантиль 0.9, `max`. Сгенерировано `src/02_typical_behavior.py`."
    )

    # --- календарное время
    cal_rows = []
    for name, grp in tasks.groupby("ActivityName", sort=True):
        n, med, p90, mx = summarize(grp["calendar_hours"])
        cal_rows.append([name, n, fmt_num(med), fmt_num(p90), fmt_num(mx)])
    sections.append(
        "## Календарная длительность (часы)\n\n"
        + md_table(["ActivityName", "n", "медиана", "p90", "максимум"], cal_rows)
    )

    # --- рабочее время
    work_rows = []
    for name, grp in tasks.groupby("ActivityName", sort=True):
        n, med, p90, mx = summarize(grp["working_hours"])
        work_rows.append([name, n, fmt_num(med), fmt_num(p90), fmt_num(mx)])
    sections.append(
        "## Рабочая длительность (часы, Пн-Пт 09:00-18:00)\n\n"
        + md_table(["ActivityName", "n", "медиана", "p90", "максимум"], work_rows)
    )

    # --- примечания
    sections.append(
        "## Примечания\n"
        "- Время между созданием и закрытием включает ожидание, это не чистое время работы сотрудника.\n"
        "- Выходные и нерабочее время влияют на календарную длительность; рабочая длительность их исключает.\n"
        "- Открытые задания (нет `task_completed`) в статистику не входят; известна только нижняя граница до среза.\n"
        "- Повтор `ActivityId`/`ActivityName` не дубликат; повторное выполнение - новый `TaskId`.\n"
        "- Нет учёта государственных праздников и обеда (как в описании календаря)."
    )

    return "\n\n".join(sections) + "\n"


def main() -> None:
    df = load_data(RAW_PATH)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"Не хватает колонок: {missing}")

    tasks = match_tasks(df)
    n_total_tasks = int(len(tasks))

    report = build_report(tasks, n_total_tasks)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(report, encoding="utf-8")

    print(f"Заданий с парой создание+закрытие: {n_total_tasks}")
    print(f"Отчёт сохранён: {OUT_PATH}")


if __name__ == "__main__":
    main()
