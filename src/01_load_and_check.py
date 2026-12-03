#!/usr/bin/env python3
"""01_load_and_check.py - первичная загрузка и проверка качества данных.

Вход:  data/raw/students.csv (разделитель - запятая, кодировка - utf-8-sig)
Выход: outputs/summary_tables/data_quality.md (отчёт в «красивом» Markdown)

Проверки качества:
  1. дубликаты EventId;
  2. события после даты среза (2026-07-01 00:00, UTC+03:00 / Europe/Moscow);
  3. task_completed без предшествующего task_created с тем же TaskId (и наоборот);
  4. пустой UserId у закрытых заданий (task_completed);
  5. количество уникальных процессов и типов заявок;
  + дополнительные проверки целостности (пустые ключи, битые даты/числа,
    неизвестные значения EventType/Role/Result, повторные создания/закрытия
    одного TaskId, создание и закрытие в разных процессах и т.п.).

Пустые поля НЕ считаются автоматически ошибкой:
  - у task_created пустые UserId/Role (исполнитель ещё не известен);
  - у automatic_completed пустой UserId, Role=system;
  - у process_started/process_completed исполнитель не указан;
см. dataset_description.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

# ------------------------------ конфигурация ------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "students.csv"
OUT_DIR = BASE_DIR / "outputs" / "summary_tables"
OUT_PATH = OUT_DIR / "data_quality.md"

TZ = "Europe/Moscow"  # UTC+3
SNAPSHOT = pd.Timestamp("2026-07-01 00:00:00", tz=TZ)  # дата среза наблюдения

EXPECTED_COLUMNS = [
    "ProcessInstanceId",
    "EventId",
    "EventIndex",
    "EventType",
    "ActivityId",
    "ActivityName",
    "TaskId",
    "Timestamp",
    "UserId",
    "Role",
    "Status",
    "Result",
    "RequestType",
    "Amount",
    "TemplateVersion",
]

EXPECTED_EVENT_TYPES = {
    "process_started",
    "automatic_completed",
    "task_created",
    "task_completed",
    "process_completed",
}
EXPECTED_ROLES = {
    "requester",
    "specialist",
    "manager",
    "finance",
    "legal",
    "procurement",
    "system",
    "auditor",
}
EXPECTED_REQUEST_TYPES = {"standard", "urgent", "contract"}
TASK_RESULTS = {"accept", "return", "reject"}
PROCESS_RESULTS = {"fulfilled", "rejected"}


# ------------------------------ утилиты ------------------------------


def is_blank(series: pd.Series) -> pd.Series:
    """True для NaN/None, пустых строк и строк из пробелов."""
    return series.isna() | series.astype(str).str.strip().eq("")


def md_cell(value: object) -> str:
    """Экранировать значение для ячейки Markdown-таблицы."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    s = str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ").strip()
    return s if s else "-"


def md_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[object]],
    empty_note: str = "_нет данных_",
) -> str:
    """Собрать Markdown-таблицу вручную (без зависимости tabulate)."""
    rows = list(rows)
    lines = [
        "| " + " | ".join(md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    if not rows:
        lines.append("| " + " | ".join([empty_note] + ["-"] * (len(headers) - 1)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(md_cell(v) for v in row) + " |")
    return "\n".join(lines)


def fmt_ts(value: object) -> str:
    if value is None or pd.isna(value):
        return "-"
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S %z")


def fmt_num(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return "-"
    return f"{value:,.{digits}f}".replace(",", " ")


def example_rows(frame: pd.DataFrame, cols: Sequence[str], n: int = 5) -> list[list[str]]:
    out: list[list[str]] = []
    for _, row in frame.head(n).iterrows():
        out.append(["-" if pd.isna(row.get(c)) else str(row.get(c, "")) for c in cols])
    return out


def created_precedes(
    c_ts: pd.Timestamp,
    c_idx: float,
    c_pid: str,
    d_ts: pd.Timestamp,
    d_idx: float,
    d_pid: str,
) -> bool:
    """Создание задания предшествует его закрытию?

    Внутри одного процесса авторитетный порядок задаётся числовым EventIndex
    (разрешает совпадение по секунде); при равенстве индексов - временем.
    Для событий в разных процессах сравниваем только время.
    """
    if c_pid == d_pid:
        if pd.isna(c_idx) or pd.isna(d_idx):
            if pd.isna(c_ts) or pd.isna(d_ts):
                return True
            return c_ts < d_ts
        if c_idx != d_idx:
            return c_idx < d_idx
        if pd.isna(c_ts) or pd.isna(d_ts):
            return True
        return c_ts <= d_ts
    # разные процессы (целостность флагуется отдельно): только по времени
    if pd.isna(c_ts) or pd.isna(d_ts):
        return True
    return c_ts < d_ts


# ------------------------------ загрузка ------------------------------


def load_data(path: Path) -> tuple[pd.DataFrame, int, int]:
    """Загрузить CSV (utf-8-sig, запятая), нормализовать типы, отсортировать.

    Возвращает (df, raw_rows, n_unparseable_timestamps).
    """
    df = pd.read_csv(
        path,
        sep=",",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,  # пустые поля -> '', а не NaN; проверяем вручную
    )
    raw_rows = len(df)

    # --- Timestamp -> datetime с часовым поясом; всё приводим к Europe/Moscow (UTC+3)
    ts_raw = df["Timestamp"].astype(str).str.strip()
    try:
        ts = pd.to_datetime(ts_raw, errors="coerce", utc=True, format="ISO8601")
    except (ValueError, TypeError):
        ts = pd.to_datetime(ts_raw, errors="coerce", utc=True)
    n_unparseable_ts = int(ts.isna().sum())
    df["Timestamp"] = ts.dt.tz_convert(TZ)

    # --- числовые поля
    df["EventIndex"] = pd.to_numeric(df["EventIndex"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

    # --- нормализация строковых ключей
    for col in ("ProcessInstanceId", "EventId", "EventType", "TaskId", "UserId", "Role",
                "RequestType", "Status", "Result", "ActivityId", "ActivityName", "TemplateVersion"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # --- порядок внутри процесса по числовому EventIndex
    df = df.sort_values(
        ["ProcessInstanceId", "EventIndex", "Timestamp"],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    return df, raw_rows, n_unparseable_ts


# ------------------------------ проверки ------------------------------


def check_event_id_duplicates(df: pd.DataFrame) -> dict:
    ids = df["EventId"]
    duplicated_rows_mask = ids.duplicated(keep=False)
    extra_copies = int(ids.duplicated(keep="first").sum())
    dup_ids = ids[duplicated_rows_mask].value_counts().sort_index()
    return {
        "extra_copies": extra_copies,
        "n_duplicated_ids": int(len(dup_ids)),
        "table": [[eid, int(cnt)] for eid, cnt in dup_ids.items()],
        "n_blank": int(is_blank(ids).sum()),
    }


def check_after_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["Timestamp"].notna() & (df["Timestamp"] > SNAPSHOT)].copy()


def check_task_linkage(df: pd.DataFrame) -> dict:
    created = df[df["EventType"].eq("task_created")].copy()
    completed = df[df["EventType"].eq("task_completed")].copy()

    created_blank_task = created[is_blank(created["TaskId"])]
    completed_blank_task = completed[is_blank(completed["TaskId"])]

    created_nb = created[~is_blank(created["TaskId"])].copy()
    completed_nb = completed[~is_blank(completed["TaskId"])].copy()

    created_task_ids = set(created_nb["TaskId"])
    completed_task_ids = set(completed_nb["TaskId"])

    # первое создание каждого задания (порядок: время, затем EventIndex)
    created_sorted = created_nb.sort_values(["TaskId", "Timestamp", "EventIndex"], kind="mergesort")
    first_created = created_sorted.drop_duplicates(subset=["TaskId"], keep="first").set_index("TaskId")

    # повторные создания / повторные закрытия одного и того же TaskId
    dup_created = created_nb[created_nb["TaskId"].duplicated(keep=False)].sort_values(["TaskId", "EventIndex"])
    dup_completed = completed_nb[completed_nb["TaskId"].duplicated(keep=False)].sort_values(["TaskId", "EventIndex"])

    # --- task_completed без предшествующего task_created с тем же TaskId
    orphan_closed: list[tuple[pd.Series, str]] = []
    for _, row in completed.iterrows():
        tid = str(row["TaskId"]).strip()
        if tid == "":
            orphan_closed.append((row, "пустой TaskId у task_completed"))
            continue
        if tid not in created_task_ids:
            orphan_closed.append((row, "нет task_created с тем же TaskId"))
            continue
        c = first_created.loc[tid]
        if not created_precedes(
            c["Timestamp"], c["EventIndex"], c["ProcessInstanceId"],
            row["Timestamp"], row["EventIndex"], row["ProcessInstanceId"],
        ):
            orphan_closed.append((row, "task_created не предшествует task_completed (порядок/время)"))

    # --- task_created без task_completed с тем же TaskId (и наоборот)
    open_created = created_nb[~created_nb["TaskId"].isin(completed_task_ids)].sort_values(["ProcessInstanceId", "EventIndex"])

    # --- создание и закрытие в разных процессах
    closed_first = (
        completed_nb.sort_values(["TaskId", "Timestamp", "EventIndex"], kind="mergesort")
        .drop_duplicates(subset=["TaskId"], keep="first")
        .set_index("TaskId")
    )
    common_ids = sorted(created_task_ids & completed_task_ids)
    cross_process = []
    for tid in common_ids:
        c_pid = first_created.loc[tid, "ProcessInstanceId"]
        d_pid = closed_first.loc[tid, "ProcessInstanceId"]
        if c_pid != d_pid:
            cross_process.append((tid, c_pid, d_pid))

    return {
        "created_total": int(len(created)),
        "completed_total": int(len(completed)),
        "created_blank_task": created_blank_task,
        "completed_blank_task": completed_blank_task,
        "orphan_closed": orphan_closed,
        "open_created": open_created,
        "dup_created": dup_created,
        "dup_completed": dup_completed,
        "cross_process": cross_process,
    }


def check_blank_user_on_completed(df: pd.DataFrame) -> pd.DataFrame:
    completed = df[df["EventType"].eq("task_completed")]
    return completed[is_blank(completed["UserId"])].copy()


def process_level_request_types(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Тип заявки на уровне процесса + проверка непротиворечивости.

    Возвращает (распределение по процессам, процессы с >1 уникальным RequestType).
    """
    grp = df.groupby("ProcessInstanceId")["RequestType"]
    first = grp.first()
    n_unique = grp.nunique(dropna=False)
    inconsistent = n_unique[n_unique > 1]
    return first.value_counts().sort_index(), inconsistent


# ------------------------------ отчёт ------------------------------


def build_report(
    df: pd.DataFrame,
    raw_rows: int,
    n_unparseable_ts: int,
    dup: dict,
    after_snapshot: pd.DataFrame,
    linkage: dict,
    blank_user_closed: pd.DataFrame,
) -> str:
    n_processes = int(df["ProcessInstanceId"].nunique())
    n_events = int(len(df))
    n_blank_pid = int(is_blank(df["ProcessInstanceId"]).sum())

    # ---- типы заявок
    req_event_level = df["RequestType"].value_counts().sort_index()
    req_process_level, inconsistent_req = process_level_request_types(df)
    n_request_types_event = int(df["RequestType"].nunique())
    n_request_types_process = int(req_process_level.shape[0])
    n_blank_req = int(is_blank(df["RequestType"]).sum())
    unknown_req = sorted(set(df["RequestType"]) - EXPECTED_REQUEST_TYPES - {""})

    # ---- события / роли / результаты
    event_counts = df["EventType"].value_counts().sort_index()
    unknown_events = sorted(set(df["EventType"]) - EXPECTED_EVENT_TYPES - {""})
    role_counts = df["Role"].value_counts().sort_index()
    unknown_roles = sorted(set(df["Role"]) - EXPECTED_ROLES - {""})
    result_counts = df["Result"].value_counts().sort_index()

    # ---- результаты закрытия заданий
    tc = df[df["EventType"].eq("task_completed")]
    bad_task_results = tc[~tc["Result"].isin(TASK_RESULTS)]
    pc = df[df["EventType"].eq("process_completed")]
    bad_process_results = pc[~pc["Result"].isin(PROCESS_RESULTS)]

    # ---- пустые ключи / битые числа
    n_blank_event_id = int(is_blank(df["EventId"]).sum())
    n_blank_task = int(is_blank(df["TaskId"]).sum())
    n_blank_user_id_closed = int(is_blank(tc["UserId"]).sum())
    n_unparseable_event_index = int(df["EventIndex"].isna().sum())
    n_unparseable_amount = int(df["Amount"].isna().sum())
    n_blank_template = int(is_blank(df["TemplateVersion"]).sum())
    template_versions = sorted(set(df["TemplateVersion"]) - {""})

    # ---- длительность процессов (контекст; формально не требуется)
    proc_span = df.groupby("ProcessInstanceId")["Timestamp"].agg(["min", "max"])
    proc_span["duration_h"] = (proc_span["max"] - proc_span["min"]).dt.total_seconds() / 3600.0

    # ---- даты
    ts_min = fmt_ts(df["Timestamp"].min())
    ts_max = fmt_ts(df["Timestamp"].max())

    sections: list[str] = []

    sections.append("# Отчёт о качестве данных")
    sections.append(
        "**Источник:** `data/raw/students.csv` (разделитель `,`, кодировка `utf-8-sig`).  \n"
        f"**Строк загружено:** {raw_rows}; **событий:** {n_events}; **уникальных процессов (ProcessInstanceId):** {n_processes}.  \n"
        f"**Часовой пояс:** `{TZ}` (UTC+3); `Timestamp` приведён к нему из ISO 8601.  \n"
        f"**Дата среза:** {fmt_ts(SNAPSHOT)}.  \n"
        f"**Диапазон событий в данных:** {ts_min} … {ts_max}.  \n"
        "Сортировка внутри процесса - по числовому `EventIndex`. Сгенерировано `src/01_load_and_check.py`."
    )

    # ---------- Сводка ----------
    summary_rows = [
        ["Строк загружено", raw_rows],
        ["Событий всего", n_events],
        ["Уникальных процессов", n_processes],
        ["Уникальных EventId", int(df["EventId"].nunique())],
        ["Лишних копий EventId (дубликаты)", dup["extra_copies"]],
        ["Пустых EventId", n_blank_event_id],
        ["Непустых непарсируемых Timestamp", n_unparseable_ts],
        ["Событий после даты среза", int(len(after_snapshot))],
        ["task_created всего", linkage["created_total"]],
        ["task_completed всего", linkage["completed_total"]],
        ["task_completed без предшествующего task_created (тот же TaskId)", len(linkage["orphan_closed"])],
        ["task_created без task_completed (открытые на срезе)", int(len(linkage["open_created"]))],
        ["Пустой TaskId у task_created", int(len(linkage["created_blank_task"]))],
        ["Пустой TaskId у task_completed", int(len(linkage["completed_blank_task"]))],
        ["Пустой UserId у task_completed", len(blank_user_closed)],
        ["Уникальных типов заявок (RequestType, уровень событий)", n_request_types_event],
        ["Уникальных типов заявок (RequestType, уровень процессов)", n_request_types_process],
        ["Пустой RequestType", n_blank_req],
        ["Пустой ProcessInstanceId", n_blank_pid],
        ["Непарсируемый EventIndex", n_unparseable_event_index],
        ["Непарсируемый Amount", n_unparseable_amount],
        ["Пустых TemplateVersion", n_blank_template],
    ]
    sections.append("## Сводка проверок\n\n" + md_table(["Проверка", "Значение"], summary_rows))

    # ---------- 1. Дубликаты EventId ----------
    s1 = ["## 1. Дубликаты `EventId`"]
    if dup["extra_copies"] == 0 and dup["n_blank"] == 0:
        s1.append("✅ Дубликатов нет: все `EventId` уникальны и непустые. "
                  f"Уникальных `EventId`: **{df['EventId'].nunique()}** из {n_events} строк.")
    else:
        s1.append(f"⚠️ Лишних копий `EventId`: **{dup['extra_copies']}**; "
                  f"дублируемых `EventId`: **{dup['n_duplicated_ids']}**; пустых `EventId`: **{dup['n_blank']}**.\n\n"
                  + md_table(["EventId", "Количество вхождений"], dup["table"]))
    sections.append("\n".join(s1))

    # ---------- 2. События после среза ----------
    s2 = ["## 2. События после даты среза", f"Срез: **{fmt_ts(SNAPSHOT)}**; условие `Timestamp > срез`."]
    if len(after_snapshot) == 0:
        s2.append("✅ Событий после даты среза **нет** (совпадает с описанием датасета).")
    else:
        rows = []
        for _, row in after_snapshot.head(10).iterrows():
            rows.append([
                row["ProcessInstanceId"], row["EventId"], row["EventType"],
                fmt_ts(row["Timestamp"]), row["ActivityName"],
            ])
        s2.append(f"⚠️ Найдено событий после среза: **{len(after_snapshot)}**. Показаны первые 10:\n\n"
                  + md_table(["ProcessInstanceId", "EventId", "EventType", "Timestamp", "ActivityName"], rows))
    if n_unparseable_ts:
        s2.append(f"ℹ️ Дополнительно: непарсируемых/пустых `Timestamp`: **{n_unparseable_ts}** (в проверку среза не входят).")
    sections.append("\n".join(s2))

    # ---------- 3. task_created / task_completed по TaskId ----------
    s3 = [
        "## 3. Сопоставление `task_created` / `task_completed` по `TaskId`",
        f"`task_created` всего: **{linkage['created_total']}**; `task_completed` всего: **{linkage['completed_total']}**.  \n"
        "Сопоставление - по `TaskId`; «предшествующее» проверяется по числовому `EventIndex` (внутри процесса) и `Timestamp`.  \n"
        "Повтор `ActivityId` не считается дубликатом: повторное выполнение этапа создаёт новый `TaskId`.",
    ]

    s3.append("### 3.1 `task_completed` без предшествующего `task_created` с тем же `TaskId`")
    if not linkage["orphan_closed"]:
        s3.append("✅ Нарушений нет: каждое `task_completed` имеет предшествующее `task_created` с тем же `TaskId`.")
    else:
        s3.append(f"⚠️ Найдено: **{len(linkage['orphan_closed'])}**. Показаны первые 10:\n\n" + md_table(
            ["ProcessInstanceId", "EventId", "TaskId", "ActivityName", "Timestamp", "Причина"],
            [
                [r["ProcessInstanceId"], r["EventId"], r["TaskId"], r["ActivityName"], fmt_ts(r["Timestamp"]), reason]
                for r, reason in linkage["orphan_closed"][:10]
            ],
        ))

    s3.append("### 3.2 И наоборот: `task_created` без `task_completed` с тем же `TaskId`")
    n_open = int(len(linkage["open_created"]))
    if n_open == 0 and len(linkage["created_blank_task"]) == 0:
        s3.append("✅ Все `task_created` имеют парное `task_completed`.")
    else:
        note = (f"Найдено `task_created` без `task_completed`: **{n_open}**. "
                "Это **открытые задания на дату среза** - само по себе не аномалия "
                "(см. `task.md`: «Открытая заявка на дату выгрузки сама по себе не является аномалией»; "
                "если закрытия нет, известна только нижняя граница длительности до среза). "
                "Для диагностики показаны первые 10:\n\n")
        rows = []
        for _, r in linkage["open_created"].head(10).iterrows():
            rows.append([r["ProcessInstanceId"], r["EventId"], r["TaskId"], r["ActivityName"],
                         r["Role"] or "-", fmt_ts(r["Timestamp"])])
        s3.append(note + md_table(["ProcessInstanceId", "EventId", "TaskId", "ActivityName", "Role(ожид.)", "Создано"], rows))
    if len(linkage["created_blank_task"]):
        s3.append(f"⚠️ `task_created` с пустым `TaskId`: **{len(linkage['created_blank_task'])}** (нарушение целостности).")
    if len(linkage["completed_blank_task"]):
        s3.append(f"⚠️ `task_completed` с пустым `TaskId`: **{len(linkage['completed_blank_task'])}** (нарушение целостности).")
    sections.append("\n\n".join(s3))

    # ---------- 4. Пустой UserId у task_completed ----------
    s4 = ["## 4. Пустой `UserId` у закрытых заданий (`task_completed`)"]
    if len(blank_user_closed) == 0:
        s4.append(f"✅ Пустых `UserId` у `task_completed` нет. Всего `task_completed`: **{len(tc)}**.")
    else:
        rows = []
        for _, r in blank_user_closed.head(10).iterrows():
            rows.append([r["ProcessInstanceId"], r["EventId"], r["TaskId"], r["ActivityName"],
                         r["Role"] or "-", r["Result"] or "-", fmt_ts(r["Timestamp"])])
        s4.append(f"⚠️ Найдено `task_completed` с пустым `UserId`: **{len(blank_user_closed)}**. Показаны первые 10:\n\n"
                  + md_table(["ProcessInstanceId", "EventId", "TaskId", "ActivityName", "Role", "Result", "Timestamp"], rows))
    s4.append("ℹ️ Пустой `UserId` у `task_created`, `automatic_completed` (Role=system) и `process_completed` - **норма**, "
              "это не ошибка качества (см. `dataset_description.md`).")
    sections.append("\n\n".join(s4))

    # ---------- 5. Уникальные процессы и типы заявок ----------
    s5 = [
        "## 5. Уникальные процессы и типы заявок",
        f"**Уникальных процессов** (`nunique(ProcessInstanceId)`): **{n_processes}**; событий всего: **{n_events}**.  \n"
        f"**Уникальных типов заявок** (`nunique(RequestType)`): **{n_request_types_event}** "
        f"(уровень событий); уровень процессов: **{n_request_types_process}**.",
    ]
    req_rows = []
    for rtype in sorted(set(req_event_level.index) | set(req_process_level.index)):
        req_rows.append([
            rtype or "_(пусто)_",
            int(req_event_level.get(rtype, 0)),
            int(req_process_level.get(rtype, 0)),
        ])
    s5.append(md_table(["RequestType", "Событий", "Процессов"], req_rows))
    s5.append("Справочно: `standard` - обычная, `urgent` - срочная, `contract` - договорная заявка. "
              f"Пустой `RequestType`: {n_blank_req}. Неизвестные значения: {unknown_req or 'нет'}.")
    if len(inconsistent_req):
        s5.append(f"⚠️ Процессы с непротиворечивым `RequestType` внутри: **{len(inconsistent_req)}** "
                  f"(примеры: {list(inconsistent_req.index[:5])}).")
    sections.append("\n\n".join(s5))

    # ---------- 6. Дополнительные проверки целостности ----------
    s6 = ["## 6. Дополнительные проверки целостности"]
    extra_rows = [
        ["Пустой ProcessInstanceId", n_blank_pid],
        ["Пустой TaskId (все события; норма для не-заданий)", n_blank_task],
        ["Непарсируемый/пустой Timestamp", n_unparseable_ts],
        ["Непарсируемый EventIndex", n_unparseable_event_index],
        ["Непарсируемый Amount", n_unparseable_amount],
        ["Повторные task_created по одному TaskId", int(len(linkage["dup_created"]))],
        ["Повторные task_completed по одному TaskId", int(len(linkage["dup_completed"]))],
        ["Создание и закрытие одного TaskId в разных процессах", len(linkage["cross_process"])],
        ["Неизвестные EventType", ", ".join(unknown_events) if unknown_events else "нет"],
        ["Неизвестные Role", ", ".join(unknown_roles) if unknown_roles else "нет"],
        ["task_completed с Result вне {accept, return, reject}", int(len(bad_task_results))],
        ["process_completed с Result вне {fulfilled, rejected}", int(len(bad_process_results))],
        ["TemplateVersion (уникальные)", ", ".join(template_versions) if template_versions else "-"],
    ]
    s6.append(md_table(["Проверка", "Значение"], extra_rows))

    s6.append("**Типы событий (EventType):**\n\n" + md_table(
        ["EventType", "Количество"], [[k, int(v)] for k, v in event_counts.items()]))
    s6.append("**Роли (Role; пусто у task_created/automatic_completed/process_completed - норма):**\n\n" + md_table(
        ["Role", "Количество"], [[k or "_(пусто)_", int(v)] for k, v in role_counts.items()]))
    s6.append("**Результаты (Result; пусто допустимо):**\n\n" + md_table(
        ["Result", "Количество"], [[k or "_(пусто)_", int(v)] for k, v in result_counts.items()]))
    s6.append("**Этапы (ActivityName):**\n\n" + md_table(
        ["ActivityName", "Количество событий"],
        [[k, int(v)] for k, v in df["ActivityName"].value_counts().sort_index().items()]))

    # контекст по длительности процессов
    if len(proc_span):
        dur = proc_span["duration_h"].dropna()
        s6.append(
            "**Контекст: календарная длительность процесса** (max−min Timestamp, часы; включает ожидание, не чистое рабочее время):  \n"
            f"медиана {fmt_num(float(dur.median()))} ч; среднее {fmt_num(float(dur.mean()))} ч; "
            f"максимум {fmt_num(float(dur.max()))} ч. Открытые процессы дают нижнюю границу до среза."
        )
    sections.append("\n\n".join(s6))

    # ---------- Примечания ----------
    notes = [
        "## Примечания об интерпретации",
        "- **Пустые поля не всегда ошибка**: у `task_created` пустые `UserId`/`Role`; у `automatic_completed` пустой `UserId`, `Role=system`; "
        "у `process_started`/`process_completed` исполнитель не указан. Проверка «пустой `UserId`» применяется только к `task_completed`.",
        "- `Status` задач и `Status` процесса - разные множества; `completed` у `automatic_completed` - учебное значение.",
        "- Порядок внутри процесса задаётся числовым `EventIndex`; файл глобально отсортирован по времени, но строки одной заявки не обязательно идут подряд.",
        "- `task_created` без `task_completed` - открытое задание/процесс на дату среза, само по себе не аномалия; длительность такого задания - только нижняя граница.",
        "- Повтор `ActivityId` - не обязательно дубликат: этап может выполняться после возврата; повторное выполнение создаёт новый `TaskId`.",
        "- `auditor` - внеплановая проверка; обоснованность нельзя установить только по редкости (см. `task.md`).",
    ]
    sections.append("\n\n".join(notes))

    return "\n\n".join(sections) + "\n"


# ------------------------------ main ------------------------------


def main() -> None:
    df, raw_rows, n_unparseable_ts = load_data(RAW_PATH)

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"В файле не хватает обязательных колонок: {missing_cols}")

    dup = check_event_id_duplicates(df)
    after_snapshot = check_after_snapshot(df)
    linkage = check_task_linkage(df)
    blank_user_closed = check_blank_user_on_completed(df)

    report = build_report(
        df=df,
        raw_rows=raw_rows,
        n_unparseable_ts=n_unparseable_ts,
        dup=dup,
        after_snapshot=after_snapshot,
        linkage=linkage,
        blank_user_closed=blank_user_closed,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(report, encoding="utf-8")

    # краткий вывод в консоль
    print(f"Загружено строк: {raw_rows}; событий: {len(df)}; процессов: {df['ProcessInstanceId'].nunique()}")
    print(f"Дубликаты EventId (лишние копии): {dup['extra_copies']}; пустых EventId: {dup['n_blank']}")
    print(f"Событий после среза {fmt_ts(SNAPSHOT)}: {len(after_snapshot)}")
    print(f"task_completed без предшествующего task_created (тот же TaskId): {len(linkage['orphan_closed'])}")
    print(f"task_created без task_completed (открытые на срезе): {len(linkage['open_created'])}")
    print(f"Пустой UserId у task_completed: {len(blank_user_closed)}")
    print(f"Уникальных типов заявок (RequestType): {df['RequestType'].nunique()}")
    print(f"Отчёт сохранён: {OUT_PATH}")


if __name__ == "__main__":
    main()
