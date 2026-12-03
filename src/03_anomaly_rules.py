#!/usr/bin/env python3
"""03_anomaly_rules.py - поиск аномалий в заявках на закупку.

Вход:  data/raw/students.csv (разделитель ',', кодировка utf-8-sig)
Выход: outputs/anomalies.csv

Колонки строго: ProcessInstanceId,AnomalyType,Explanation
UTF-8, запятая, заголовок обязателен. Русские объяснения.
Если у процесса несколько аномалий - разные строки.
Только дефис (-), никогда длинное тире.

Реализованные правила:
  A1  fulfilled_missing_stage       - fulfilled, но нет accept по обязательному этапу
  A2  rejected_without_manager_reject - rejected, но последний результат руководителя не reject
  A4  duplicate_task_completion     - один TaskId закрыт task_completed более одного раза
  A5  completion_without_creation   - task_completed без task_created по TaskId
  A6  role_mismatch                 - роль при закрытии не соответствует этапу
  A7  user_multiple_roles           - один UserId в процессе выступает в разных ролях
  A8  extra_stage                   - этап вне стандартного маршрута (требует ручной проверки)
  A9  duration_outlier              - рабочая длительность задачи > Q3 + 3*IQR по ActivityName И > 24 ч (3 рабочих дня)
  A10 event_after_snapshot          - событие после 2026-07-01 00:00 UTC+3
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

# ------------------------------ конфигурация ------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "students.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_PATH = OUT_DIR / "anomalies.csv"

TZ = "Europe/Moscow"  # UTC+3
SNAPSHOT = pd.Timestamp("2026-07-01 00:00:00", tz=TZ)

# имена этапов
REGISTRATION = "Регистрация заявки"
CHECK = "Проверка заявки"
REWORK = "Доработка заявки"
MANAGER = "Согласование руководителем"
BUDGET = "Согласование бюджета"
LEGAL = "Проверка договора"
EXEC = "Исполнение заявки"
FINISH = "Завершение"
EXTRA_STAGE = "Внеплановая проверка"

# обязательные этапы успешной заявки
MANDATORY_STAGES = [CHECK, MANAGER, BUDGET, EXEC]
LEGAL_REQUIRED_FOR = "contract"

# стандартный маршрут (известные этапы); всё вне - extra_stage
KNOWN_STAGES = {REGISTRATION, CHECK, REWORK, MANAGER, BUDGET, LEGAL, EXEC, FINISH}

# абсолютный порог для A9 duration_outlier, часы (24 ч = 3 рабочих дня)
DURATION_ABS_MIN_HOURS = 24.0

# роль при закрытии по этапу (A6)
ROLE_BY_STAGE = {
    CHECK: "specialist",
    MANAGER: "manager",
    REWORK: "requester",
    BUDGET: "finance",
    LEGAL: "legal",
    EXEC: "procurement",
}

ANOMALY_COLUMNS = ["ProcessInstanceId", "AnomalyType", "Explanation"]


# ------------------------------ утилиты ------------------------------


def is_blank(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype(str).str.strip().eq("")


def _load_module(name: str, path: Path):
    """Импорт модуля по пути (имя файла начинается с цифры)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# переиспользуем загрузку, сопоставление заданий и calculate_working_hours из 02
_TB = _load_module("typical_behavior", BASE_DIR / "src" / "02_typical_behavior.py")


def request_type_of(group: pd.DataFrame) -> str:
    for value in group["RequestType"]:
        s = str(value).strip()
        if s:
            return s
    return ""


def fmt_ts(value) -> str:
    if value is None or pd.isna(value):
        return "-"
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S %z")


def clean(text: object) -> str:
    """Текст объяснения: только дефис, без переносов строк и вертикальных черт."""
    s = "" if text is None else str(text)
    return s.replace("|", "/").replace("\n", " ").replace("\r", " ").replace("\u2014", "-").strip()


# ------------------------------ детекция ------------------------------


def detect(df: pd.DataFrame) -> list[dict]:
    anomalies: list[dict] = []

    def add(pid: str, atype: str, explanation: str) -> None:
        anomalies.append({
            "ProcessInstanceId": pid,
            "AnomalyType": atype,
            "Explanation": clean(explanation),
        })

    completed = df[df["EventType"].eq("task_completed")].copy()

    # ---- A4 duplicate_task_completion: один TaskId закрыт более одного раза
    tc_nonblank = completed[~is_blank(completed["TaskId"])]
    dup_counts = tc_nonblank.groupby(["ProcessInstanceId", "TaskId"]).size()
    for (pid, tid), cnt in dup_counts[dup_counts > 1].items():
        add(pid, "duplicate_task_completion",
            f"TaskId {tid} закрыт task_completed {int(cnt)} раз(а); одно задание должно закрываться один раз")

    # ---- A5 completion_without_creation: task_completed без task_created по TaskId
    created_ids = set(df.loc[df["EventType"].eq("task_created") & ~is_blank(df["TaskId"]), "TaskId"])
    for _, row in tc_nonblank.iterrows():
        tid = str(row["TaskId"]).strip()
        if tid not in created_ids:
            add(row["ProcessInstanceId"], "completion_without_creation",
                f"Есть task_completed (этап '{row['ActivityName']}', TaskId {tid}), но нет task_created для этого TaskId")

    # ---- A9 duration_outlier: рабочая длительность > Q3 + 3*IQR по ActivityName
    tasks = _TB.match_tasks(df)
    thresholds: dict[str, float] = {}
    if len(tasks):
        for name, grp in tasks.groupby("ActivityName", sort=True):
            v = pd.to_numeric(grp["working_hours"], errors="coerce").dropna()
            if len(v) >= 1:
                q1 = float(v.quantile(0.25))
                q3 = float(v.quantile(0.75))
                iqr = q3 - q1
                thresholds[name] = q3 + 3.0 * iqr
        for _, t in tasks.iterrows():
            name = t["ActivityName"]
            wh = t["working_hours"]
            if (
                name in thresholds
                and pd.notna(wh)
                and float(wh) > thresholds[name]
                and float(wh) > DURATION_ABS_MIN_HOURS
            ):
                add(t["ProcessInstanceId"], "duration_outlier",
                    f"Рабочая длительность задания '{name}' (TaskId {t['TaskId']}) = {float(wh):.2f} ч, "
                    f"выше порога Q3+3*IQR = {thresholds[name]:.2f} ч для этого ActivityName "
                    f"и абсолютного порога {DURATION_ABS_MIN_HOURS:.0f} ч (3 рабочих дня)")

    # ---- A10 event_after_snapshot: события после среза 2026-07-01 00:00 +0300
    after = df[df["Timestamp"].notna() & (df["Timestamp"] > SNAPSHOT)]
    for _, row in after.iterrows():
        add(row["ProcessInstanceId"], "event_after_snapshot",
            f"Событие {row['EventType']} '{row['ActivityName']}' в {fmt_ts(row['Timestamp'])} после среза "
            f"2026-07-01 00:00 +0300")

    # ---- процессные правила (A1, A2, A6, A7, A8)
    for pid, group in df.groupby("ProcessInstanceId", sort=True):
        g = group.sort_values(["EventIndex", "Timestamp"], kind="mergesort").reset_index(drop=True)
        req_type = request_type_of(g)
        g_completed = g[g["EventType"].eq("task_completed")]

        pc = g[g["EventType"].eq("process_completed")]
        process_status = ""
        if len(pc):
            process_status = str(pc["Result"].iloc[-1]).strip()

        # A1 fulfilled_missing_stage
        if process_status == "fulfilled":
            accepted = set(g_completed.loc[g_completed["Result"].eq("accept"), "ActivityName"])
            required = list(MANDATORY_STAGES)
            if req_type == LEGAL_REQUIRED_FOR:
                required.append(LEGAL)
            for stage in required:
                if stage not in accepted:
                    add(pid, "fulfilled_missing_stage",
                        f"У процесса статус fulfilled, но этап '{stage}' не имеет успешного (accept) закрытия")

        # A2 rejected_without_manager_reject
        if process_status == "rejected":
            mgr = g_completed[g_completed["ActivityName"].eq(MANAGER)]
            if len(mgr) == 0:
                add(pid, "rejected_without_manager_reject",
                    "У процесса статус rejected, но нет решения руководителя "
                    f"(этап '{MANAGER}') с результатом reject")
            else:
                last_result = str(mgr.sort_values(["EventIndex", "Timestamp"], kind="mergesort")["Result"].iloc[-1]).strip()
                if last_result != "reject":
                    add(pid, "rejected_without_manager_reject",
                        f"У процесса статус rejected, но последний результат руководителя = '{last_result}', а не reject")

        # A6 role_mismatch
        for _, row in g_completed.iterrows():
            stage = row["ActivityName"]
            expected = ROLE_BY_STAGE.get(stage)
            if expected is not None:
                actual = str(row["Role"]).strip()
                if actual != expected:
                    add(pid, "role_mismatch",
                        f"Этап '{stage}' закрыт ролью '{actual or '-'}', ожидается роль '{expected}' "
                        f"(TaskId {row['TaskId']}, UserId {row['UserId'] or '-'})")

        # A7 user_multiple_roles
        user_roles: dict[str, set[str]] = {}
        for _, row in g.iterrows():
            uid = str(row["UserId"]).strip()
            role = str(row["Role"]).strip()
            if uid and role:
                user_roles.setdefault(uid, set()).add(role)
        for uid, roles in user_roles.items():
            if len(roles) > 1:
                add(pid, "user_multiple_roles",
                    f"UserId {uid} в рамках одного процесса выступает в разных ролях: {sorted(roles)}")

        # A8 extra_stage: одна строка на процесс на этап вне стандартного маршрута
        extra = g[~g["ActivityName"].isin(KNOWN_STAGES)]
        for name, eg in extra.groupby("ActivityName", sort=True):
            roles = sorted({r for r in (str(x).strip() for x in eg["Role"]) if r}) or ["-"]
            add(pid, "extra_stage",
                f"Этап '{name}' вне стандартного маршрута (событий: {int(len(eg))}; роли: {roles}); "
                "требуется ручная проверка и бизнес-обоснование, дополнительные проверки не считаются автоматически нарушением")

    return anomalies


# ------------------------------ main ------------------------------


def main() -> None:
    df = _TB.load_data(RAW_PATH)
    anomalies = detect(df)

    out = pd.DataFrame(anomalies, columns=ANOMALY_COLUMNS)
    if len(out):
        out = (out.drop_duplicates(subset=ANOMALY_COLUMNS)
                  .sort_values(["ProcessInstanceId", "AnomalyType"], kind="mergesort")
                  .reset_index(drop=True))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False, encoding="utf-8", columns=ANOMALY_COLUMNS)

    print(f"Всего аномалий: {len(out)}")
    if len(out):
        print("По типам:")
        for atype, cnt in out["AnomalyType"].value_counts().sort_index().items():
            print(f"  {atype}: {cnt}")
    print(f"Сохранено: {OUT_PATH}")


if __name__ == "__main__":
    main()
