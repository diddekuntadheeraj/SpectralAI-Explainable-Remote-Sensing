import contextlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config


@contextlib.contextmanager
def get_connection(db_path: Path = config.DB_PATH):
    """Open a SQLite connection with row-factory enabled and guarantee closing."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Initialize SQLite schema for experiments, XAI metrics, concepts, counterfactuals, and traceability."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                input_mode TEXT NOT NULL,
                image_size INTEGER NOT NULL,
                epochs INTEGER NOT NULL,
                params_count INTEGER NOT NULL,
                train_seconds REAL NOT NULL,
                test_accuracy REAL,
                macro_f1 REAL,
                weighted_f1 REAL,
                ece REAL,
                mean_entropy REAL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS xai_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                method TEXT NOT NULL,
                deletion_auc REAL NOT NULL,
                insertion_auc REAL NOT NULL,
                stability_cosine REAL NOT NULL,
                stability_spearman REAL NOT NULL,
                ms_per_image REAL NOT NULL,
                sample_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS counterfactual_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                original_class TEXT NOT NULL,
                target_class TEXT NOT NULL,
                counterfactual_class TEXT NOT NULL,
                valid INTEGER NOT NULL,
                proximity REAL NOT NULL,
                sparsity REAL NOT NULL,
                plausibility REAL NOT NULL,
                locality REAL NOT NULL,
                stability REAL NOT NULL,
                orig_prob REAL NOT NULL,
                cf_prob REAL NOT NULL,
                details_json TEXT
            );

            CREATE TABLE IF NOT EXISTS traceability (
                gap_id TEXT NOT NULL,
                requirement_id TEXT NOT NULL,
                experiment_name TEXT NOT NULL,
                metric_summary TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (gap_id, requirement_id)
            );

            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                filename TEXT NOT NULL,
                input_mode TEXT NOT NULL,
                band_count INTEGER NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                box_count INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_experiment(record: Dict[str, Any], db_path: Path = config.DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO experiments (
                created_at, model_name, input_mode, image_size, epochs,
                params_count, train_seconds, test_accuracy, macro_f1,
                weighted_f1, ece, mean_entropy, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now(),
                record["model_name"],
                record.get("input_mode", "13-band"),
                int(record.get("image_size", config.IMAGE_SIZE)),
                int(record.get("epochs", 0)),
                int(record.get("params_count", 0)),
                float(record.get("train_seconds", 0.0)),
                record.get("test_accuracy"),
                record.get("macro_f1"),
                record.get("weighted_f1"),
                record.get("ece"),
                record.get("mean_entropy"),
                record.get("notes", ""),
            ),
        )


def log_xai_metrics(rows: List[Dict[str, Any]], db_path: Path = config.DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        for row in rows:
            conn.execute(
                """
                INSERT INTO xai_metrics (
                    created_at, model_name, method, deletion_auc, insertion_auc,
                    stability_cosine, stability_spearman, ms_per_image, sample_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _now(),
                    row["model_name"],
                    row["method"],
                    float(row["deletion_auc"]),
                    float(row["insertion_auc"]),
                    float(row["stability_cosine"]),
                    float(row["stability_spearman"]),
                    float(row["ms_per_image"]),
                    int(row["sample_count"]),
                ),
            )


def log_counterfactual(row: Dict[str, Any], db_path: Path = config.DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO counterfactual_logs (
                created_at, sample_id, model_name, original_class, target_class,
                counterfactual_class, valid, proximity, sparsity, plausibility,
                locality, stability, orig_prob, cf_prob, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now(),
                str(row["sample_id"]),
                row["model_name"],
                row["original_class"],
                row["target_class"],
                row["counterfactual_class"],
                1 if row["valid"] else 0,
                float(row["proximity"]),
                float(row["sparsity"]),
                float(row["plausibility"]),
                float(row["locality"]),
                float(row["stability"]),
                float(row["orig_prob"]),
                float(row["cf_prob"]),
                json.dumps(row.get("details", {})),
            ),
        )


def upsert_traceability(rows: List[Dict[str, str]], db_path: Path = config.DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        for r in rows:
            conn.execute(
                """
                INSERT INTO traceability (
                    gap_id, requirement_id, experiment_name, metric_summary,
                    artifact_path, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(gap_id, requirement_id) DO UPDATE SET
                    experiment_name=excluded.experiment_name,
                    metric_summary=excluded.metric_summary,
                    artifact_path=excluded.artifact_path,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (
                    r["gap_id"],
                    r["requirement_id"],
                    r["experiment_name"],
                    r["metric_summary"],
                    r["artifact_path"],
                    r["status"],
                    _now(),
                ),
            )


def log_analysis(source: str, payload: Dict[str, Any], db_path: Path = config.DB_PATH) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_history (
                created_at, source, filename, input_mode, band_count,
                predicted_class, confidence, box_count, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now(),
                source,
                str(payload.get("filename", "unknown")),
                str(payload.get("input_mode", "unknown")),
                int(payload.get("band_count", 0)),
                str(payload.get("predicted_class", "")),
                float(payload.get("confidence", 0.0)),
                len(payload.get("detections", {}).get("boxes", [])),
                json.dumps(payload),
            ),
        )
        return int(cur.lastrowid)


def get_analysis_by_id(analysis_id: int, db_path: Path = config.DB_PATH) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM analysis_history WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json"))
        return d


def fetch_table(table: str, limit: int = 100, db_path: Path = config.DB_PATH) -> List[Dict[str, Any]]:
    allowed = {"experiments", "xai_metrics", "counterfactual_logs", "traceability", "analysis_history"}
    if table not in allowed:
        raise ValueError(f"Unsupported table: {table}")
    init_db(db_path)
    with get_connection(db_path) as conn:
        order = "gap_id ASC" if table == "traceability" else "id DESC"
        if table == "analysis_history":
            rows = conn.execute(
                "SELECT id, created_at, source, filename, input_mode, band_count, predicted_class, confidence, box_count "
                "FROM analysis_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(f"SELECT * FROM {table} ORDER BY {order} LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
