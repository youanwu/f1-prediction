"""Build the DuckDB catalog/views and the generated data dictionary.

DuckDB is the EDA entry point: base tables are materialized (small data,
self-contained file) and a set of denormalized views removes the need to
repeat joins in every notebook.
"""

from __future__ import annotations

import logging
import shutil
from typing import Any

import duckdb

from . import SCHEMA_VERSION, schema
from .config import Config
from .utils import atomic_write_json, atomic_write_text, utcnow_iso

LOG = logging.getLogger("f1predict")

VIEWS: dict[str, str] = {
    "v_results": """
        SELECT
            r.session_id, r.event_id, r.season, r.round, r.session_type,
            r.driver_id, r.team_id, r.position, r.position_text,
            r.grid_position, r.is_pit_lane_start, r.points, r.status,
            r.status_code, r.laps_completed, r.race_time_s, r.gap_to_winner_s,
            r.time_str, r.fastest_lap_rank, r.fastest_lap_number,
            r.fastest_lap_s, r.fastest_lap_speed_kph, r.q1_s, r.q2_s, r.q3_s,
            r.is_classified, r.is_dnf, r.is_dns, r.is_dsq, r.is_derived,
            r.data_quality,
            e.event_name, e.event_slug, e.event_format, e.country, e.location,
            e.event_date, s.session_name, s.start_utc, s.data_status,
            d.code, d.full_name, d.nationality AS driver_nationality,
            t.team_name, t.nationality AS team_nationality,
            en.entry_role, en.seat_id, en.is_regular,
            en.is_race_substitute, en.is_practice_only, en.is_practice_substitute,
            en.replacement_for, en.absence_root, en.cascade_depth,
            en.substitution_id, en.home_team_id AS entry_home_team_id,
            en.reason_code AS entry_reason_code
        FROM fact_session_results r
        LEFT JOIN dim_event e ON e.event_id = r.event_id
        LEFT JOIN dim_session s ON s.session_id = r.session_id
        LEFT JOIN dim_driver d ON d.driver_id = r.driver_id
        LEFT JOIN dim_team t ON t.season = r.season AND t.team_id = r.team_id
        LEFT JOIN fact_driver_entry en
               ON en.session_id = r.session_id AND en.driver_id = r.driver_id
    """,
    "v_laps": """
        SELECT
            l.session_id, l.event_id, l.season, l.round, l.session_type,
            l.driver_id, l.team_id, l.lap_number, l.position,
            l.lap_time_s, l.lap_time_str, l.lap_start_utc,
            l.sector1_s, l.sector2_s, l.sector3_s,
            l.speed_trap_kph, l.compound, l.tyre_life_laps, l.stint_number,
            l.is_pit_in_lap, l.is_pit_out_lap, l.is_accurate, l.is_deleted,
            l.track_status,
            e.event_name, e.event_slug, s.session_name,
            d.code, d.full_name, t.team_name,
            en.entry_role, en.seat_id, en.is_regular,
            en.is_race_substitute, en.is_practice_only, en.is_practice_substitute,
            en.replacement_for, en.absence_root, en.cascade_depth,
            en.substitution_id, en.reason_code AS entry_reason_code,
            MIN(l.lap_time_s) OVER (PARTITION BY l.session_id) AS session_best_s,
            l.lap_time_s - MIN(l.lap_time_s) OVER (PARTITION BY l.session_id)
                AS gap_to_session_best_s,
            l.lap_time_s / NULLIF(MIN(l.lap_time_s) OVER (PARTITION BY l.session_id), 0)
                AS pct_of_session_best
        FROM fact_laps l
        LEFT JOIN dim_event e ON e.event_id = l.event_id
        LEFT JOIN dim_session s ON s.session_id = l.session_id
        LEFT JOIN dim_driver d ON d.driver_id = l.driver_id
        LEFT JOIN dim_team t ON t.season = l.season AND t.team_id = l.team_id
        LEFT JOIN fact_driver_entry en
               ON en.session_id = l.session_id AND en.driver_id = l.driver_id
    """,
    "v_laps_clean": """
        SELECT *
        FROM v_laps
        WHERE lap_time_s IS NOT NULL
          AND session_type IN ('R', 'S')
          AND lap_number > 1
          AND pct_of_session_best <= 1.07
          AND COALESCE(is_pit_in_lap, false) = false
          AND COALESCE(is_pit_out_lap, false) = false
    """,
    "v_race_pace": """
        WITH pace AS (
            SELECT
                session_id, season, round, session_type, driver_id, team_id,
                COUNT(*) AS clean_laps,
                median(lap_time_s) AS median_lap_s,
                quantile_cont(lap_time_s, 0.10) AS p10_lap_s,
                quantile_cont(lap_time_s, 0.90) AS p90_lap_s,
                MIN(lap_time_s) AS best_clean_lap_s
            FROM v_laps_clean
            GROUP BY session_id, season, round, session_type, driver_id, team_id
        )
        SELECT
            p.*, e.event_name, e.event_slug, d.code, d.full_name, t.team_name
        FROM pace p
        LEFT JOIN dim_event e ON e.event_id = p.session_id
            OR e.event_id = substr(p.session_id, 1, length(e.event_id))
        LEFT JOIN dim_driver d ON d.driver_id = p.driver_id
        LEFT JOIN dim_team t ON t.season = p.season AND t.team_id = p.team_id
    """,
    "v_race_results": """
        SELECT * FROM v_results WHERE session_type = 'R'
    """,
    "v_qualifying_results": """
        SELECT * FROM v_results WHERE session_type = 'Q'
    """,
    "v_sprint_results": """
        SELECT * FROM v_results WHERE session_type = 'S'
    """,
    "v_sprint_qualifying_results": """
        SELECT * FROM v_results WHERE session_type = 'SQ'
    """,
    "v_driver_season": """
        WITH base AS (
            SELECT
                season, driver_id, team_id,
                COUNT(*) AS starts,
                SUM(CASE WHEN position = 1 THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN position <= 3 THEN 1 ELSE 0 END) AS podiums,
                COALESCE(SUM(points), 0) AS points,
                SUM(CASE WHEN is_dnf THEN 1 ELSE 0 END) AS dnfs,
                AVG(position) AS avg_finish,
                MIN(position) AS best_finish
            FROM fact_session_results
            WHERE session_type = 'R'
            GROUP BY season, driver_id, team_id
        ), subs AS (
            SELECT season, driver_id, team_id, COUNT(*) AS substitute_starts
            FROM fact_driver_entry
            WHERE session_type = 'R' AND is_race_substitute = true
            GROUP BY season, driver_id, team_id
        )
        SELECT b.*, COALESCE(s.substitute_starts, 0) AS substitute_starts,
               d.code, d.full_name, t.team_name
        FROM base b
        LEFT JOIN subs s ON s.season = b.season AND s.driver_id = b.driver_id
                         AND s.team_id = b.team_id
        LEFT JOIN dim_driver d ON d.driver_id = b.driver_id
        LEFT JOIN dim_team t ON t.season = b.season AND t.team_id = b.team_id
    """,
    "v_team_season": """
        WITH base AS (
            SELECT
                season, team_id,
                COUNT(*) AS entries,
                COUNT(DISTINCT driver_id) AS drivers,
                SUM(CASE WHEN position = 1 THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN position <= 3 THEN 1 ELSE 0 END) AS podiums,
                COALESCE(SUM(points), 0) AS points,
                SUM(CASE WHEN is_dnf THEN 1 ELSE 0 END) AS dnfs,
                AVG(position) AS avg_finish
            FROM fact_session_results
            WHERE session_type = 'R'
            GROUP BY season, team_id
        )
        SELECT b.*, t.team_name, t.nationality AS team_nationality
        FROM base b
        LEFT JOIN dim_team t ON t.season = b.season AND t.team_id = b.team_id
    """,
    "v_quali_vs_race": """
        SELECT
            q.season, q.round, q.event_id, q.driver_id,
            q.position AS quali_position,
            r.grid_position,
            r.position AS race_position,
            r.position - q.position AS positions_gained_vs_quali,
            r.grid_position - r.position AS positions_gained_vs_grid,
            e.event_name, d.code,
            en.entry_role, en.is_race_substitute, en.replacement_for
        FROM fact_session_results q
        JOIN fact_session_results r
          ON r.season = q.season
         AND r.round = q.round
         AND r.driver_id = q.driver_id
         AND r.session_type = 'R'
        LEFT JOIN dim_event e ON e.event_id = q.event_id
        LEFT JOIN dim_driver d ON d.driver_id = q.driver_id
        LEFT JOIN fact_driver_entry en
               ON en.session_id = q.session_id AND en.driver_id = q.driver_id
        WHERE q.session_type = 'Q'
    """,
    "v_pit_stops": """
        SELECT
            p.*, e.event_name, e.event_slug, d.code, d.full_name, t.team_name
        FROM fact_pit_stops p
        LEFT JOIN dim_event e ON e.event_id = p.event_id
        LEFT JOIN dim_driver d ON d.driver_id = p.driver_id
        LEFT JOIN dim_team t ON t.season = p.season AND t.team_id = p.team_id
    """,
    "v_session_coverage": """
        WITH rc AS (
            SELECT session_id, COUNT(*) AS results_rows
            FROM fact_session_results GROUP BY session_id
        ), lc AS (
            SELECT session_id, COUNT(*) AS lap_rows FROM fact_laps GROUP BY session_id
        ), pc AS (
            SELECT session_id, COUNT(*) AS pit_rows FROM fact_pit_stops GROUP BY session_id
        )
        SELECT
            s.*, e.event_name, e.event_slug, e.event_format,
            COALESCE(rc.results_rows, 0) AS results_rows,
            COALESCE(lc.lap_rows, 0) AS lap_rows,
            COALESCE(pc.pit_rows, 0) AS pit_rows
        FROM dim_session s
        LEFT JOIN dim_event e ON e.event_id = s.event_id
        LEFT JOIN rc ON rc.session_id = s.session_id
        LEFT JOIN lc ON lc.session_id = s.session_id
        LEFT JOIN pc ON pc.session_id = s.session_id
    """,
    "v_driver_points_by_round": """
        SELECT season, round, driver_id, SUM(points) AS points
        FROM fact_session_results
        WHERE session_type IN ('R', 'S')
        GROUP BY season, round, driver_id
    """,
    "v_driver_entries": """
        SELECT
            en.season, en.round, en.event_id, en.session_id, en.session_type,
            en.driver_id, en.team_id, en.seat_id, ds.seat_label, en.driver_number,
            en.entry_role, en.is_regular, en.is_race_substitute,
            en.is_practice_only, en.is_practice_substitute,
            en.replacement_for, en.absence_root, en.cascade_depth,
            en.is_cross_team, en.home_team_id, en.substitution_id,
            en.reason_code, en.reason_text, en.source,
            e.event_name, e.event_slug, e.event_format,
            s.session_name, s.start_utc,
            d.code, d.full_name, t.team_name,
            ht.team_name AS home_team_name,
            sub.scope AS substitution_scope,
            sub.substitution_kind,
            sub.mechanism AS substitution_mechanism,
            sub.absent_driver_id, sub.substitute_driver_id,
            sub.parent_substitution_id
        FROM fact_driver_entry en
        LEFT JOIN dim_event e ON e.event_id = en.event_id
        LEFT JOIN dim_session s ON s.session_id = en.session_id
        LEFT JOIN dim_driver d ON d.driver_id = en.driver_id
        LEFT JOIN dim_team t ON t.season = en.season AND t.team_id = en.team_id
        LEFT JOIN dim_team ht ON ht.season = en.season AND ht.team_id = en.home_team_id
        LEFT JOIN dim_seat ds ON ds.season = en.season AND ds.seat_id = en.seat_id
        LEFT JOIN fact_driver_substitution sub ON sub.substitution_id = en.substitution_id
    """,
    "v_substitutions": """
        SELECT
            s.*, d1.code AS absent_code, d1.full_name AS absent_name,
            d2.code AS substitute_code, d2.full_name AS substitute_name,
            t.team_name, ds.seat_label,
            ht.team_name AS home_team_name
        FROM fact_driver_substitution s
        LEFT JOIN dim_driver d1 ON d1.driver_id = s.absent_driver_id
        LEFT JOIN dim_driver d2 ON d2.driver_id = s.substitute_driver_id
        LEFT JOIN dim_team t ON t.season = s.season AND t.team_id = s.team_id
        LEFT JOIN dim_team ht ON ht.season = s.season AND ht.team_id = s.home_team_id
        LEFT JOIN dim_seat ds ON ds.season = s.season AND ds.seat_id = s.seat_id
    """,
    "v_race_substitutions": """
        SELECT * FROM v_substitutions WHERE scope = 'race_weekend'
    """,
    "v_driver_absences": """
        SELECT
            a.*, d.code, d.full_name, t.team_name, ds.seat_label,
            rd.code AS replacement_code, rd.full_name AS replacement_name
        FROM fact_driver_absence a
        LEFT JOIN dim_driver d ON d.driver_id = a.driver_id
        LEFT JOIN dim_driver rd ON rd.driver_id = a.replacement_driver_id
        LEFT JOIN dim_team t ON t.season = a.season AND t.team_id = a.team_id
        LEFT JOIN dim_seat ds ON ds.season = a.season AND ds.seat_id = a.seat_id
    """,
    "v_practice_entries": """
        SELECT * FROM v_driver_entries WHERE is_practice_only = true
    """,
    "v_seat_occupancy": """
        SELECT
            en.season, en.round, en.event_id, en.session_id, en.session_type,
            en.seat_id, ds.seat_label, en.team_id, t.team_name,
            en.driver_id, d.code, d.full_name, en.driver_number,
            en.entry_role, en.is_race_substitute, en.replacement_for,
            en.absence_root, en.cascade_depth
        FROM fact_driver_entry en
        LEFT JOIN dim_event e ON e.event_id = en.event_id
        LEFT JOIN dim_team t ON t.season = en.season AND t.team_id = en.team_id
        LEFT JOIN dim_seat ds ON ds.season = en.season AND ds.seat_id = en.seat_id
        LEFT JOIN dim_driver d ON d.driver_id = en.driver_id
        WHERE en.session_type = 'R'
    """,
}

# The v_race_pace join above uses a non-equi fallback; keep it simple and
# correct by rewriting it to join on event_id extracted in the CTE.
VIEWS["v_race_pace"] = """
    WITH pace AS (
        SELECT
            session_id,
            regexp_extract(session_id, '^(\\d{4}-\\d{2})', 1) AS event_id,
            season, round, session_type, driver_id, team_id,
            COUNT(*) AS clean_laps,
            median(lap_time_s) AS median_lap_s,
            quantile_cont(lap_time_s, 0.10) AS p10_lap_s,
            quantile_cont(lap_time_s, 0.90) AS p90_lap_s,
            MIN(lap_time_s) AS best_clean_lap_s
        FROM v_laps_clean
        GROUP BY session_id, event_id, season, round, session_type, driver_id, team_id
    )
    SELECT
        p.*, e.event_name, e.event_slug, d.code, d.full_name, t.team_name
    FROM pace p
    LEFT JOIN dim_event e ON e.event_id = p.event_id
    LEFT JOIN dim_driver d ON d.driver_id = p.driver_id
    LEFT JOIN dim_team t ON t.season = p.season AND t.team_id = p.team_id
"""


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _table_row_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    counts = {}
    for name in schema.ALL_TABLES:
        counts[name] = int(con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
    return counts


def _data_dictionary(config: Config, counts: dict[str, int]) -> str:
    lines = [
        "# 数据字典（自动生成）",
        "",
        f"> 由 `python -m f1predict catalog` 生成于 {utcnow_iso()}；"
        f"schema_version={SCHEMA_VERSION}。不要手改。",
        "",
        "## 可用性标记",
        "",
        "| 标记 | 含义 |",
        "|---|---|",
        "| static | 静态元数据 |",
        "| pre_race | 赛前可得（日历、排位、冲刺、练习） |",
        "| post_session | 该会话结束后可得 |",
        "| post_race | 赛后可得 |",
        "| generated | 管线生成 |",
        "",
        "## 表一览",
        "",
        "| 表 | 层 | 粒度 | 主键 | 行数 | 说明 |",
        "|---|---|---|---|---:|---|",
    ]
    for name, tbl in schema.SCHEMA.items():
        pk = ", ".join(tbl.primary_key)
        lines.append(
            f"| `{name}` | {tbl.layer} | {tbl.grain} | `{pk}` | {counts.get(name, 0)} | {tbl.description} |"
        )

    for name, tbl in schema.SCHEMA.items():
        lines += [
            "",
            f"## `{name}`",
            "",
            f"- 粒度：{tbl.grain}",
            f"- 主键：`{', '.join(tbl.primary_key)}`",
            f"- 说明：{tbl.description}",
            f"- 行数：{counts.get(name, 0)}",
        ]
        if tbl.source_note:
            lines.append(f"- 数据源备注：{tbl.source_note}")
        lines += [
            "",
            "| 列 | 类型 | 单位 | 可用性 | 可空 | 说明 |",
            "|---|---|---|---|---|---|",
        ]
        for col in tbl.columns:
            unit = col.unit or ""
            nullable = "是" if col.nullable else "否"
            lines.append(
                f"| `{col.name}` | {col.dtype} | {unit} | {col.availability} | {nullable} | {col.description} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_catalog(config: Config) -> dict[str, Any]:
    """(Re)create the DuckDB file, views, coverage table and data dictionary."""
    config.paths.ensure()
    processed = config.paths.processed
    missing = [n for n in schema.ALL_TABLES if not (processed / f"{n}.parquet").exists()]
    if missing:
        raise RuntimeError(f"Missing processed tables: {missing}. Run `f1predict build` first.")

    db_path = config.paths.catalog / "f1.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute("SET TimeZone='UTC'")
    sql_statements: list[str] = []
    try:
        for name in schema.ALL_TABLES:
            path = (processed / f"{name}.parquet").resolve()
            stmt = (
                f"CREATE OR REPLACE TABLE {name} AS "
                f"SELECT * FROM read_parquet({_quote(str(path))})"
            )
            con.execute(stmt)
            sql_statements.append(stmt + ";")

        coverage_path = processed / "_meta" / "coverage.csv"
        if coverage_path.exists():
            stmt = (
                "CREATE OR REPLACE TABLE data_coverage AS "
                f"SELECT * FROM read_csv_auto({_quote(str(coverage_path.resolve()))}, header=true)"
            )
            con.execute(stmt)
            sql_statements.append(stmt + ";")

        for view, body in VIEWS.items():
            stmt = f"CREATE OR REPLACE VIEW {view} AS {body.strip()}"
            con.execute(stmt)
            sql_statements.append(stmt + ";")

        counts = _table_row_counts(con)
        view_names = [row[0] for row in con.execute(
            "SELECT view_name FROM duckdb_views() WHERE NOT internal ORDER BY view_name"
        ).fetchall()]
        LOG.info("Catalog: %d tables, %d views", len(counts), len(view_names))
    finally:
        con.close()

    atomic_write_text(config.paths.catalog / "views.sql", "\n\n".join(sql_statements) + "\n")

    if (processed / "_meta" / "coverage.csv").exists():
        shutil.copy2(processed / "_meta" / "coverage.csv", config.paths.catalog / "coverage.csv")
    if (processed / "_meta" / "manifest.json").exists():
        shutil.copy2(processed / "_meta" / "manifest.json", config.paths.catalog / "manifest.json")

    schema_json = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": utcnow_iso(),
        "tables": {
            name: {
                "layer": tbl.layer,
                "grain": tbl.grain,
                "description": tbl.description,
                "primary_key": list(tbl.primary_key),
                "rows": counts.get(name, 0),
                "columns": [
                    {
                        "name": c.name,
                        "dtype": c.dtype,
                        "unit": c.unit,
                        "availability": c.availability,
                        "nullable": c.nullable,
                        "description": c.description,
                    }
                    for c in tbl.columns
                ],
            }
            for name, tbl in schema.SCHEMA.items()
        },
    }
    atomic_write_json(config.paths.catalog / "schema.json", schema_json)

    docs_dir = config.paths.root / "docs"
    atomic_write_text(docs_dir / "DATA_DICTIONARY.md", _data_dictionary(config, counts))

    info = {
        "database": str(db_path.relative_to(config.paths.root)),
        "tables": counts,
        "views": view_names,
        "generated_at_utc": utcnow_iso(),
    }
    atomic_write_json(config.paths.catalog / "catalog.json", info)
    return info


def connect(config: Config) -> duckdb.DuckDBPyConnection:
    """Open the catalog read-only-ish; the caller owns the connection."""
    db_path = config.paths.catalog / "f1.duckdb"
    if not db_path.exists():
        raise FileNotFoundError(
            f"{db_path} not found. Run `python -m f1predict catalog` first."
        )
    con = duckdb.connect(str(db_path), read_only=True)
    con.execute("SET TimeZone='UTC'")
    return con
