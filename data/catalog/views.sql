CREATE OR REPLACE TABLE dim_season AS SELECT * FROM read_parquet('data/processed/dim_season.parquet');

CREATE OR REPLACE TABLE dim_event AS SELECT * FROM read_parquet('data/processed/dim_event.parquet');

CREATE OR REPLACE TABLE dim_session AS SELECT * FROM read_parquet('data/processed/dim_session.parquet');

CREATE OR REPLACE TABLE dim_circuit AS SELECT * FROM read_parquet('data/processed/dim_circuit.parquet');

CREATE OR REPLACE TABLE dim_driver AS SELECT * FROM read_parquet('data/processed/dim_driver.parquet');

CREATE OR REPLACE TABLE dim_team AS SELECT * FROM read_parquet('data/processed/dim_team.parquet');

CREATE OR REPLACE TABLE dim_driver_season AS SELECT * FROM read_parquet('data/processed/dim_driver_season.parquet');

CREATE OR REPLACE TABLE dim_seat AS SELECT * FROM read_parquet('data/processed/dim_seat.parquet');

CREATE OR REPLACE TABLE dim_driver_contract AS SELECT * FROM read_parquet('data/processed/dim_driver_contract.parquet');

CREATE OR REPLACE TABLE fact_session_results AS SELECT * FROM read_parquet('data/processed/fact_session_results.parquet');

CREATE OR REPLACE TABLE fact_laps AS SELECT * FROM read_parquet('data/processed/fact_laps.parquet');

CREATE OR REPLACE TABLE fact_pit_stops AS SELECT * FROM read_parquet('data/processed/fact_pit_stops.parquet');

CREATE OR REPLACE TABLE fact_driver_entry AS SELECT * FROM read_parquet('data/processed/fact_driver_entry.parquet');

CREATE OR REPLACE TABLE fact_driver_absence AS SELECT * FROM read_parquet('data/processed/fact_driver_absence.parquet');

CREATE OR REPLACE TABLE fact_driver_substitution AS SELECT * FROM read_parquet('data/processed/fact_driver_substitution.parquet');

CREATE OR REPLACE TABLE fact_stints AS SELECT * FROM read_parquet('data/processed/fact_stints.parquet');

CREATE OR REPLACE TABLE fact_weather AS SELECT * FROM read_parquet('data/processed/fact_weather.parquet');

CREATE OR REPLACE TABLE fact_track_status AS SELECT * FROM read_parquet('data/processed/fact_track_status.parquet');

CREATE OR REPLACE TABLE fact_race_control AS SELECT * FROM read_parquet('data/processed/fact_race_control.parquet');

CREATE OR REPLACE TABLE data_coverage AS SELECT * FROM read_csv_auto('data/processed/_meta/coverage.csv', header=true);

CREATE OR REPLACE VIEW v_results AS SELECT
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
               ON en.session_id = r.session_id AND en.driver_id = r.driver_id;

CREATE OR REPLACE VIEW v_laps AS SELECT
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
               ON en.session_id = l.session_id AND en.driver_id = l.driver_id;

CREATE OR REPLACE VIEW v_laps_clean AS SELECT *
        FROM v_laps
        WHERE lap_time_s IS NOT NULL
          AND session_type IN ('R', 'S')
          AND lap_number > 1
          AND pct_of_session_best <= 1.07
          AND COALESCE(is_pit_in_lap, false) = false
          AND COALESCE(is_pit_out_lap, false) = false;

CREATE OR REPLACE VIEW v_race_pace AS WITH pace AS (
        SELECT
            session_id,
            regexp_extract(session_id, '^(\d{4}-\d{2})', 1) AS event_id,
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
    LEFT JOIN dim_team t ON t.season = p.season AND t.team_id = p.team_id;

CREATE OR REPLACE VIEW v_race_results AS SELECT * FROM v_results WHERE session_type = 'R';

CREATE OR REPLACE VIEW v_qualifying_results AS SELECT * FROM v_results WHERE session_type = 'Q';

CREATE OR REPLACE VIEW v_sprint_results AS SELECT * FROM v_results WHERE session_type = 'S';

CREATE OR REPLACE VIEW v_sprint_qualifying_results AS SELECT * FROM v_results WHERE session_type = 'SQ';

CREATE OR REPLACE VIEW v_driver_season AS WITH base AS (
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
        LEFT JOIN dim_team t ON t.season = b.season AND t.team_id = b.team_id;

CREATE OR REPLACE VIEW v_team_season AS WITH base AS (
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
        LEFT JOIN dim_team t ON t.season = b.season AND t.team_id = b.team_id;

CREATE OR REPLACE VIEW v_quali_vs_race AS SELECT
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
        WHERE q.session_type = 'Q';

CREATE OR REPLACE VIEW v_pit_stops AS SELECT
            p.*, e.event_name, e.event_slug, d.code, d.full_name, t.team_name
        FROM fact_pit_stops p
        LEFT JOIN dim_event e ON e.event_id = p.event_id
        LEFT JOIN dim_driver d ON d.driver_id = p.driver_id
        LEFT JOIN dim_team t ON t.season = p.season AND t.team_id = p.team_id;

CREATE OR REPLACE VIEW v_session_coverage AS WITH rc AS (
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
        LEFT JOIN pc ON pc.session_id = s.session_id;

CREATE OR REPLACE VIEW v_driver_points_by_round AS SELECT season, round, driver_id, SUM(points) AS points
        FROM fact_session_results
        WHERE session_type IN ('R', 'S')
        GROUP BY season, round, driver_id;

CREATE OR REPLACE VIEW v_driver_entries AS SELECT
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
        LEFT JOIN fact_driver_substitution sub ON sub.substitution_id = en.substitution_id;

CREATE OR REPLACE VIEW v_substitutions AS SELECT
            s.*, d1.code AS absent_code, d1.full_name AS absent_name,
            d2.code AS substitute_code, d2.full_name AS substitute_name,
            t.team_name, ds.seat_label,
            ht.team_name AS home_team_name
        FROM fact_driver_substitution s
        LEFT JOIN dim_driver d1 ON d1.driver_id = s.absent_driver_id
        LEFT JOIN dim_driver d2 ON d2.driver_id = s.substitute_driver_id
        LEFT JOIN dim_team t ON t.season = s.season AND t.team_id = s.team_id
        LEFT JOIN dim_team ht ON ht.season = s.season AND ht.team_id = s.home_team_id
        LEFT JOIN dim_seat ds ON ds.season = s.season AND ds.seat_id = s.seat_id;

CREATE OR REPLACE VIEW v_race_substitutions AS SELECT * FROM v_substitutions WHERE scope = 'race_weekend';

CREATE OR REPLACE VIEW v_driver_absences AS SELECT
            a.*, d.code, d.full_name, t.team_name, ds.seat_label,
            rd.code AS replacement_code, rd.full_name AS replacement_name
        FROM fact_driver_absence a
        LEFT JOIN dim_driver d ON d.driver_id = a.driver_id
        LEFT JOIN dim_driver rd ON rd.driver_id = a.replacement_driver_id
        LEFT JOIN dim_team t ON t.season = a.season AND t.team_id = a.team_id
        LEFT JOIN dim_seat ds ON ds.season = a.season AND ds.seat_id = a.seat_id;

CREATE OR REPLACE VIEW v_practice_entries AS SELECT * FROM v_driver_entries WHERE is_practice_only = true;

CREATE OR REPLACE VIEW v_seat_occupancy AS SELECT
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
        WHERE en.session_type = 'R';
