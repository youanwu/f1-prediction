"""Single source of truth for every processed table.

The schema is deliberately declarative: the same definitions drive
Parquet dtypes, the generated data dictionary, validation and the empty
tables for sources that are not connected yet.

Availability vocabulary
-----------------------
static        metadata that never changes once published
pre_race      known before the race starts (calendar, qualifying, sprint,
              practice results)
post_session  published only after the session that produced it
post_race     published only after the race (kept distinct for emphasis)
generated     computed by this pipeline (status flags, coverage)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DType = Literal[
    "int8", "int16", "int32", "int64",
    "float32", "float64",
    "string", "boolean", "datetime_utc", "date",
]

AVAILABILITY = {
    "static": "静态元数据",
    "pre_race": "赛前可得",
    "post_session": "该会话结束后可得",
    "post_race": "赛后可得",
    "generated": "管线生成",
}

ARROW_TYPES: dict[str, pa.DataType] = {
    "int8": pa.int8(),
    "int16": pa.int16(),
    "int32": pa.int32(),
    "int64": pa.int64(),
    "float32": pa.float32(),
    "float64": pa.float64(),
    "string": pa.string(),
    "boolean": pa.bool_(),
    "datetime_utc": pa.timestamp("ms", tz="UTC"),
    "date": pa.date32(),
}

PANDAS_DTYPES: dict[str, str] = {
    "int8": "Int8",
    "int16": "Int16",
    "int32": "Int32",
    "int64": "Int64",
    "float32": "float32",
    "float64": "float64",
    "string": "string",
    "boolean": "boolean",
    "datetime_utc": "datetime64[ns, UTC]",
    "date": "object",
}


@dataclass(frozen=True)
class Column:
    name: str
    dtype: DType
    description: str
    availability: str = "static"
    nullable: bool = True
    unit: str | None = None


@dataclass(frozen=True)
class Table:
    name: str
    grain: str
    description: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    layer: Literal["dim", "fact"]
    source_note: str = ""

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def column(self, name: str) -> Column:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(f"{self.name} has no column {name!r}")

    def empty_frame(self) -> pd.DataFrame:
        data = {}
        for col in self.columns:
            if col.dtype == "datetime_utc":
                data[col.name] = pd.Series([], dtype="datetime64[ns, UTC]")
            elif col.dtype == "date":
                data[col.name] = pd.Series([], dtype="object")
            else:
                data[col.name] = pd.Series([], dtype=PANDAS_DTYPES[col.dtype])
        return pd.DataFrame(data, columns=self.column_names)

    def cast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce an arbitrary frame to this table's exact columns and dtypes."""
        out = pd.DataFrame(index=df.index)
        for col in self.columns:
            if col.name in df.columns:
                series = df[col.name]
            else:
                series = pd.Series(pd.NA, index=df.index, dtype="object")
            out[col.name] = _cast_series(series, col.dtype)
        return out.loc[:, self.column_names]

    def to_arrow(self, df: pd.DataFrame) -> pa.Table:
        df = self.cast(df)
        arrays = [
            pa.array(df[col.name], type=ARROW_TYPES[col.dtype], from_pandas=True)
            for col in self.columns
        ]
        return pa.Table.from_arrays(arrays, names=list(self.column_names))

    def write_parquet(self, df: pd.DataFrame, path) -> None:
        from .utils import atomic_write_bytes

        table = self.to_arrow(df)
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression="zstd", use_dictionary=True)
        atomic_write_bytes(path, sink.getvalue().to_pybytes())

    def read_parquet(self, path) -> pd.DataFrame:
        return self.cast(pd.read_parquet(path))


def _cast_series(series: pd.Series, dtype: DType) -> pd.Series:
    if dtype == "string":
        out = series.astype("string")
        out = out.str.strip()
        return out.mask(out == "")
    if dtype == "boolean":
        if series.dtype != "boolean":
            if series.dtype == object or isinstance(series.dtype, pd.StringDtype):
                mapping = {
                    "true": True, "false": False, "1": True, "0": False,
                    "yes": True, "no": False,
                }
                out = series.map(
                    lambda v: mapping.get(str(v).strip().lower(), v)
                    if isinstance(v, str) else v
                )
                out = out.astype("boolean")
            else:
                out = series.astype("boolean")
        else:
            out = series
        return out
    if dtype == "datetime_utc":
        # Parquet/Arrow timestamp is millisecond precision here; flooring keeps
        # session times exact (they are published to the second) and prevents
        # microsecond ingestion stamps from breaking the cast.
        parsed = pd.to_datetime(series, utc=True, errors="coerce").dt.floor("ms")
        return parsed.astype("datetime64[ns, UTC]")
    if dtype == "date":
        parsed = pd.to_datetime(series, errors="coerce")
        return parsed.dt.date
    if dtype.startswith("int"):
        numeric = pd.to_numeric(series, errors="coerce")
        # NaN stays NaN; Astype converts 1.0 -> 1 and preserves <NA>.
        return numeric.astype(PANDAS_DTYPES[dtype])
    if dtype.startswith("float"):
        return pd.to_numeric(series, errors="coerce").astype(PANDAS_DTYPES[dtype])
    raise ValueError(f"Unsupported dtype {dtype!r}")


def _c(name, dtype, description, availability="static", nullable=True, unit=None) -> Column:
    return Column(name, dtype, description, availability, nullable, unit)


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------

DIM_SEASON = Table(
    name="dim_season",
    grain="season",
    description="赛季一行；用于按赛季切片和判断赛季是否完整。",
    layer="dim",
    primary_key=("season",),
    columns=(
        _c("season", "int16", "赛季年份"),
        _c("rounds", "int16", "锦标赛分站数"),
        _c("sprint_rounds", "int16", "冲刺赛分站数"),
        _c("first_race_utc", "datetime_utc", "首站正赛开始（UTC）"),
        _c("last_race_utc", "datetime_utc", "末站正赛开始（UTC）"),
        _c("is_complete", "boolean", "全部分站是否已有正赛结果", "generated"),
    ),
)

DIM_EVENT = Table(
    name="dim_event",
    grain="season, round",
    description="分站维度；event_id 是事实表连接的主键。",
    layer="dim",
    primary_key=("event_id",),
    columns=(
        _c("event_id", "string", "赛事键，如 2026-01"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号，1 起"),
        _c("event_slug", "string", "人类可读键，如 2026-01-australian-grand-prix"),
        _c("event_name", "string", "分站名，如 Australian Grand Prix"),
        _c("official_name", "string", "官方全名"),
        _c("circuit_id", "string", "赛道键，连接 dim_circuit"),
        _c("country", "string", "国家/地区"),
        _c("location", "string", "举办城市"),
        _c("event_date", "date", "正赛比赛日（UTC 日期口径）", "static"),
        _c("event_format", "string", "conventional 或 sprint_qualifying"),
        _c("is_sprint", "boolean", "是否为冲刺赛周末"),
        _c("first_session_utc", "datetime_utc", "周末首个会话开始（UTC）"),
        _c("last_session_utc", "datetime_utc", "周末最后一个会话开始（UTC）"),
    ),
)

DIM_SESSION = Table(
    name="dim_session",
    grain="session_id",
    description="会话维度：FP/Q/SQ/S/R 的时间、状态与数据覆盖标记。",
    layer="dim",
    primary_key=("session_id",),
    columns=(
        _c("session_id", "string", "会话键，如 2026-01-Q"),
        _c("event_id", "string", "所属分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("session_type", "string", "FP1/FP2/FP3/SQ/S/Q/R"),
        _c("session_name", "string", "官方名称，如 Practice 1"),
        _c("session_order", "int8", "周末内顺序，1 起"),
        _c("is_sprint_weekend", "boolean", "所属周末是否为冲刺赛周末"),
        _c("start_utc", "datetime_utc", "计划开始时间（UTC，非实际发车时间）"),
        _c("expected_duration_min", "int16", "名义时长（分钟），用于判断是否应已有数据"),
        _c("data_status", "string", "complete/in_progress/scheduled/missing/missing_source", "generated"),
        _c("data_note", "string", "缺数原因或派生说明", "generated"),
        _c("data_source", "string", "该会话事实数据的主要来源", "generated"),
        _c("has_results", "boolean", "是否已有名次数据", "generated"),
        _c("has_laps", "boolean", "是否已有圈速数据", "generated"),
        _c("has_pit_stops", "boolean", "是否已有进站数据", "generated"),
        _c("has_weather", "boolean", "是否已有天气数据", "generated"),
        _c("has_track_status", "boolean", "是否已有赛道状态数据", "generated"),
        _c("has_race_control", "boolean", "是否已有赛会消息数据", "generated"),
    ),
)

DIM_CIRCUIT = Table(
    name="dim_circuit",
    grain="circuit_id",
    description="赛道维度。",
    layer="dim",
    primary_key=("circuit_id",),
    columns=(
        _c("circuit_id", "string", "赛道键"),
        _c("circuit_name", "string", "赛道全名"),
        _c("locality", "string", "城市"),
        _c("country", "string", "国家/地区"),
        _c("lat", "float64", "纬度", unit="deg"),
        _c("lon", "float64", "经度", unit="deg"),
        _c("altitude_m", "float64", "海拔（免费源未提供，保留列）", unit="m"),
        _c("url", "string", "参考链接"),
    ),
)

DIM_DRIVER = Table(
    name="dim_driver",
    grain="driver_id",
    description="车手维度；driver_id 采用 Jolpica/Ergast 的稳定 driverId。",
    layer="dim",
    primary_key=("driver_id",),
    columns=(
        _c("driver_id", "string", "车手稳定键，如 max_verstappen"),
        _c("code", "string", "三字母缩写，如 VER"),
        _c("number", "int16", "正式车手车号；储备车手可能跨队使用不同号码，出场车号见 fact_driver_entry.driver_number"),
        _c("first_name", "string", "名"),
        _c("last_name", "string", "姓"),
        _c("full_name", "string", "全名"),
        _c("nationality", "string", "国籍"),
        _c("date_of_birth", "date", "出生日期"),
        _c("url", "string", "参考链接"),
    ),
)

DIM_TEAM = Table(
    name="dim_team",
    grain="season, team_id",
    description="车队维度，按赛季保留名称（车队更名不会污染历史）。",
    layer="dim",
    primary_key=("season", "team_id"),
    columns=(
        _c("season", "int16", "赛季"),
        _c("team_id", "string", "车队稳定键，如 red_bull"),
        _c("team_name", "string", "该赛季车队名"),
        _c("nationality", "string", "车队国籍"),
        _c("url", "string", "参考链接"),
    ),
)

DIM_DRIVER_SEASON = Table(
    name="dim_driver_season",
    grain="season, driver_id, team_id",
    description="车手-赛季-车队关系；中途换队会产生多行，便于按车队聚合。",
    layer="dim",
    primary_key=("season", "driver_id", "team_id"),
    columns=(
        _c("season", "int16", "赛季"),
        _c("driver_id", "string", "车手"),
        _c("team_id", "string", "车队"),
        _c("code", "string", "三字母缩写"),
        _c("number", "int16", "正式车手车号；储备车手可能跨队使用不同号码，出场车号见 fact_driver_entry.driver_number"),
        _c("first_round", "int16", "首次代表该车队出赛的分站"),
        _c("last_round", "int16", "最后一次代表该车队出赛的分站"),
        _c("rounds_entered", "int16", "代表该车队出赛的分站数（正赛/冲刺有记录）", "generated"),
        _c("rounds_classified", "int16", "其中获得正式名次的分站数", "generated"),
    ),
)

DIM_SEAT = Table(
    name="dim_seat",
    grain="season, seat_id",
    description=(
        "车队正式席位（基线）。每个车队 2 个席位；代打/换人不会改席位，"
        "只改该席位的实际占用者，具体见 fact_driver_entry。"
    ),
    layer="dim",
    primary_key=("season", "seat_id"),
    columns=(
        _c("season", "int16", "赛季"),
        _c("seat_id", "string", "席位键，如 red_bull-2"),
        _c("team_id", "string", "所属车队"),
        _c("seat_label", "string", "人类可读席位名"),
        _c("regular_driver_id", "string", "该席位的常规车手（基线）"),
        _c("start_round", "int16", "基线生效起始分站"),
        _c("end_round", "int16", "基线生效结束分站"),
        _c("source", "string", "数据来源"),
        _c("notes", "string", "备注"),
    ),
)

DIM_DRIVER_CONTRACT = Table(
    name="dim_driver_contract",
    grain="season, driver_id, team_id, role",
    description=(
        "车手-车队合同/角色（race/reserve/test/practice）。"
        "练习赛代打可能临时代表其他车队，以 fact_driver_entry.team_id 为准。"
    ),
    layer="dim",
    primary_key=("season", "driver_id", "team_id", "role"),
    columns=(
        _c("season", "int16", "赛季"),
        _c("driver_id", "string", "车手"),
        _c("team_id", "string", "合同车队"),
        _c("role", "string", "race/reserve/test/practice"),
        _c("start_round", "int16", "合同起始分站"),
        _c("end_round", "int16", "合同结束分站"),
        _c("is_primary", "boolean", "是否为正式比赛席位"),
        _c("source", "string", "数据来源"),
        _c("notes", "string", "备注（如可代表多支车队）"),
    ),
)

# ---------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------

FACT_SESSION_RESULTS = Table(
    name="fact_session_results",
    grain="session_id, driver_id",
    description=(
        "会话名次事实。覆盖 R/Q/S，以及由 Sprint 发车位反推的 SQ。"
        "Q/S/SQ 相对于正赛是赛前可得；R 为赛后可得。"
        "常规/代打/练习赛标签见 fact_driver_entry 或 v_results。"
    ),
    layer="fact",
    primary_key=("session_id", "driver_id"),
    columns=(
        _c("session_id", "string", "会话"),
        _c("event_id", "string", "分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("session_type", "string", "R/Q/S/SQ"),
        _c("driver_id", "string", "车手"),
        _c("team_id", "string", "车队"),
        _c("position", "int16", "官方名次；0 表示维修区发车（仅 SQ 派生时可能出现）", "post_session"),
        _c("position_text", "string", "官方名次文本（含 R/NC/DSQ 等）", "post_session"),
        _c("grid_position", "int16", "发车位；0 表示维修区发车", "post_session"),
        _c("is_pit_lane_start", "boolean", "是否维修区发车", "post_session"),
        _c("points", "float32", "获得积分", "post_session", unit="pts"),
        _c("status", "string", "官方状态文本，如 Finished / +1 Lap / Retired", "post_session"),
        _c("status_code", "string", "归一化状态码", "post_session"),
        _c("laps_completed", "int16", "完成圈数", "post_session"),
        _c("race_time_s", "float64", "领跑圈完赛者官方总用时；lapped/DNF 为空", "post_session", unit="s"),
        _c("gap_to_winner_s", "float64", "与冠军总时间差；仅领跑圈完赛者，lapped 为空", "post_session", unit="s"),
        _c("time_str", "string", "展示用时间/差距字符串", "post_session"),
        _c("fastest_lap_rank", "int16", "最快圈排名", "post_session"),
        _c("fastest_lap_number", "int16", "最快圈圈号", "post_session"),
        _c("fastest_lap_s", "float64", "最快圈用时", "post_session", unit="s"),
        _c("fastest_lap_speed_kph", "float32", "最快圈平均速度（免费源未提供）", "post_session", unit="km/h"),
        _c("q1_s", "float64", "Q1 最快圈（仅 Q）", "post_session", unit="s"),
        _c("q2_s", "float64", "Q2 最快圈（仅 Q）", "post_session", unit="s"),
        _c("q3_s", "float64", "Q3 最快圈（仅 Q）", "post_session", unit="s"),
        _c("is_classified", "boolean", "是否进入官方分类", "post_session"),
        _c("is_dnf", "boolean", "是否退赛（不含 DNS/DSQ）", "post_session"),
        _c("is_dns", "boolean", "是否未发车", "post_session"),
        _c("is_dsq", "boolean", "是否取消资格", "post_session"),
        _c("is_derived", "boolean", "是否为派生记录（SQ 来自 Sprint 发车位）", "generated"),
        _c("data_quality", "string", "official / derived / partial", "generated"),
        _c("source", "string", "数据来源"),
        _c("ingested_at_utc", "datetime_utc", "抓取时间"),
    ),
)

FACT_LAPS = Table(
    name="fact_laps",
    grain="session_id, driver_id, lap_number",
    description=(
        "逐圈事实（长表）。Jolpica 提供比赛圈速与当圈位置；"
        "sector/compound/tyre_life 等列预留给 OpenF1/FastF1 计时源，未接入时为空。"
        "常规/代打/练习赛标签见 v_laps 或 fact_driver_entry。"
    ),
    layer="fact",
    primary_key=("session_id", "driver_id", "lap_number"),
    columns=(
        _c("session_id", "string", "会话"),
        _c("event_id", "string", "分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("session_type", "string", "会话类型"),
        _c("driver_id", "string", "车手"),
        _c("team_id", "string", "车队"),
        _c("lap_number", "int16", "圈号", "post_session"),
        _c("position", "int16", "该圈结束时的名次", "post_session"),
        _c("lap_time_s", "float64", "圈速（秒）", "post_session", unit="s"),
        _c("lap_time_str", "string", "圈速展示字符串", "post_session"),
        _c("lap_start_utc", "datetime_utc", "该圈开始时间（UTC）；OpenF1 提供，Jolpica 圈速无此字段", "post_session"),
        _c("sector1_s", "float64", "第一计时段", "post_session", unit="s"),
        _c("sector2_s", "float64", "第二计时段", "post_session", unit="s"),
        _c("sector3_s", "float64", "第三计时段", "post_session", unit="s"),
        _c("speed_trap_kph", "float32", "测速点速度", "post_session", unit="km/h"),
        _c("compound", "string", "轮胎配方（SOFT/MEDIUM/HARD/INTER/WET）", "post_session"),
        _c("tyre_life_laps", "int16", "轮胎已使用圈数", "post_session", unit="laps"),
        _c("stint_number", "int16", " stint 序号", "post_session"),
        _c("is_pit_in_lap", "boolean", "是否进站圈", "post_session"),
        _c("is_pit_out_lap", "boolean", "是否出站圈", "post_session"),
        _c("is_accurate", "boolean", "计时是否可信（源标记）", "post_session"),
        _c("is_deleted", "boolean", "圈速是否被删除", "post_session"),
        _c("track_status", "string", "该圈赛道状态（绿旗/黄旗/SC 等）", "post_session"),
        _c("source", "string", "数据来源"),
        _c("ingested_at_utc", "datetime_utc", "抓取时间"),
    ),
)

FACT_PIT_STOPS = Table(
    name="fact_pit_stops",
    grain="session_id, driver_id, stop_number",
    description="进站事实（正赛）。",
    layer="fact",
    primary_key=("session_id", "driver_id", "stop_number"),
    columns=(
        _c("session_id", "string", "会话"),
        _c("event_id", "string", "分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("driver_id", "string", "车手"),
        _c("team_id", "string", "车队"),
        _c("stop_number", "int16", "第几次进站", "post_session"),
        _c("lap_number", "int16", "进站圈号", "post_session"),
        _c("duration_s", "float64", "进站总耗时", "post_session", unit="s"),
        _c("duration_str", "string", "进站耗时展示字符串", "post_session"),
        _c("local_time_str", "string", "进站时刻（比赛当地时间，HH:MM:SS）", "post_session"),
        _c("source", "string", "数据来源"),
        _c("ingested_at_utc", "datetime_utc", "抓取时间"),
    ),
)

FACT_DRIVER_ENTRY = Table(
    name="fact_driver_entry",
    grain="session_id, driver_id",
    description=(
        "车手参赛事实：每个会话每位实际出场车手一行，并打上常规/代打/练习赛标签。"
        "这是给 fact_session_results / fact_laps 做标记的核心表。"
    ),
    layer="fact",
    primary_key=("session_id", "driver_id"),
    columns=(
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("event_id", "string", "分站"),
        _c("session_id", "string", "会话"),
        _c("session_type", "string", "FP1/FP2/FP3/SQ/S/Q/R"),
        _c("driver_id", "string", "车手"),
        _c("team_id", "string", "本次出场代表的车队"),
        _c("seat_id", "string", "占用的席位（基线席位）", "generated"),
        _c("driver_number", "int16", "本次出场使用的车号"),
        _c("entry_role", "string", "race_regular/race_substitute/practice_only/unknown", "generated"),
        _c("is_regular", "boolean", "是否为该席位的常规车手", "generated"),
        _c("is_race_substitute", "boolean", "是否为正赛代打", "generated"),
        _c("is_practice_only", "boolean", "是否只参加练习赛、未参加该周末正赛", "generated"),
        _c("is_practice_substitute", "boolean", "是否在练习赛中替常规车手出场", "generated"),
        _c("replacement_for", "string", "直接替代的车手", "generated"),
        _c("absence_root", "string", "缺席链的根因车手（如 Hadjar）", "generated"),
        _c("cascade_depth", "int8", "代打层级：0 常规，1 直接，2 连锁", "generated"),
        _c("is_cross_team", "boolean", "是否跨车队代打", "generated"),
        _c("home_team_id", "string", "替补车手的所属/合同车队", "generated"),
        _c("substitution_id", "string", "关联 fact_driver_substitution", "generated"),
        _c("reason_code", "string", "regular/injury/injury_cascade/rookie_practice/reserve_practice/...", "generated"),
        _c("reason_text", "string", "人类可读原因", "generated"),
        _c("source", "string", "jolpica_results/openf1_drivers/curated"),
        _c("ingested_at_utc", "datetime_utc", "构建时间"),
    ),
)

FACT_DRIVER_ABSENCE = Table(
    name="fact_driver_absence",
    grain="season, round, session_type, driver_id",
    description=(
        "缺席事实：常规车手/席位在某站或某个练习赛没有出场的记录。"
        "session_type='ALL' 表示整个周末；FP1/FP2/FP3 表示单项练习赛。"
    ),
    layer="fact",
    primary_key=("season", "round", "session_type", "driver_id"),
    columns=(
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("session_type", "string", "ALL/FP1/FP2/FP3"),
        _c("team_id", "string", "缺席席位所属车队"),
        _c("seat_id", "string", "缺席席位"),
        _c("driver_id", "string", "缺席车手"),
        _c("reason_code", "string", "injury/promoted_to_cover/practice_rest/...", "generated"),
        _c("reason_text", "string", "人类可读原因", "generated"),
        _c("replacement_driver_id", "string", "替代者（若有）"),
        _c("substitution_id", "string", "关联代打记录"),
        _c("source", "string", "curated/derived"),
        _c("ingested_at_utc", "datetime_utc", "构建时间"),
    ),
)

FACT_DRIVER_SUBSTITUTION = Table(
    name="fact_driver_substitution",
    grain="substitution_id",
    description=(
        "代打分类表：正赛代打（injury_cover / cascade_cover）和练习赛代打"
        "（rookie_practice / reserve_practice）。父子记录表达连锁换人。"
    ),
    layer="fact",
    primary_key=("substitution_id",),
    columns=(
        _c("season", "int16", "赛季"),
        _c("substitution_id", "string", "代打键，如 S2026-R12-red_bull-2"),
        _c("scope", "string", "race_weekend/practice"),
        _c("team_id", "string", "发生代打的车队"),
        _c("seat_id", "string", "发生代打的席位"),
        _c("absent_driver_id", "string", "被替代的车手"),
        _c("substitute_driver_id", "string", "替代车手"),
        _c("start_round", "int16", "起始分站"),
        _c("end_round", "int16", "结束分站"),
        _c("session_type", "string", "ALL（正赛周末）或 FP1/FP2/FP3"),
        _c("substitution_kind", "string", "injury_cover/cascade_cover/rookie_practice/reserve_practice/...", "generated"),
        _c("mechanism", "string", "sister_team_promotion/reserve_callup/practice_loan/...", "generated"),
        _c("reason_code", "string", "injury/injury_cascade/rookie_practice/reserve_practice/...", "generated"),
        _c("reason_text", "string", "人类可读原因", "generated"),
        _c("cascade_depth", "int8", "1 直接代打；2 连锁代打", "generated"),
        _c("parent_substitution_id", "string", "父代打（连锁时）", "generated"),
        _c("absence_root", "string", "缺席链根因车手", "generated"),
        _c("home_team_id", "string", "替补车手所属车队"),
        _c("is_cross_team", "boolean", "是否跨车队代打"),
        _c("source", "string", "curated/derived"),
        _c("notes", "string", "备注"),
        _c("ingested_at_utc", "datetime_utc", "构建时间"),
    ),
)

FACT_STINTS = Table(
    name="fact_stints",
    grain="session_id, driver_id, stint_number",
    description="轮胎 stint 事实。需要 OpenF1/FastF1 计时源；未接入时为空表。",
    layer="fact",
    primary_key=("session_id", "driver_id", "stint_number"),
    columns=(
        _c("session_id", "string", "会话"),
        _c("event_id", "string", "分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("driver_id", "string", "车手"),
        _c("team_id", "string", "车队"),
        _c("stint_number", "int16", "stint 序号", "post_session"),
        _c("compound", "string", "轮胎配方", "post_session"),
        _c("start_lap", "int16", "起始圈", "post_session"),
        _c("end_lap", "int16", "结束圈", "post_session"),
        _c("tyre_age_at_start", "int16", "起始时轮胎已用圈数", "post_session"),
        _c("laps_count", "int16", "stint 圈数", "post_session"),
        _c("source", "string", "数据来源"),
        _c("ingested_at_utc", "datetime_utc", "抓取时间"),
    ),
)

FACT_WEATHER = Table(
    name="fact_weather",
    grain="session_id, sample_time_utc",
    description="天气采样事实。需要 OpenF1/FastF1 计时源；未接入时为空表。",
    layer="fact",
    primary_key=("session_id", "sample_time_utc"),
    columns=(
        _c("session_id", "string", "会话"),
        _c("event_id", "string", "分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("sample_time_utc", "datetime_utc", "采样时间", "post_session"),
        _c("air_temp_c", "float32", "气温", "post_session", unit="°C"),
        _c("track_temp_c", "float32", "赛道温度", "post_session", unit="°C"),
        _c("humidity_pct", "float32", "相对湿度", "post_session", unit="%"),
        _c("pressure_mbar", "float32", "气压", "post_session", unit="mbar"),
        _c("wind_speed_ms", "float32", "风速", "post_session", unit="m/s"),
        _c("wind_direction_deg", "int16", "风向", "post_session", unit="deg"),
        _c("rainfall", "boolean", "是否降雨", "post_session"),
        _c("source", "string", "数据来源"),
        _c("ingested_at_utc", "datetime_utc", "抓取时间"),
    ),
)

FACT_TRACK_STATUS = Table(
    name="fact_track_status",
    grain="session_id, start_utc",
    description="赛道状态区间（绿旗/黄旗/SC/红旗）。需要计时源；未接入时为空表。",
    layer="fact",
    primary_key=("session_id", "start_utc"),
    columns=(
        _c("session_id", "string", "会话"),
        _c("event_id", "string", "分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("start_utc", "datetime_utc", "状态开始", "post_session"),
        _c("end_utc", "datetime_utc", "状态结束；最后一段为空", "post_session"),
        _c("status_code", "string", "1 绿旗 / 2 黄旗 / 4 SC / 5 红旗 / 6 VSC / 7 VSC 结束", "post_session"),
        _c("status_label", "string", "状态文本", "post_session"),
        _c("source", "string", "数据来源"),
        _c("ingested_at_utc", "datetime_utc", "抓取时间"),
    ),
)

FACT_RACE_CONTROL = Table(
    name="fact_race_control",
    grain="session_id, message_seq",
    description="赛会消息事实。需要计时源；未接入时为空表。",
    layer="fact",
    primary_key=("session_id", "message_seq"),
    columns=(
        _c("session_id", "string", "会话"),
        _c("event_id", "string", "分站"),
        _c("season", "int16", "赛季"),
        _c("round", "int16", "分站序号"),
        _c("message_seq", "int32", "会话内消息序号", "post_session"),
        _c("message_time_utc", "datetime_utc", "消息时间", "post_session"),
        _c("lap_number", "int16", "相关圈号", "post_session"),
        _c("category", "string", "消息类别", "post_session"),
        _c("flag", "string", "旗语", "post_session"),
        _c("scope", "string", "作用范围", "post_session"),
        _c("message", "string", "消息正文", "post_session"),
        _c("driver_id", "string", "相关车手（若有）", "post_session"),
        _c("source", "string", "数据来源"),
        _c("ingested_at_utc", "datetime_utc", "抓取时间"),
    ),
)


SCHEMA: dict[str, Table] = {
    table.name: table
    for table in (
        DIM_SEASON,
        DIM_EVENT,
        DIM_SESSION,
        DIM_CIRCUIT,
        DIM_DRIVER,
        DIM_TEAM,
        DIM_DRIVER_SEASON,
        DIM_SEAT,
        DIM_DRIVER_CONTRACT,
        FACT_SESSION_RESULTS,
        FACT_LAPS,
        FACT_PIT_STOPS,
        FACT_DRIVER_ENTRY,
        FACT_DRIVER_ABSENCE,
        FACT_DRIVER_SUBSTITUTION,
        FACT_STINTS,
        FACT_WEATHER,
        FACT_TRACK_STATUS,
        FACT_RACE_CONTROL,
    )
}

DIM_TABLES = tuple(t.name for t in SCHEMA.values() if t.layer == "dim")
FACT_TABLES = tuple(t.name for t in SCHEMA.values() if t.layer == "fact")
ALL_TABLES = tuple(SCHEMA)


def table(name: str) -> Table:
    return SCHEMA[name]


def validate_schema_definition() -> None:
    """Fail fast on developer mistakes in the declarations above."""
    for name, tbl in SCHEMA.items():
        if name != tbl.name:
            raise ValueError(f"Schema key {name!r} != table name {tbl.name!r}")
        cols = [c.name for c in tbl.columns]
        if len(cols) != len(set(cols)):
            raise ValueError(f"{name}: duplicate column names")
        for key in tbl.primary_key:
            if key not in cols:
                raise ValueError(f"{name}: primary key {key!r} is not a column")
        for col in tbl.columns:
            if col.dtype not in ARROW_TYPES:
                raise ValueError(f"{name}.{col.name}: unknown dtype {col.dtype!r}")
            if col.availability not in AVAILABILITY:
                raise ValueError(f"{name}.{col.name}: unknown availability {col.availability!r}")
    if not set(DIM_TABLES).isdisjoint(FACT_TABLES):
        raise ValueError("dim and fact tables must not overlap")


def write_empty_tables(directory) -> list[str]:
    """Materialize empty fact tables so downstream SQL never breaks."""
    from pathlib import Path

    written = []
    directory = Path(directory)
    for name in FACT_TABLES:
        path = directory / f"{name}.parquet"
        if not path.exists():
            SCHEMA[name].write_parquet(SCHEMA[name].empty_frame(), path)
            written.append(name)
    return written


def dtype_summary() -> dict[str, list[tuple[str, str, str]]]:
    return {
        name: [(c.name, c.dtype, c.description) for c in tbl.columns]
        for name, tbl in SCHEMA.items()
    }


validate_schema_definition()
