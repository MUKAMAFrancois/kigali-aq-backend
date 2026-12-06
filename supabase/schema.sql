-- =============================================================================
--  Kigali mobile air-quality monitoring — Supabase schema
--  Run once in Supabase: SQL Editor -> New query -> paste -> Run.
--  Safe to re-run (IF NOT EXISTS / OR REPLACE everywhere).
--
--  Upgrading from the 40-column sensor_readings_v2 table? Run migrate_v3.sql
--  FIRST, then this file.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. Device readings (one row every 30 s)
--
--    These are exactly the variables defined in the research proposal. Anything
--    derived from them -- AQI category, road segment, lags, rolling means,
--    time-of-day features -- is computed in the pipeline and deliberately NOT
--    stored, so the table stays a record of what the device measured.
--
--    Identity is (device_id, datetime). There is no boot id or sequence number:
--    the device samples on a 30 s grid, so the timestamp identifies the row.
--    Re-sending a row is therefore idempotent.
-- ---------------------------------------------------------------------------
create table if not exists public.air_quality_readings (
  device_id   text        not null,
  datetime    timestamptz not null,       -- device clock (GPS), snapped to the 30 s grid
  corridor    text        not null,       -- monitoring corridor being ridden, C1..C5
  latitude    double precision,
  longitude   double precision,
  pm25        real,                       -- ug/m3
  pm10        real,                       -- ug/m3
  so2         real,                       -- ppm
  co2         real,                       -- ppm
  co          real,                       -- ppm
  no2         real,                       -- ppm
  temperature real,                       -- degC
  humidity    real,                       -- %
  pressure    real,                       -- hPa (~840 at Kigali's altitude, not 1013)
  -- Whether the position above was measured or assumed. A stationary device's GPS
  -- may never fix (AQ_Station is indoors), and section 1b fills those rows in from
  -- its known location so they are usable downstream. This column is what keeps
  -- that from being mistaken for a working GPS: 'gps' means the device reported it,
  -- 'configured' means we did, null means there is no position at all.
  position_source text,
  constraint air_quality_readings_pk primary key (device_id, datetime),
  constraint air_quality_readings_position_source
    check (position_source is null or position_source in ('gps', 'configured')),
  -- A device whose clock is wrong is worse than a device that is silent. On
  -- 2026-12-03 the station stored 37 readings stamped 1933-11-25 — a two-digit year
  -- read into the wrong century. Nothing failed: the rows inserted, returned 201, and
  -- then never appeared anywhere, because every query in the API windows on `datetime`.
  -- A silent device gets noticed in minutes; this was invisible.
  --
  -- So the database refuses what it cannot have produced. The floor is the month the
  -- hardware was first deployed, the ceiling leaves room for a clock that is fast
  -- rather than wrong. A rejected insert is a 400 the device prints, which is the
  -- outcome worth having.
  --
  -- Both bounds are constants: a CHECK may only use immutable expressions, so now()
  -- is not available here. The ceiling is the 32-bit time_t limit the firmware formats
  -- with, which is the same bound the device now enforces on itself.
  constraint air_quality_readings_plausible_time
    check (datetime >= timestamptz '2026-01-01Z' and datetime < timestamptz '2038-01-01Z')
);

-- The primary key already serves "latest readings for one device"
-- (where device_id = ? order by datetime desc). This second index is for
-- scans across devices, e.g. the retraining cutoff.
create index if not exists air_quality_readings_time on public.air_quality_readings (datetime desc);

-- Snap incoming timestamps to the 30 s sampling grid.
--
-- The device aims for one sample every 30 s but its clock jitters by a second
-- or two, and a GPS re-sync can step it. Without snapping, no two timestamps
-- ever match, so the primary key would never reject a duplicate and "how many
-- readings are missing?" would have no denominator. Snapping makes the key a
-- real idempotency key and makes the completeness statistics exact integers.
--
-- This runs BEFORE the uniqueness check, so a wobbling clock gets its row
-- snapped rather than rejected. If you would rather the device contract were
-- enforced loudly, drop the trigger and add instead:
--   alter table public.air_quality_readings
--     add constraint air_quality_readings_on_grid
--     check (extract(epoch from datetime)::bigint % 30 = 0);
create or replace function public.snap_datetime_to_grid() returns trigger
language plpgsql as $$
begin
  -- floor(x/30 + 0.5) * 30 — round half up, matching aqml.data.quantise()
  new.datetime := to_timestamp(floor(extract(epoch from new.datetime) / 30.0 + 0.5) * 30.0);
  return new;
end;
$$;

drop trigger if exists air_quality_readings_snap on public.air_quality_readings;
create trigger air_quality_readings_snap
  before insert or update of datetime on public.air_quality_readings
  for each row execute function public.snap_datetime_to_grid();

-- ---------------------------------------------------------------------------
-- 1b. Where a stationary device sits, and filling it in.
--
-- A device that does not move can still be placed when its GPS never fixes, and
-- a row with no position is worth very little: QC cannot validate it, it snaps to
-- no road segment, it joins no pass, and it trains nothing. So for devices listed
-- here -- and only those -- an incoming row with no position gets the known one.
--
-- Only listed devices, because a device that genuinely moves must keep its nulls:
-- stamping a fixed position on MOBILE_001's rows, which lose their fix in traffic
-- and under cover, would invent data rather than recover it.
-- ---------------------------------------------------------------------------
create table if not exists public.device_positions (
  device_id  text primary key,
  latitude   double precision not null,
  longitude  double precision not null,
  note       text,
  updated_at timestamptz not null default now()
);
alter table public.device_positions enable row level security;

-- SECURITY DEFINER because the device inserts as `anon`, which has no rights on
-- device_positions and must not be given any; without it the lookup would find
-- nothing and the fill would silently never happen.
create or replace function public.fill_station_position() returns trigger
language plpgsql
security definer
set search_path = public, pg_temp
as $$
declare
  pos public.device_positions%rowtype;
begin
  if new.latitude is not null and new.longitude is not null then
    new.position_source := coalesce(new.position_source, 'gps');
    return new;
  end if;

  select * into pos from public.device_positions where device_id = new.device_id;
  if found then
    new.latitude  := pos.latitude;
    new.longitude := pos.longitude;
    new.position_source := 'configured';
  else
    new.position_source := null;        -- a moving device with no fix: null is the truth
  end if;
  return new;
end;
$$;

drop trigger if exists air_quality_readings_position on public.air_quality_readings;
create trigger air_quality_readings_position
  before insert or update of latitude, longitude on public.air_quality_readings
  for each row execute function public.fill_station_position();

-- ---------------------------------------------------------------------------
-- 2. Forecasts issued by the API (for "recent forecast accuracy" and audits)
-- ---------------------------------------------------------------------------
create table if not exists public.air_quality_predictions (
  id               bigint generated always as identity primary key,
  generated_at     timestamptz not null,
  target_time      timestamptz not null,
  horizon_h        smallint    not null,
  device_id        text,
  lat              double precision,
  lon              double precision,
  segment_id       text,
  predicted_pm25   real        not null,
  lower            real,
  upper            real,
  in_observed_hours boolean,
  model            text,
  model_version    text        not null,
  input_age_min    real,
  constraint air_quality_predictions_uniq unique (device_id, generated_at, horizon_h)
);
create index if not exists air_quality_predictions_target on public.air_quality_predictions (device_id, target_time desc);

-- ---------------------------------------------------------------------------
-- 3. Model registry (one row per weekly retraining run)
-- ---------------------------------------------------------------------------
create table if not exists public.model_registry (
  id               bigint generated always as identity primary key,
  model_version    text        not null unique,
  created_at       timestamptz not null default now(),
  status           text        not null check (status in ('production', 'candidate', 'rejected', 'archived')),
  data_start       timestamptz,
  data_end         timestamptz,                 -- cutoff = run time - lag days
  n_readings       integer,
  n_passes         integer,
  storage_path     text        not null,        -- folder in the "models" bucket
  metrics          jsonb,                       -- challenger vs champion per horizon
  decision         text,                        -- why it was promoted or not
  git_sha          text
);
-- at most one production model
create unique index if not exists model_registry_one_production on public.model_registry (status) where status = 'production';

-- ---------------------------------------------------------------------------
-- 4. Storage bucket for model files (private)
-- ---------------------------------------------------------------------------
insert into storage.buckets (id, name, public)
values ('models', 'models', false)
on conflict (id) do nothing;

-- ---------------------------------------------------------------------------
-- 5. Access rules (Row Level Security)
--    * the device / live simulator uses the PUBLISHABLE key: it may only INSERT readings
--    * the API and the retraining job use the SECRET key, which bypasses RLS
--    * nobody else can read anything
-- ---------------------------------------------------------------------------
alter table public.air_quality_readings    enable row level security;
alter table public.air_quality_predictions enable row level security;
alter table public.model_registry          enable row level security;

drop policy if exists "device can insert readings" on public.air_quality_readings;
create policy "device can insert readings"
  on public.air_quality_readings for insert to anon
  with check (true);

-- ---------------------------------------------------------------------------
-- 6. Permissions for the API roles (some projects don't grant these automatically)
-- ---------------------------------------------------------------------------
grant usage on schema public to anon, authenticated, service_role;
grant select, insert, update, delete on all tables in schema public to service_role;
grant select, insert, update, delete on public.device_positions to service_role;
grant usage, select on all sequences in schema public to service_role;
grant insert on public.air_quality_readings to anon;
grant usage on all sequences in schema public to anon;

-- make the REST API see the new tables immediately
notify pgrst, 'reload schema';
