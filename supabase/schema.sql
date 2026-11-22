-- =============================================================================
--  Kigali mobile air-quality monitoring — Supabase schema
--  Run once in Supabase: SQL Editor -> New query -> paste -> Run.
--  Safe to re-run (IF NOT EXISTS / OR REPLACE everywhere).
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. Device readings (firmware v2 format, one row every 30 s)
-- ---------------------------------------------------------------------------
create table if not exists public.sensor_readings_v2 (
  id              bigint generated always as identity primary key,
  received_at     timestamptz not null default now(),
  device_id       text        not null,
  fw_version      text,
  boot_id         text        not null,
  seq             integer     not null,
  uptime_s        integer     not null,
  sampled_at      timestamptz,
  time_source     text check (time_source in ('gps', 'gps_derived', 'none')),
  gps_fix         boolean,
  lat             double precision,
  lon             double precision,
  alt_m           real,
  speed_kmh       real,
  sats            smallint,
  hdop            real,
  pm1             real,
  pm25            real,
  pm10            real,
  pms_frames      smallint,
  pms_ok          boolean,
  temp_c          real,
  rh_pct          real,
  pressure_hpa    real,
  bme_ok          boolean,
  co_ppm          real,
  nh3_ppm         real,
  no2_ppm         real,
  so2_ppm         real,
  co2_ppm         real,
  co_raw          smallint,
  nh3_raw         smallint,
  no2_raw         smallint,
  so2_raw         smallint,
  co2_raw         smallint,
  gas_warm        boolean,
  gas_fault_mask  smallint,
  csq             smallint,
  queue_len       integer,
  dropped_total   integer,
  constraint sensor_readings_v2_uniq unique (device_id, boot_id, seq)
);
create index if not exists sensor_readings_v2_device_time on public.sensor_readings_v2 (device_id, sampled_at desc);
create index if not exists sensor_readings_v2_received on public.sensor_readings_v2 (device_id, received_at desc);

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
alter table public.sensor_readings_v2      enable row level security;
alter table public.air_quality_predictions enable row level security;
alter table public.model_registry          enable row level security;

drop policy if exists "device can insert readings" on public.sensor_readings_v2;
create policy "device can insert readings"
  on public.sensor_readings_v2 for insert to anon
  with check (true);

-- ---------------------------------------------------------------------------
-- 6. Permissions for the API roles (some projects don't grant these automatically)
-- ---------------------------------------------------------------------------
grant usage on schema public to anon, authenticated, service_role;
grant select, insert, update, delete on all tables in schema public to service_role;
grant usage, select on all sequences in schema public to service_role;
grant insert on public.sensor_readings_v2 to anon;
grant usage on all sequences in schema public to anon;

-- make the REST API see the new tables immediately
notify pgrst, 'reload schema';
