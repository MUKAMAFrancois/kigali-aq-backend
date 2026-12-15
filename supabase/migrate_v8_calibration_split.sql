-- Separate the calibration data (August 2026) from the study data (from 1 September 2026).
--
-- Why: the device was calibrated in August against REMA's Gikondo--Mburabuturo station
-- (August 2024, hourly). Those readings are calibration material, not study data, so they
-- leave air_quality_readings and are kept in their own table.
--
--   air_quality_readings               study data: 2026-09-01 (Kigali) onwards
--   calibration_readings               August, corridor C4 only, position fixed at the
--                                      REMA Gikondo station (-1.969161, 30.080966)
--   air_quality_readings_august_backup every August row exactly as it was (all corridors,
--                                      original positions). Nothing is lost; drop it once
--                                      you have checked the result.
--
-- Cut-off: 2026-09-01 00:00 Kigali (UTC+2), i.e. 2026-08-31 22:00 UTC, so a local day is
-- never split. Timestamps stay in UTC in the database; the offset is only how the boundary
-- is written. To cut on UTC midnight instead, change the one literal in step 3.
--
-- Run it top to bottom in the SQL Editor. Step 1 changes nothing; step 3 moves the data
-- and refuses to delete anything unless every count matches. Safe to re-run: after the
-- move, step 3 finds nothing left to move.

-- 1. Preview (read-only): what is in the table now, by month and corridor, Kigali time.
select to_char(datetime at time zone 'Africa/Kigali', 'YYYY-MM') as month_kigali,
       corridor, count(*) as rows, min(datetime) as first_utc, max(datetime) as last_utc
from public.air_quality_readings
group by 1, 2
order by 1, 2;

-- 2. The two new tables. Same 14 columns, same key and the same time sanity check as
--    air_quality_readings; no triggers (they belong to live inserts). Row Level Security is
--    on with no policy, so the device (anon) can neither read nor write them: only the
--    secret key used by the calibration scripts can.
create table if not exists public.calibration_readings (
  device_id   text        not null,
  datetime    timestamptz not null,
  corridor    text        not null,
  latitude    double precision,           -- fixed: REMA Gikondo station, see above
  longitude   double precision,
  pm25        real,
  pm10        real,
  so2         real,
  co2         real,
  co          real,
  no2         real,
  temperature real,
  humidity    real,
  pressure    real,
  constraint calibration_readings_pk primary key (device_id, datetime),
  constraint calibration_readings_plausible_time
    check (datetime >= timestamptz '2026-01-01Z' and datetime < timestamptz '2038-01-01Z')
);

create table if not exists public.air_quality_readings_august_backup (
  like public.calibration_readings including defaults,
  constraint air_quality_readings_august_backup_pk primary key (device_id, datetime)
);

alter table public.calibration_readings               enable row level security;
alter table public.air_quality_readings_august_backup enable row level security;
grant select, insert, update, delete on public.calibration_readings               to service_role;
grant select, insert, update, delete on public.air_quality_readings_august_backup to service_role;

-- 3. Copy, check, then delete -- one block, so it is all or nothing: if any count differs
--    the block raises, and nothing is copied or deleted.
do $$
declare
  cut    constant timestamptz := timestamptz '2026-09-01 00:00:00+02';
  c4_lat constant double precision := -1.969161;
  c4_lon constant double precision := 30.080966;
  n_old bigint; n_bak bigint; n_c4 bigint; n_cal bigint;
begin
  select count(*) into n_old from public.air_quality_readings where datetime < cut;
  if n_old = 0 then
    raise notice 'Nothing before % in air_quality_readings: already moved.', cut;
    return;
  end if;

  insert into public.air_quality_readings_august_backup
        (device_id, datetime, corridor, latitude, longitude,
         pm25, pm10, so2, co2, co, no2, temperature, humidity, pressure)
  select device_id, datetime, corridor, latitude, longitude,
         pm25, pm10, so2, co2, co, no2, temperature, humidity, pressure
  from public.air_quality_readings where datetime < cut
  on conflict (device_id, datetime) do nothing;

  insert into public.calibration_readings
        (device_id, datetime, corridor, latitude, longitude,
         pm25, pm10, so2, co2, co, no2, temperature, humidity, pressure)
  select device_id, datetime, corridor, c4_lat, c4_lon,
         pm25, pm10, so2, co2, co, no2, temperature, humidity, pressure
  from public.air_quality_readings
  where datetime < cut and corridor = 'C4'
  on conflict (device_id, datetime) do nothing;

  select count(*) into n_bak from public.air_quality_readings_august_backup where datetime < cut;
  select count(*) into n_c4  from public.air_quality_readings where datetime < cut and corridor = 'C4';
  select count(*) into n_cal from public.calibration_readings where datetime < cut;

  if n_bak <> n_old then
    raise exception 'Backup holds % rows but % were to move: nothing deleted', n_bak, n_old;
  end if;
  if n_cal <> n_c4 then
    raise exception 'calibration_readings holds % rows but C4 has %: nothing deleted', n_cal, n_c4;
  end if;

  delete from public.air_quality_readings where datetime < cut;
  raise notice 'Moved % rows: % C4 rows to calibration_readings, all % to the backup.', n_old, n_cal, n_bak;
end
$$;

-- 4. Confirm. air_quality_readings should now start on 1 September (Kigali); the two
--    August tables should start on 1 August and stop before 1 September.
select 'air_quality_readings' as tbl, count(*) as rows, min(datetime) as first_utc, max(datetime) as last_utc
  from public.air_quality_readings
union all
select 'calibration_readings', count(*), min(datetime), max(datetime) from public.calibration_readings
union all
select 'august_backup', count(*), min(datetime), max(datetime) from public.air_quality_readings_august_backup;

-- 5. Read-only: rows past the study window (15 November). Nothing here deletes them. They
--    are the simulator's rows (2026-11-22 to 12-03) and the field device's (from 12-06),
--    all under MOBILE_001 since migrate_v7. Decide separately what happens to them.
select to_char(datetime at time zone 'Africa/Kigali', 'YYYY-MM-DD') as day_kigali, count(*) as rows
from public.air_quality_readings
where datetime >= timestamptz '2026-11-16 00:00:00+02'
group by 1
order by 1;

-- ROLLBACK (only if August must go back into the main table). The position trigger fills
-- empty coordinates for MOBILE_001, so switch it off for the restore:
--   alter table public.air_quality_readings disable trigger air_quality_readings_position;
--   insert into public.air_quality_readings select * from public.air_quality_readings_august_backup
--     on conflict (device_id, datetime) do nothing;
--   alter table public.air_quality_readings enable trigger air_quality_readings_position;
