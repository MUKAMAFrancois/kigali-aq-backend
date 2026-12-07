-- =============================================================================
--  migrate_v6_station_position.sql
--
--  Default position for a stationary device whose GPS has no fix.
--
--  AQ_Station sits indoors at the lab (UR College of Science and Technology).
--  Its GPS may never fix, or may take a long time to, and until it does every row
--  arrives with latitude and longitude null. Rows with no position place the device
--  nowhere: no road segment, no map marker, nothing to forecast for. This fills
--  those rows in with the lab's coordinates on the way in.
--
--  Rules:
--  1. A position the device sends always takes priority. Only a row whose latitude
--     or longitude is null is filled.
--  2. Only devices listed in device_positions are filled. MOBILE_001 genuinely
--     moves and genuinely loses its fix under cover; stamping a fixed position on
--     its rows would invent data, so its nulls stay nulls.
--  3. public.air_quality_readings keeps its schema exactly as it is: no column is
--     added. Whether a row's position was measured or filled in is worked out by
--     the API when it reads the rows (a filled row carries exactly the configured
--     coordinates, which a real fix never reproduces to the 7th decimal).
--
--  Keep the coordinates below equal to DEVICE_LAT / DEVICE_LON on Render, which is
--  what the API compares against.
--
--  Run once in Supabase: SQL Editor -> New query -> paste -> Run.
--  NOTE: the editor runs only the highlighted statement when there is a selection.
--  Click into the editor and make sure nothing is selected before running.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. Where each stationary device sits.
--
--    A table rather than a constant in the trigger, so moving the station later is
--    an UPDATE rather than a function rewrite. A device absent from here is never
--    filled -- that is the whole safety property.
-- ---------------------------------------------------------------------------
create table if not exists public.device_positions (
  device_id  text primary key,
  latitude   double precision not null,
  longitude  double precision not null,
  note       text,
  updated_at timestamptz not null default now()
);

insert into public.device_positions (device_id, latitude, longitude, note)
values ('AQ_Station', -1.9581262, 30.0642276,
        'Lab: UR College of Science and Technology, KN 3 Avenue, Kigali.')
on conflict (device_id) do update
  set latitude = excluded.latitude, longitude = excluded.longitude,
      note = excluded.note, updated_at = now();

-- Nobody but the API needs to read this, and the device must not be able to.
alter table public.device_positions enable row level security;
grant select, insert, update, delete on public.device_positions to service_role;

-- ---------------------------------------------------------------------------
-- 2. Fill on the way in.
--
--    The device POSTs straight to PostgREST with the publishable key, so the API
--    never sees the write and cannot do this itself. It has to be a trigger.
--
--    SECURITY DEFINER because the inserting role is `anon`, which has no rights on
--    device_positions and must not be given any -- without it the lookup would
--    silently find nothing and every row would carry a null position again. The
--    search_path is pinned for the same reason it always is on a definer function.
-- ---------------------------------------------------------------------------
create or replace function public.fill_station_position() returns trigger
language plpgsql
security definer
set search_path = public, pg_temp
as $$
declare
  pos public.device_positions%rowtype;
begin
  -- A position the device sent always wins.
  if new.latitude is not null and new.longitude is not null then
    return new;
  end if;

  select * into pos from public.device_positions where device_id = new.device_id;
  if found then
    new.latitude  := pos.latitude;
    new.longitude := pos.longitude;
  end if;
  -- not listed: a moving device with no fix keeps its nulls
  return new;
end;
$$;

drop trigger if exists air_quality_readings_position on public.air_quality_readings;
create trigger air_quality_readings_position
  before insert or update of latitude, longitude on public.air_quality_readings
  for each row execute function public.fill_station_position();

-- ---------------------------------------------------------------------------
-- 3. Backfill the station's rows that are already stored without a position.
--    Scoped by the join, so only devices listed in device_positions are touched,
--    and only rows with a missing coordinate.
-- ---------------------------------------------------------------------------
update public.air_quality_readings r
   set latitude = p.latitude,
       longitude = p.longitude
  from public.device_positions p
 where r.device_id = p.device_id
   and (r.latitude is null or r.longitude is null);

notify pgrst, 'reload schema';

-- ---------------------------------------------------------------------------
-- Check afterwards:
--
--   select device_id,
--          count(*) filter (where latitude is null)                        as no_position,
--          count(*) filter (where latitude = -1.9581262
--                             and longitude = 30.0642276)                  as filled,
--          count(*)                                                        as total
--     from public.air_quality_readings
--    group by device_id;
--
--   AQ_Station: no_position = 0. MOBILE_001: its nulls untouched.
-- ---------------------------------------------------------------------------
