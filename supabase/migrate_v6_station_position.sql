-- =============================================================================
--  migrate_v6_station_position.sql
--
--  Give a stationary device's readings a position in the table itself.
--
--  AQ_Station sits indoors at UR College of Science and Technology. Its GPS has
--  never got a fix, so every row it has sent carries latitude and longitude null.
--  The API already papered over this at read time -- DEVICE_LAT / DEVICE_LON on
--  Render, applied in services.py when the readings carry no position -- but the
--  rows themselves stayed empty, so anything reading the table directly (the QC
--  pipeline, a CSV export, the thesis dataset) still saw a device with no location:
--  no segment, no pass, nothing to train on.
--
--  This writes the position into the rows instead. Two things make that safe to do
--  without destroying evidence:
--
--  1. Only devices listed in device_positions are filled. MOBILE_001 genuinely
--     moves and genuinely loses its fix in tunnels and under cover; stamping a
--     fixed position on those rows would be a fabrication, and the table below is
--     what keeps that from happening.
--
--  2. position_source records which rows were measured and which were assumed.
--     Without it the fill is irreversible: a filled row and a real fix taken at
--     the same desk are indistinguishable afterwards, and "what share of readings
--     had a GPS fix?" -- evidence for the reliability half of objective 2 -- could
--     only ever answer 100%. With it, that question still has a true answer.
--
--  Run once in Supabase: SQL Editor -> New query -> paste -> Run.
--  NOTE: the editor runs only the highlighted statement when there is a selection.
--  Click into the editor and make sure nothing is selected before running.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. Where each stationary device sits.
--
--    A table rather than a constant in the trigger, because the fill must apply
--    to some devices and not others, and because moving the station later should
--    be an UPDATE rather than a function rewrite. A device absent from here is
--    never filled -- that is the whole safety property.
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
        'UR College of Science and Technology, KN 3 Avenue, Kigali. Indoors; the GPS never fixes.')
on conflict (device_id) do update
  set latitude = excluded.latitude, longitude = excluded.longitude,
      note = excluded.note, updated_at = now();

-- Nobody but the API needs to read this, and the device must not be able to.
alter table public.device_positions enable row level security;
grant select, insert, update, delete on public.device_positions to service_role;

-- ---------------------------------------------------------------------------
-- 2. Which rows were measured and which were assumed.
--
--    'gps'        the device reported a position and this is it
--    'configured' the device had no fix; this is where the station is known to be
--    null         no position at all (a moving device with no fix, or a row that
--                 predates this migration on a device that is not listed above)
-- ---------------------------------------------------------------------------
alter table public.air_quality_readings
  add column if not exists position_source text;

alter table public.air_quality_readings
  drop constraint if exists air_quality_readings_position_source;
alter table public.air_quality_readings
  add constraint air_quality_readings_position_source
  check (position_source is null or position_source in ('gps', 'configured'));

-- ---------------------------------------------------------------------------
-- 3. Fill on the way in.
--
--    The device POSTs straight to PostgREST with the publishable key, so the API
--    never sees the write and cannot do this itself. It has to be a trigger.
--
--    SECURITY DEFINER because the inserting role is `anon`, which has no rights on
--    device_positions and must not be given any -- without it the lookup would
--    silently find nothing and every row would carry a null position again. The
--    search_path is pinned for the same reason it always is on a definer function.
--
--    coalesce on position_source rather than an assignment: the backfill below
--    sets it explicitly and this must not overwrite that.
-- ---------------------------------------------------------------------------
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
    -- A moving device with no fix. Null is the truth and stays the truth.
    new.position_source := null;
  end if;
  return new;
end;
$$;

drop trigger if exists air_quality_readings_position on public.air_quality_readings;
create trigger air_quality_readings_position
  before insert or update of latitude, longitude on public.air_quality_readings
  for each row execute function public.fill_station_position();

-- ---------------------------------------------------------------------------
-- 4. Backfill what is already stored.
--
--    Marking the real fixes first. This updates neither latitude nor longitude,
--    so the trigger above does not fire and cannot relabel them.
-- ---------------------------------------------------------------------------
update public.air_quality_readings
   set position_source = 'gps'
 where position_source is null
   and latitude is not null
   and longitude is not null;

--    Then the stationary devices' empty rows. Scoped by the join, so only devices
--    listed in device_positions are touched.
update public.air_quality_readings r
   set latitude = p.latitude,
       longitude = p.longitude,
       position_source = 'configured'
  from public.device_positions p
 where r.device_id = p.device_id
   and (r.latitude is null or r.longitude is null);

-- ---------------------------------------------------------------------------
-- 5. Let PostgREST see the new column straight away.
-- ---------------------------------------------------------------------------
notify pgrst, 'reload schema';

-- ---------------------------------------------------------------------------
-- Check afterwards:
--
--   select device_id, position_source, count(*)
--     from public.air_quality_readings
--    group by device_id, position_source
--    order by device_id, position_source;
--
--   AQ_Station should be entirely 'configured' until its GPS ever fixes;
--   MOBILE_001 should be 'gps' where it had a fix and null where it did not.
-- ---------------------------------------------------------------------------
