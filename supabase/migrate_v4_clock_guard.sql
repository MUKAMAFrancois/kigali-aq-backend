-- Reject readings whose timestamp the device cannot have produced.
--
-- Run this in the Supabase SQL Editor, on the same project as SUPABASE_URL.
-- Safe to re-run.
--
-- Why
--   On 2026-12-03 the station inserted 37 readings stamped 1933-11-25 — exactly a
--   century adrift, the signature of a two-digit year read into the wrong century.
--   Every insert returned 201. The rows were then invisible everywhere, because the
--   API windows every query on `datetime`: /readings/latest asks for the last N
--   minutes, /forecast/history for the last N hours, retraining for the last N days.
--   A device that sends nothing is noticed within minutes. This was not noticed at
--   all, which makes it the more dangerous failure of the two.

-- 1. See what is there before changing anything.
select device_id,
       count(*)        as rows,
       min(datetime)   as earliest,
       max(datetime)   as latest
from public.air_quality_readings
group by device_id
order by device_id;

-- 2. The rows that cannot be real. Read this list before step 3.
select device_id, count(*) as rows, min(datetime), max(datetime)
from public.air_quality_readings
where datetime < timestamptz '2026-01-01Z'
   or datetime >= timestamptz '2038-01-01Z'
group by device_id;

-- 3. Remove them. The constraint in step 4 cannot be added while they are present.
--    These readings are not recoverable: the sensor values are real but the time they
--    belong to is gone, and a reading with no trustworthy timestamp cannot be placed
--    in a series, scored against a forecast, or trained on. Deleting is the honest
--    outcome; inventing a timestamp for them would put fabricated data in the thesis.
--
--    UNCOMMENT TO RUN. Check step 2 first — this deletes rows permanently.
-- delete from public.air_quality_readings
--  where datetime <  timestamptz '2026-01-01Z'
--     or datetime >= timestamptz '2038-01-01Z';

-- 4. Stop it happening again. A CHECK may only use immutable expressions, so both
--    bounds are constants rather than now(). The ceiling is the 32-bit time_t limit
--    the firmware formats with, so the database and the device agree on the window.
alter table public.air_quality_readings
  drop constraint if exists air_quality_readings_plausible_time;

alter table public.air_quality_readings
  add constraint air_quality_readings_plausible_time
  check (datetime >= timestamptz '2026-01-01Z' and datetime < timestamptz '2038-01-01Z');

-- 5. Confirm. A device with a bad clock now gets a 400 it prints on the serial log,
--    instead of a 201 and silence.
select conname, pg_get_constraintdef(oid) as definition
from pg_constraint
where conrelid = 'public.air_quality_readings'::regclass
  and conname = 'air_quality_readings_plausible_time';
