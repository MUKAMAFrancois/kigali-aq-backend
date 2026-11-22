-- =============================================================================
--  Migration: 40-column sensor_readings_v2  ->  14-column air_quality_readings
--
--  Run this ONCE in the Supabase SQL Editor, then run schema.sql.
--
--  There is no row migration. Every reading currently in sensor_readings_v2 is
--  synthetic data generated for development, and the new table is a different
--  shape (no boot_id/seq identity, timestamps on a 30 s grid, corridor stored
--  per reading, PM1 and all device-status columns gone). Re-load the data with
--      python -m scripts.load_csv data/air_quality_readings.csv
--  after regenerating it.
--
--  If you have readings you want to keep, export them first:
--      select * from public.sensor_readings_v2 order by received_at;
--  and save the result, because the drop below is irreversible.
-- =============================================================================

begin;

-- Forecasts and the model registry are unchanged and are deliberately kept.
-- Only the readings table is replaced.

drop trigger  if exists air_quality_readings_snap on public.air_quality_readings;
drop table    if exists public.sensor_readings_v2;
drop function if exists public.snap_datetime_to_grid();

commit;

-- Now run schema.sql to create air_quality_readings, then:
--   notify pgrst, 'reload schema';
