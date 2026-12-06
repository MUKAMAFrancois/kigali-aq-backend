-- Rename the field device from airquality-station01 to AQ_Station.
--
-- Run this in the Supabase SQL Editor. Safe to re-run: after the first run the
-- old id matches nothing and the updates affect zero rows.
--
-- Run it BEFORE changing DEVICE_ID on Render, or in the same few minutes. Between
-- the rename and the config change the API asks for an id that has no rows, and
-- the dashboard shows an empty device — the same symptom as a device that has
-- stopped sending, which is confusing to debug twice in one week.
--
-- The board must be flashed with the new firmware as well. Until it is, it keeps
-- writing rows under the old id, and those rows will need this script run again.

-- 1. What is about to change.
select device_id, count(*) as rows, min(datetime) as earliest, max(datetime) as latest
from public.air_quality_readings
where device_id in ('airquality-station01', 'AQ_Station')
group by device_id;

-- 2. The readings. device_id is half the primary key, so this rewrites the key of
--    every affected row; it is an ordinary UPDATE because no row with the new id
--    shares a timestamp with one under the old id. If this ever conflicts, it means
--    both names have written at the same instant — delete the duplicate first
--    rather than forcing it.
update public.air_quality_readings
   set device_id = 'AQ_Station'
 where device_id = 'airquality-station01';

-- 3. The forecasts recorded against it. Easy to forget, and forgetting it breaks
--    /forecast/history silently: the readings answer under the new name while the
--    predictions stay under the old one, so every forecast looks unscoreable and
--    the accuracy table empties out with no error anywhere.
update public.air_quality_predictions
   set device_id = 'AQ_Station'
 where device_id = 'airquality-station01';

-- 4. Confirm. The old id should return nothing at all.
select device_id, count(*) as readings
from public.air_quality_readings
where device_id in ('airquality-station01', 'AQ_Station')
group by device_id;

select device_id, count(*) as predictions
from public.air_quality_predictions
where device_id in ('airquality-station01', 'AQ_Station')
group by device_id;
