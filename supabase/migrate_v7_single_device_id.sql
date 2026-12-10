-- One device id for every reading: MOBILE_001.
--
-- Before this, the table held four series: MOBILE_001 (the synthetic training
-- series, 2026-08-01 to 2026-11-14), DEMO_001 (the live simulator, 2026-11-22 to
-- 2026-12-03), airquality-station01 and AQ_Station (the field device, from
-- 2026-12-06). The dashboard, the export and the retraining each read one id, so
-- the export only ever returned the field device's few rows. Everything now sits
-- under MOBILE_001 and the firmware sends MOBILE_001.
--
-- The series can still be told apart by date (ranges above). Applied 2026-12-10.
-- No column is added: air_quality_readings keeps its 14 columns.

-- 1. Check: any timestamp that would collide with an existing MOBILE_001 row?
--    Expect 0. Any other number means the update in step 2 fails on the primary key.
select count(*) as clashes
from public.air_quality_readings o
join public.air_quality_readings m
  on m.device_id = 'MOBILE_001' and m.datetime = o.datetime
where o.device_id <> 'MOBILE_001';

-- 2. Relabel the readings and the recorded forecasts.
update public.air_quality_readings
   set device_id = 'MOBILE_001'
 where device_id in ('AQ_Station', 'airquality-station01', 'DEMO_001');

--    Forecasts are unique on (device_id, generated_at, horizon_h). Three forecast
--    runs (12 rows) were recorded for both AQ_Station and DEMO_001 at the same
--    moment; the field device's copies take the id and the simulator's duplicates
--    stay as DEMO_001 (nothing reads them).
update public.air_quality_predictions
   set device_id = 'MOBILE_001'
 where device_id in ('AQ_Station', 'airquality-station01');

update public.air_quality_predictions d
   set device_id = 'MOBILE_001'
 where d.device_id = 'DEMO_001'
   and not exists (select 1 from public.air_quality_predictions m
                    where m.device_id = 'MOBILE_001'
                      and m.generated_at = d.generated_at
                      and m.horizon_h = d.horizon_h);

-- 3. The device is still indoors at the lab with no GPS fix, so keep filling its
--    empty positions with the lab's coordinates under the new id. Delete this row
--    once the device rides the motorbike, or rows without a fix will be placed at
--    the lab instead of staying empty.
update public.device_positions
   set device_id = 'MOBILE_001', updated_at = now()
 where device_id = 'AQ_Station';

-- 4. Confirm: one device id left.
select device_id, count(*), min(datetime), max(datetime)
from public.air_quality_readings
group by device_id;
