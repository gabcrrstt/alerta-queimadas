from datetime import date

from alerta.inpe import read_csv_text

SERVER = """id,lat,lon,data_hora_gmt,satelite,municipio,estado,pais,municipio_id,estado_id,pais_id,numero_dias_sem_chuva,precipitacao,risco_fogo,bioma,frp
a,-9.7,-66.2,2026-12-22 05:37:00,NOAA-20,PORTO VELHO,RONDÔNIA,Brasil,1100205,11,33,4,0.5,0.20,Amazônia,1.0
b,-9.2,-64.4,2026-12-22 17:10:00,GOES-19,PORTO VELHO,RONDÔNIA,Brasil,1100205,11,33,2,1.5,-999,Amazônia,3.0
c,-9.2,-64.4,2026-12-23 01:00:00,GOES-19,PORTO VELHO,RONDÔNIA,Brasil,1100205,11,33,0,0.0,0.60,Amazônia,
d,1.5,-60.5,2026-12-22 00:00:00,GOES-19,CARACARAÍ,RORAIMA,Brasil,1400209,14,33,9,0.0,0.92,Amazônia,54.6
"""

EXPORT = """DataHora,Satelite,Pais,Estado,Municipio,Bioma,DiaSemChuva,Precipitacao,RiscoFogo,Latitude,Longitude,FRP
2023/09/05 14:37:00,AQUA_M-T,Brasil,RONDÔNIA,PORTO VELHO,Amazônia,30,0.0,1.0,-9.1,-63.9,120.5
2023/09/05 16:00:00,NOAA-20,Brasil,RONDÔNIA,PORTO VELHO,Amazônia,,,,-9.1,-63.9,
2023/09/05 16:00:00,NOAA-20,Brasil,AMAZONAS,PORTO VELHO,Amazônia,1,1,1,-9.1,-63.9,1
"""


def test_server_layout_groups_by_utc_day_and_city():
    days = read_csv_text(SERVER)
    assert [d.day for d in days] == [date(2026, 12, 22), date(2026, 12, 23)]
    first = days[0]
    assert first.hotspots == 2
    assert first.dry_days == 3
    assert first.rain == 1.0
    # -999 is "no value": it stays out of the mean instead of pulling it down
    assert first.fire_risk == 0.20
    assert first.frp == 2.0


def test_missing_fields_count_as_zero_and_empty_means_are_zero():
    [day] = read_csv_text(SERVER)[1:]
    assert day.hotspots == 1
    assert day.frp == 0.0


def test_export_layout_and_state_filter():
    [day] = read_csv_text(EXPORT)
    assert day.day == date(2023, 9, 5)
    # the AMAZONAS row has the same city name but another state
    assert day.hotspots == 2
    assert day.dry_days == 15
    assert day.fire_risk == 1.0
    assert day.frp == 120.5
